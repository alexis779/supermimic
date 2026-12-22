"""Augment a packed bones-walk motion dir with mirrors and yaw-bent turns.

Reads an mjlab packed motion directory (``fps.npy``, ``motion_ends.npy``, …) and
writes a new pack that keeps the originals plus:

* left/right **mirrors** (balances L/R residual bias)
* **yaw-bent** clones of selected forward clips (sustained ±wz curves)

Usage::

  uv run python -m supermimic.scripts.augment_bones_walk_motions \\
    --src data/bones_walk --dst data/bones_walk_aug
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from mjlab.tasks.tracking.mdp import MOTION_FIELDS
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
)
import torch

from supermimic.scripts.bootstrap_bones_walk_motions import G1_JOINT_NAMES, pack_npz_dir

# Sagittal mirror: swap L/R pairs; negate roll/yaw-like axes (and waist yaw/roll).
_MIRROR_SIGN_BY_SUFFIX = {
  "pitch_joint": 1.0,
  "knee_joint": 1.0,
  "elbow_joint": 1.0,
  "roll_joint": -1.0,
  "yaw_joint": -1.0,
}


def _mirror_joint_tables(
  joint_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
  """Return (permutation, signs) to sagittal-mirror joint vectors."""
  idx = {n: i for i, n in enumerate(joint_names)}
  perm = np.arange(len(joint_names), dtype=np.int64)
  signs = np.ones(len(joint_names), dtype=np.float32)
  for name, i in idx.items():
    if name.startswith("left_"):
      other = "right_" + name[len("left_") :]
      if other not in idx:
        raise KeyError(f"mirror missing partner for {name}")
      perm[i] = idx[other]
    elif name.startswith("right_"):
      other = "left_" + name[len("right_") :]
      if other not in idx:
        raise KeyError(f"mirror missing partner for {name}")
      perm[i] = idx[other]
    # waist_* and unpaired stay on diagonal
    for suffix, sign in _MIRROR_SIGN_BY_SUFFIX.items():
      if name.endswith(suffix) or name == f"waist_{suffix}":
        signs[i] = sign
        break
    if name in ("waist_yaw_joint", "waist_roll_joint"):
      signs[i] = -1.0
    elif name == "waist_pitch_joint":
      signs[i] = 1.0
  return perm, signs


def mirror_clip(clip: dict[str, np.ndarray], joint_names: list[str]) -> dict[str, np.ndarray]:
  """Sagittal mirror of one motion clip (world y flip + L/R joint swap)."""
  perm, signs = _mirror_joint_tables(joint_names)
  out = {k: np.array(v, copy=True) for k, v in clip.items()}
  out["joint_pos"] = clip["joint_pos"][:, perm] * signs
  out["joint_vel"] = clip["joint_vel"][:, perm] * signs
  # root: flip y, mirror quat (w,x,-y,-z), flip vy and yaw/roll rates
  out["root_pos_w"][:, 1] *= -1.0
  q = clip["root_quat_w"]
  out["root_quat_w"] = np.stack([q[:, 0], q[:, 1], -q[:, 2], -q[:, 3]], axis=-1)
  out["root_lin_vel_w"][:, 1] *= -1.0
  out["root_ang_vel_w"][:, 0] *= -1.0
  out["root_ang_vel_w"][:, 2] *= -1.0
  return out


def _quat_apply(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
  w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
  qvec = np.stack([x, y, z], axis=-1)
  uv = np.cross(qvec, v)
  uuv = np.cross(qvec, uv)
  return v + 2.0 * (w[..., None] * uv + uuv)


def _quat_apply_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
  w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
  return _quat_apply(np.stack([w, -x, -y, -z], axis=-1), v)


def _yaw_quat(yaw: np.ndarray) -> np.ndarray:
  half = 0.5 * yaw
  q = np.zeros(yaw.shape + (4,), dtype=np.float32)
  q[..., 0] = np.cos(half)
  q[..., 3] = np.sin(half)
  return q


def _so3_derivative(rotations_wxyz: np.ndarray, dt: float) -> np.ndarray:
  q = torch.from_numpy(rotations_wxyz.astype(np.float32))
  q_prev, q_next = q[:-2], q[2:]
  q_rel = quat_mul(q_next, quat_conjugate(q_prev))
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)
  return omega.numpy().astype(np.float32)


def yaw_bend_clip(
  clip: dict[str, np.ndarray],
  *,
  wz_extra: float,
  fps: float,
) -> dict[str, np.ndarray]:
  """Re-integrate a clip with an added sustained body yaw rate ``wz_extra``.

  Joint trajectory is unchanged (local gait). Root planar motion is rebuilt from
  body-frame ``(vx, vy, wz_orig + wz_extra)`` so velocity goals carry a held turn.
  """
  dt = 1.0 / fps
  pos = clip["root_pos_w"].astype(np.float64)
  quat = clip["root_quat_w"].astype(np.float64)
  lin = clip["root_lin_vel_w"].astype(np.float64)
  ang = clip["root_ang_vel_w"].astype(np.float64)
  t = pos.shape[0]

  v_b = _quat_apply_inverse(quat, lin)
  w_b = _quat_apply_inverse(quat, ang)
  vx, vy = v_b[:, 0], v_b[:, 1]
  wz = w_b[:, 2] + wz_extra

  # Initial heading from first frame body +X.
  f0 = _quat_apply(quat[0:1], np.array([[1.0, 0.0, 0.0]]))[0]
  yaw0 = math.atan2(float(f0[1]), float(f0[0]))

  yaw = np.empty(t, dtype=np.float64)
  yaw[0] = yaw0
  new_pos = np.empty_like(pos)
  new_pos[0] = pos[0]
  for i in range(t - 1):
    cy, sy = math.cos(yaw[i]), math.sin(yaw[i])
    # body vx/vy → world
    new_pos[i + 1, 0] = new_pos[i, 0] + (cy * vx[i] - sy * vy[i]) * dt
    new_pos[i + 1, 1] = new_pos[i, 1] + (sy * vx[i] + cy * vy[i]) * dt
    new_pos[i + 1, 2] = pos[i + 1, 2]  # keep original height profile
    yaw[i + 1] = yaw[i] + wz[i] * dt

  # Preserve original roll/pitch; replace yaw.
  # Extract body-frame orientation relative to original yaw, then apply new yaw.
  f = _quat_apply(quat, np.broadcast_to(np.array([1.0, 0.0, 0.0]), (t, 3)))
  old_yaw = np.atan2(f[:, 1], f[:, 0])
  q_old_yaw = _yaw_quat(old_yaw.astype(np.float32))
  q_new_yaw = _yaw_quat(yaw.astype(np.float32))
  # q_delta removes old yaw then applies new: q_new_yaw * q_old_yaw^{-1} * q
  q_old_t = torch.from_numpy(q_old_yaw)
  q_new_t = torch.from_numpy(q_new_yaw)
  q_t = torch.from_numpy(quat.astype(np.float32))
  q_unyaw = quat_mul(quat_conjugate(q_old_t), q_t)
  new_quat = quat_mul(q_new_t, q_unyaw).numpy().astype(np.float32)

  new_lin = np.gradient(new_pos, dt, axis=0).astype(np.float32)
  new_ang = _so3_derivative(new_quat, dt)

  out = {k: np.array(v, copy=True) for k, v in clip.items()}
  out["root_pos_w"] = new_pos.astype(np.float32)
  out["root_quat_w"] = new_quat
  out["root_lin_vel_w"] = new_lin
  out["root_ang_vel_w"] = new_ang
  return out


def _load_packed(src: Path) -> tuple[list[str], float, list[str], list[dict[str, np.ndarray]]]:
  joint_names = json.loads((src / "joint_names.json").read_text())
  names = json.loads((src / "motion_names.json").read_text())
  fps = float(np.asarray(np.load(src / "fps.npy")).reshape(-1)[0])
  ends = np.load(src / "motion_ends.npy")
  starts = np.concatenate([[0], ends[:-1]])
  fields = {k: np.load(src / f"{k}.npy") for k in MOTION_FIELDS}
  clips = []
  for s, e in zip(starts, ends, strict=True):
    clips.append({k: fields[k][s:e].copy() for k in MOTION_FIELDS})
  return joint_names, fps, names, clips


def _save_clip_npz(
  path: Path,
  clip: dict[str, np.ndarray],
  *,
  joint_names: list[str],
  fps: float,
) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    path,
    fps=np.array([fps]),
    joint_names=np.array(joint_names),
    **{k: clip[k] for k in MOTION_FIELDS},
  )


def augment_pack(
  src: Path,
  dst: Path,
  *,
  bend_rates: tuple[float, ...] = (-0.4, -0.2, 0.2, 0.4),
  bend_name_substr: str = "loop",
  max_bend_sources: int | None = 120,
  include_mirrors: bool = True,
  scratch_dir: Path | None = None,
) -> dict[str, int]:
  """Build augmented pack at ``dst``. Returns counts of clip kinds written."""
  joint_names, fps, names, clips = _load_packed(src)
  if joint_names != list(G1_JOINT_NAMES):
    # Allow supersets as long as mirror table resolves.
    _mirror_joint_tables(joint_names)

  scratch = scratch_dir or (dst.parent / "_aug_scratch")
  if scratch.exists():
    for p in scratch.glob("*.npz"):
      p.unlink()
  scratch.mkdir(parents=True, exist_ok=True)

  stats = {"original": 0, "mirror": 0, "bend": 0}
  for name, clip in zip(names, clips, strict=True):
    _save_clip_npz(scratch / f"{name}.npz", clip, joint_names=joint_names, fps=fps)
    stats["original"] += 1
    if include_mirrors:
      mir = mirror_clip(clip, joint_names)
      _save_clip_npz(
        scratch / f"{name}__mirror.npz", mir, joint_names=joint_names, fps=fps
      )
      stats["mirror"] += 1

  bend_idxs = [i for i, n in enumerate(names) if bend_name_substr.lower() in n.lower()]
  if max_bend_sources is not None:
    bend_idxs = bend_idxs[:max_bend_sources]
  for i in bend_idxs:
    for rate in bend_rates:
      bent = yaw_bend_clip(clips[i], wz_extra=rate, fps=fps)
      sign = "p" if rate >= 0 else "m"
      tag = f"wz_{sign}{abs(rate):.2f}".replace(".", "p")
      _save_clip_npz(
        scratch / f"{names[i]}__bend_{tag}.npz",
        bent,
        joint_names=joint_names,
        fps=fps,
      )
      stats["bend"] += 1

  n = pack_npz_dir(scratch, dst)
  stats["packed"] = n
  (dst / "aug_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
  return stats


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--src", type=Path, default=Path("data/bones_walk"))
  parser.add_argument("--dst", type=Path, default=Path("data/bones_walk_aug"))
  parser.add_argument(
    "--bend-rates",
    type=float,
    nargs="+",
    default=[-0.4, -0.2, 0.2, 0.4],
  )
  parser.add_argument("--bend-substr", type=str, default="loop")
  parser.add_argument("--max-bend-sources", type=int, default=120)
  parser.add_argument("--no-mirrors", action="store_true")
  args = parser.parse_args()
  stats = augment_pack(
    args.src,
    args.dst,
    bend_rates=tuple(args.bend_rates),
    bend_name_substr=args.bend_substr,
    max_bend_sources=args.max_bend_sources,
    include_mirrors=not args.no_mirrors,
  )
  print(f"[INFO] wrote {args.dst} stats={stats}")


if __name__ == "__main__":
  main()
