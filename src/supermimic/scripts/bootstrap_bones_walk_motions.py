"""Build a walk-only SuperMimic motion pack from BONES-SEED G1 CSVs.

Filters Basic Locomotion Neutral forward walks (``walk_ff_{start,stop,loop}_180``),
converts each gated G1 CSV into an mjlab ``.npz``, then packs clips for training.

Requires ``HF_TOKEN`` with access to ``bones-studio/seed``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from mjlab.tasks.tracking.mdp import MOTION_FIELDS
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
)
from scipy.spatial.transform import Rotation as R

G1_JOINT_NAMES = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]

DEFAULT_CONTENT_PREFIXES = (
  "walk_ff_start_180",
  "walk_ff_stop_180",
  "walk_ff_loop_180",
)


def select_walk_rows(
  meta: pd.DataFrame,
  *,
  content_prefixes: tuple[str, ...] = DEFAULT_CONTENT_PREFIXES,
  max_clips: int | None = None,
) -> pd.DataFrame:
  """Return non-mirrored Basic Locomotion Neutral walk rows for G1 CSVs."""
  names = meta["content_name"].astype(str)
  mask = (
    (meta["package"] == "Locomotion")
    & (meta["category"] == "Basic Locomotion Neutral")
    & (meta["content_type_of_movement"] == "walking")
    & (~meta["is_mirror"].astype(bool))
    & (~meta["filename"].astype(str).str.contains("injured", case=False, regex=False))
    & names.apply(lambda n: any(n.startswith(p) for p in content_prefixes))
  )
  sel = meta.loc[mask].sort_values(["content_name", "filename"]).reset_index(drop=True)
  if max_clips is not None and len(sel) > max_clips:
    # Stratify across content_name so start/loop/stop and pace variants remain.
    groups = []
    per = max(1, max_clips // max(1, sel["content_name"].nunique()))
    for _, g in sel.groupby("content_name", sort=True):
      groups.append(g.head(per))
    sel = pd.concat(groups, ignore_index=True).head(max_clips)
  return sel


def bones_csv_to_lafan_array(csv_path: Path) -> np.ndarray:
  """Convert a BONES G1 CSV (cm + Euler deg) to LAFAN columns (m + quat xyzw + rad)."""
  data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=np.float64)
  pos = (
    np.stack(
      [data["root_translateX"], data["root_translateY"], data["root_translateZ"]],
      axis=1,
    )
    / 100.0
  )
  eul = np.stack(
    [data["root_rotateX"], data["root_rotateY"], data["root_rotateZ"]], axis=1
  )
  quat_xyzw = R.from_euler("xyz", eul, degrees=True).as_quat()
  joint_cols = [f"{name}_dof" for name in G1_JOINT_NAMES]
  missing = [c for c in joint_cols if c not in data.dtype.names]
  if missing:
    raise ValueError(f"{csv_path.name}: missing joint columns {missing[:5]}")
  dof = np.stack([data[c] for c in joint_cols], axis=1) * (math.pi / 180.0)
  return np.concatenate([pos, quat_xyzw, dof], axis=1).astype(np.float32)


def _resample_motion(
  pos: np.ndarray,
  quat_wxyz: np.ndarray,
  dof: np.ndarray,
  *,
  input_fps: float,
  output_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Resample pose streams from ``input_fps`` to ``output_fps``."""
  n = pos.shape[0]
  if n < 2:
    raise ValueError("clip needs at least 2 frames")
  duration = (n - 1) / input_fps
  out_n = int(math.floor(duration * output_fps + 1e-6)) + 1
  times = np.arange(out_n, dtype=np.float64) / output_fps
  src_times = np.arange(n, dtype=np.float64) / input_fps
  # Linear blend indices into the source timeline.
  idx = np.clip(np.searchsorted(src_times, times, side="right") - 1, 0, n - 2)
  t0 = src_times[idx]
  t1 = src_times[idx + 1]
  blend = ((times - t0) / np.maximum(t1 - t0, 1e-8)).astype(np.float64)

  pos_o = pos[idx] * (1.0 - blend)[:, None] + pos[idx + 1] * blend[:, None]
  dof_o = dof[idx] * (1.0 - blend)[:, None] + dof[idx + 1] * blend[:, None]

  # Vectorized quaternion slerp via scipy (xyzw).
  q0 = R.from_quat(quat_wxyz[idx][:, [1, 2, 3, 0]])
  q1 = R.from_quat(quat_wxyz[idx + 1][:, [1, 2, 3, 0]])
  # Rotation.concatenate + slerp keyframes one pair at a time is slow; use lerp
  # on the manifold via scipy's Slerp for each segment is also slow. Approximate
  # with normalized lerp which is fine for small 120→50 gaps (~8ms).
  q0_xyzw = q0.as_quat()
  q1_xyzw = q1.as_quat()
  # Flip to same hemisphere for nlerp stability.
  dots = np.sum(q0_xyzw * q1_xyzw, axis=1)
  q1_xyzw = np.where(dots[:, None] < 0.0, -q1_xyzw, q1_xyzw)
  q_xyzw = q0_xyzw * (1.0 - blend)[:, None] + q1_xyzw * blend[:, None]
  q_xyzw /= np.linalg.norm(q_xyzw, axis=1, keepdims=True)
  quat_o = q_xyzw[:, [3, 0, 1, 2]].astype(np.float32)  # wxyz
  return pos_o.astype(np.float32), quat_o, dof_o.astype(np.float32)


def _so3_derivative(rotations_wxyz: np.ndarray, dt: float) -> np.ndarray:
  q = torch.from_numpy(rotations_wxyz.astype(np.float32))
  q_prev, q_next = q[:-2], q[2:]
  q_rel = quat_mul(q_next, quat_conjugate(q_prev))
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)
  return omega.numpy()


def convert_bones_csv_to_npz(
  csv_path: Path,
  out_path: Path,
  *,
  input_fps: float = 120.0,
  output_fps: float = 50.0,
) -> dict[str, int | float]:
  """Write one mjlab motion.npz and return frame stats."""
  arr = bones_csv_to_lafan_array(csv_path)
  pos = arr[:, :3]
  quat_xyzw = arr[:, 3:7]
  dof = arr[:, 7:]
  quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
  pos_o, quat_o, dof_o = _resample_motion(
    pos, quat_wxyz, dof, input_fps=input_fps, output_fps=output_fps
  )
  dt = 1.0 / output_fps
  lin_vel = np.gradient(pos_o, dt, axis=0).astype(np.float32)
  dof_vel = np.gradient(dof_o, dt, axis=0).astype(np.float32)
  ang_vel = _so3_derivative(quat_o, dt).astype(np.float32)

  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out_path,
    fps=np.array([output_fps]),
    joint_names=np.array(G1_JOINT_NAMES),
    joint_pos=dof_o,
    joint_vel=dof_vel,
    root_pos_w=pos_o,
    root_quat_w=quat_o,
    root_lin_vel_w=lin_vel,
    root_ang_vel_w=ang_vel,
  )
  return {
    "input_frames": int(arr.shape[0]),
    "output_frames": int(pos_o.shape[0]),
    "duration_s": float((arr.shape[0] - 1) / input_fps),
  }


def pack_npz_dir(npz_dir: Path, out_dir: Path) -> int:
  """Concatenate per-clip npz files into an mjlab packed motion directory."""
  files = sorted(npz_dir.glob("*.npz"))
  if not files:
    raise FileNotFoundError(f"No .npz clips in {npz_dir}")
  clips = []
  for path in files:
    with np.load(path) as data:
      missing = [k for k in (*MOTION_FIELDS, "joint_names", "fps") if k not in data.files]
      if missing:
        raise ValueError(f"{path}: missing {missing}")
      clips.append({k: data[k] for k in (*MOTION_FIELDS, "joint_names", "fps")})

  joint_names = clips[0]["joint_names"].tolist()
  fps = float(clips[0]["fps"].item())
  for path, clip in zip(files, clips, strict=True):
    if clip["joint_names"].tolist() != joint_names:
      raise ValueError(f"{path}: joint_names mismatch")
    if float(clip["fps"].item()) != fps:
      raise ValueError(f"{path}: fps mismatch")

  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "joint_names.json").write_text(json.dumps(joint_names))
  (out_dir / "motion_names.json").write_text(json.dumps([p.stem for p in files]))
  np.save(out_dir / "fps.npy", np.array([fps]))
  lengths = [len(clip["joint_pos"]) for clip in clips]
  np.save(out_dir / "motion_ends.npy", np.cumsum(lengths))
  for field in MOTION_FIELDS:
    np.save(out_dir / f"{field}.npy", np.concatenate([c[field] for c in clips]))
  return len(files)


def extract_wanted_from_tar(
  tar_path: Path, want_names: set[str], out_dir: Path
) -> list[Path]:
  """Extract archive members whose basename is in ``want_names``."""
  out_dir.mkdir(parents=True, exist_ok=True)
  extracted: list[Path] = []
  seen = 0
  with tarfile.open(tar_path, mode="r:gz") as tf:
    for member in tf:
      seen += 1
      if not member.isfile():
        continue
      base = Path(member.name).name
      if base not in want_names:
        continue
      dest = out_dir / base
      if dest.exists() and dest.stat().st_size > 0:
        extracted.append(dest)
        continue
      src = tf.extractfile(member)
      if src is None:
        continue
      dest.write_bytes(src.read())
      extracted.append(dest)
      if len(extracted) % 25 == 0:
        print(
          f"[INFO] extracted {len(extracted)}/{len(want_names)} "
          f"(scanned {seen})",
          flush=True,
        )
      if len(extracted) >= len(want_names):
        break
  print(f"[INFO] extracted {len(extracted)}/{len(want_names)} after scanning {seen}")
  return extracted


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--repo-id",
    default="alexis779/supermimic-motions-bones-walk",
    help="HF dataset repo for the packed walk motions",
  )
  parser.add_argument(
    "--g1-tar",
    type=Path,
    default=Path("/tmp/bones_seed/g1.tar.gz"),
    help="Local path to bones-studio/seed g1.tar.gz",
  )
  parser.add_argument(
    "--csv-dir",
    type=Path,
    default=Path("/tmp/bones_walk_csv"),
  )
  parser.add_argument(
    "--npz-dir",
    type=Path,
    default=Path("/tmp/bones_walk_npz"),
  )
  parser.add_argument(
    "--pack-dir",
    type=Path,
    default=Path("data/bones_walk"),
  )
  parser.add_argument("--max-clips", type=int, default=None)
  parser.add_argument(
    "--download-tar",
    action="store_true",
    help="Download g1.tar.gz into --g1-tar's parent if missing",
  )
  parser.add_argument("--local-only", action="store_true")
  parser.add_argument("--private", action="store_true")
  args = parser.parse_args()

  meta_path = Path(
    hf_hub_download(
      "bones-studio/seed",
      repo_type="dataset",
      filename="metadata/seed_metadata_v004.parquet",
    )
  )
  meta = pd.read_parquet(meta_path)
  rows = select_walk_rows(meta, max_clips=args.max_clips)
  print(
    f"[INFO] selected {len(rows)} walk clips "
    f"({int(rows['move_duration_frames'].sum())} frames @120fps)"
  )
  want = set(Path(p).name for p in rows["move_g1_path"].tolist())
  manifest = args.pack_dir.parent / "bones_walk_manifest.json"
  manifest.parent.mkdir(parents=True, exist_ok=True)
  manifest.write_text(
    json.dumps(
      {
        "n_clips": len(rows),
        "content_names": sorted(rows["content_name"].astype(str).unique().tolist()),
        "filenames": rows["filename"].astype(str).tolist(),
        "move_g1_paths": rows["move_g1_path"].astype(str).tolist(),
      },
      indent=2,
    )
  )

  if args.download_tar or not args.g1_tar.exists():
    print(f"[INFO] downloading g1.tar.gz -> {args.g1_tar}", flush=True)
    args.g1_tar.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
      "bones-studio/seed",
      repo_type="dataset",
      filename="g1.tar.gz",
      local_dir=str(args.g1_tar.parent),
    )
    print(f"[INFO] downloaded {downloaded}", flush=True)

  if not args.g1_tar.exists():
    raise FileNotFoundError(f"Missing {args.g1_tar}; pass --download-tar")

  csvs = extract_wanted_from_tar(args.g1_tar, want, args.csv_dir)
  if len(csvs) < len(want):
    missing = sorted(want - {p.name for p in csvs})
    raise RuntimeError(
      f"Only extracted {len(csvs)}/{len(want)} CSVs; missing e.g. {missing[:5]}"
    )

  if args.npz_dir.exists():
    shutil.rmtree(args.npz_dir)
  args.npz_dir.mkdir(parents=True)

  total_out = 0
  for i, csv_path in enumerate(sorted(csvs), 1):
    out = args.npz_dir / f"{csv_path.stem}.npz"
    stats = convert_bones_csv_to_npz(csv_path, out)
    total_out += int(stats["output_frames"])
    if i == 1 or i % 25 == 0 or i == len(csvs):
      print(
        f"[INFO] converted {i}/{len(csvs)} "
        f"{csv_path.name} -> {stats['output_frames']} frames",
        flush=True,
      )

  if args.pack_dir.exists():
    shutil.rmtree(args.pack_dir)
  n = pack_npz_dir(args.npz_dir, args.pack_dir)
  print(f"[INFO] packed {n} clips ({total_out} frames @50fps) -> {args.pack_dir}")

  # Convenience single-file pointer for older job scripts that expect motion.npz:
  # keep the packed directory as the training source of truth.
  readme = (
    "# SuperMimic BONES-SEED walk motions\n\n"
    "mjlab-compatible packed motions converted from gated "
    "`bones-studio/seed` G1 CSVs.\n\n"
    f"- clips: {n}\n"
    f"- filter: Basic Locomotion Neutral, non-mirror, "
    f"`walk_ff_{{start,stop,loop}}_180*`\n"
    f"- source fps: 120 → output fps: 50\n"
  )
  (args.pack_dir / "README.md").write_text(readme)

  if args.local_only:
    return

  staging = Path("/tmp/supermimic_bones_walk_upload")
  if staging.exists():
    shutil.rmtree(staging)
  shutil.copytree(args.pack_dir, staging)
  shutil.copy2(manifest, staging / "manifest.json")

  api = HfApi()
  api.create_repo(
    repo_id=args.repo_id, repo_type="dataset", exist_ok=True, private=args.private
  )
  api.upload_folder(
    folder_path=str(staging), repo_id=args.repo_id, repo_type="dataset"
  )
  print(f"[INFO] Published https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
  main()
