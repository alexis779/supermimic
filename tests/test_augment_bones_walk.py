"""Tests for bones-walk mirror / yaw-bend augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mjlab.tasks.tracking.mdp import MOTION_FIELDS
from supermimic.scripts.augment_bones_walk_motions import (
  augment_pack,
  mirror_clip,
  yaw_bend_clip,
)
from supermimic.scripts.bootstrap_bones_walk_motions import G1_JOINT_NAMES


def _synthetic_clip(t: int = 40, fps: float = 50.0) -> dict[str, np.ndarray]:
  dt = 1.0 / fps
  pos = np.zeros((t, 3), dtype=np.float32)
  pos[:, 0] = np.arange(t) * 0.01  # crawl +x
  pos[:, 2] = 0.75
  quat = np.zeros((t, 4), dtype=np.float32)
  quat[:, 0] = 1.0
  lin = np.gradient(pos, dt, axis=0).astype(np.float32)
  ang = np.zeros((t, 3), dtype=np.float32)
  jp = np.zeros((t, len(G1_JOINT_NAMES)), dtype=np.float32)
  # asymmetric hip yaw so mirror is observable
  jp[:, G1_JOINT_NAMES.index("left_hip_yaw_joint")] = 0.2
  jp[:, G1_JOINT_NAMES.index("right_hip_yaw_joint")] = -0.05
  jv = np.zeros_like(jp)
  return {
    "joint_pos": jp,
    "joint_vel": jv,
    "root_pos_w": pos,
    "root_quat_w": quat,
    "root_lin_vel_w": lin,
    "root_ang_vel_w": ang,
  }


def test_mirror_swaps_hip_yaw_and_flips_y(tmp_path: Path) -> None:
  clip = _synthetic_clip()
  mir = mirror_clip(clip, list(G1_JOINT_NAMES))
  li = G1_JOINT_NAMES.index("left_hip_yaw_joint")
  ri = G1_JOINT_NAMES.index("right_hip_yaw_joint")
  # Left 0.2 → right slot with yaw sign flip → -0.2 on right after mirror mapping.
  assert np.allclose(mir["joint_pos"][:, ri], -0.2)
  assert np.allclose(mir["joint_pos"][:, li], 0.05)  # -(-0.05)
  assert np.allclose(mir["root_pos_w"][:, 1], -clip["root_pos_w"][:, 1])


def test_yaw_bend_increases_heading_change() -> None:
  clip = _synthetic_clip(t=100)
  bent = yaw_bend_clip(clip, wz_extra=0.5, fps=50.0)
  # Integrated yaw ~ 0.5 * 2s = 1 rad over the clip.
  f0 = np.array([1.0, 0.0, 0.0])
  # body +X from quat
  def forward(q):
    w, x, y, z = q
    # rotate (1,0,0)
    return np.array(
      [
        1 - 2 * (y * y + z * z),
        2 * (x * y + w * z),
        2 * (x * z - w * y),
      ]
    )

  y0 = np.atan2(forward(bent["root_quat_w"][0])[1], forward(bent["root_quat_w"][0])[0])
  y1 = np.atan2(forward(bent["root_quat_w"][-1])[1], forward(bent["root_quat_w"][-1])[0])
  assert abs(y1 - y0) > 0.8


def test_augment_pack_writes_mirrors_and_bends(tmp_path: Path) -> None:
  src = tmp_path / "src"
  src.mkdir()
  clip = _synthetic_clip()
  fps = 50.0
  (src / "joint_names.json").write_text(__import__("json").dumps(G1_JOINT_NAMES))
  (src / "motion_names.json").write_text(__import__("json").dumps(["walk_ff_loop_demo"]))
  np.save(src / "fps.npy", np.array([fps]))
  np.save(src / "motion_ends.npy", np.array([clip["joint_pos"].shape[0]]))
  for k in MOTION_FIELDS:
    np.save(src / f"{k}.npy", clip[k])

  dst = tmp_path / "dst"
  stats = augment_pack(
    src,
    dst,
    bend_rates=(-0.3, 0.3),
    bend_name_substr="loop",
    max_bend_sources=10,
    include_mirrors=True,
    scratch_dir=tmp_path / "scratch",
  )
  assert stats["original"] == 1
  assert stats["mirror"] == 1
  assert stats["bend"] == 2
  assert stats["packed"] == 4
  names = __import__("json").loads((dst / "motion_names.json").read_text())
  assert any("__mirror" in n for n in names)
  assert any("__bend_" in n for n in names)
