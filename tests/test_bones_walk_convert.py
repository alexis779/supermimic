"""Tests for BONES-SEED walk CSV → mjlab motion conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from supermimic.scripts.bootstrap_bones_walk_motions import (
  bones_csv_to_lafan_array,
  convert_bones_csv_to_npz,
  pack_npz_dir,
  select_walk_rows,
)


def _write_tiny_bones_csv(path: Path, n: int = 24) -> None:
  header = [
    "Frame",
    "root_translateX",
    "root_translateY",
    "root_translateZ",
    "root_rotateX",
    "root_rotateY",
    "root_rotateZ",
  ]
  joints = [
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
  header.extend(f"{j}_dof" for j in joints)
  rows = [",".join(header)]
  for i in range(n):
    # cm translation along +Y, identity-ish euler, zero joints
    vals = [str(i), "0.0", f"{i * 1.0}", "80.0", "0.0", "0.0", "0.0"]
    vals.extend(["0.0"] * 29)
    rows.append(",".join(vals))
  path.write_text("\n".join(rows) + "\n")


def test_bones_csv_units_and_columns(tmp_path: Path) -> None:
  csv = tmp_path / "clip.csv"
  _write_tiny_bones_csv(csv)
  arr = bones_csv_to_lafan_array(csv)
  assert arr.shape == (24, 36)
  # cm → m
  assert abs(arr[10, 2] - 0.8) < 1e-6
  # quat roughly identity
  assert abs(arr[0, 6] - 1.0) < 1e-5


def test_convert_and_pack(tmp_path: Path) -> None:
  csv = tmp_path / "walk_ff_loop_180_R_001__A001.csv"
  _write_tiny_bones_csv(csv, n=48)
  npz_dir = tmp_path / "npz"
  npz_dir.mkdir()
  out = npz_dir / f"{csv.stem}.npz"
  stats = convert_bones_csv_to_npz(csv, out, input_fps=120.0, output_fps=50.0)
  assert stats["input_frames"] == 48
  assert stats["output_frames"] >= 2
  pack = tmp_path / "pack"
  n = pack_npz_dir(npz_dir, pack)
  assert n == 1
  ends = np.load(pack / "motion_ends.npy")
  assert int(ends[-1]) == stats["output_frames"]


def test_select_walk_rows_filters_injured_and_mirrors() -> None:
  df = pd.DataFrame(
    [
      {
        "package": "Locomotion",
        "category": "Basic Locomotion Neutral",
        "content_type_of_movement": "walking",
        "is_mirror": False,
        "filename": "walk_ff_loop_180_R_001__A001",
        "content_name": "walk_ff_loop_180_R",
        "move_g1_path": "g1/csv/a/walk_ff_loop_180_R_001__A001.csv",
        "move_duration_frames": 100,
      },
      {
        "package": "Locomotion",
        "category": "Basic Locomotion Neutral",
        "content_type_of_movement": "walking",
        "is_mirror": True,
        "filename": "walk_ff_loop_180_R_001__A001_M",
        "content_name": "walk_ff_loop_180_R_M",
        "move_g1_path": "g1/csv/a/walk_ff_loop_180_R_001__A001_M.csv",
        "move_duration_frames": 100,
      },
      {
        "package": "Locomotion",
        "category": "Basic Locomotion Neutral",
        "content_type_of_movement": "walking",
        "is_mirror": False,
        "filename": "injured_R_leg_walk_ff_loop_180_003__A173",
        "content_name": "walk_ff_loop_180_R",
        "move_g1_path": "g1/csv/a/injured_R_leg_walk_ff_loop_180_003__A173.csv",
        "move_duration_frames": 100,
      },
      {
        "package": "Dances",
        "category": "Basic Locomotion Neutral",
        "content_type_of_movement": "walking",
        "is_mirror": False,
        "filename": "walk_ff_loop_180_R_002__A002",
        "content_name": "walk_ff_loop_180_R",
        "move_g1_path": "g1/csv/a/walk_ff_loop_180_R_002__A002.csv",
        "move_duration_frames": 100,
      },
    ]
  )
  sel = select_walk_rows(df)
  assert list(sel["filename"]) == ["walk_ff_loop_180_R_001__A001"]
