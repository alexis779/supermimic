"""Publish a mjlab-compatible motion.npz to an HF dataset (one-time).

Downloads a public G1 LAFAN CSV from ``lvhaidong/LAFAN1_Retargeting_Dataset``,
converts it with mjlab's CSV motion loader, and uploads ``motion.npz`` under
``--repo-id`` (default ``alexis779/supermimic-motions``).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from mjlab.scripts.csv_to_npz import MotionLoader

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


def convert_csv_to_npz(csv_path: Path, out_path: Path, *, output_fps: float = 50.0) -> None:
  motion = MotionLoader(
    motion_file=str(csv_path),
    joint_names=G1_JOINT_NAMES,
    input_fps=30,
    output_fps=output_fps,
    line_range=None,
    device="cpu",
  )
  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    out_path,
    fps=np.array([output_fps]),
    joint_names=np.array(G1_JOINT_NAMES),
    joint_pos=motion.motion_dof_poss.cpu().numpy(),
    joint_vel=motion.motion_dof_vels.cpu().numpy(),
    root_pos_w=motion.motion_base_poss.cpu().numpy(),
    root_quat_w=motion.motion_base_rots.cpu().numpy(),
    root_lin_vel_w=motion.motion_base_lin_vels.cpu().numpy(),
    root_ang_vel_w=motion.motion_base_ang_vels.cpu().numpy(),
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--repo-id", default="alexis779/supermimic-motions")
  parser.add_argument("--csv", default="g1/dance1_subject1.csv")
  parser.add_argument("--private", action="store_true")
  parser.add_argument(
    "--local-only",
    action="store_true",
    help="Write data/motion.npz locally without uploading.",
  )
  args = parser.parse_args()

  csv_path = Path(
    hf_hub_download(
      "lvhaidong/LAFAN1_Retargeting_Dataset",
      repo_type="dataset",
      filename=args.csv,
    )
  )
  staging = Path("/tmp/supermimic_motions_upload")
  if staging.exists():
    shutil.rmtree(staging)
  staging.mkdir(parents=True)
  motion_path = staging / "motion.npz"
  convert_csv_to_npz(csv_path, motion_path)
  local = Path("data/motion.npz")
  local.parent.mkdir(parents=True, exist_ok=True)
  shutil.copy2(motion_path, local)
  print(f"[INFO] Wrote local {local}")

  (staging / "README.md").write_text(
    "# SuperMimic motions\n\n"
    "mjlab-compatible `motion.npz` for SuperMimic G1 training, converted from "
    f"`lvhaidong/LAFAN1_Retargeting_Dataset` (`{args.csv}`).\n"
  )

  if args.local_only:
    return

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
