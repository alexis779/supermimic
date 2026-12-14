"""Posture priors in ``tracking_reward`` must punish waist-roll lean."""

from __future__ import annotations

import torch

from supermimic.utils.tracking_reward import tracking_reward

NUM_BODIES = 14
NUM_JOINTS = 29
TORSO = 7
WAIST_ROLL = 13


def _identity_rot(batch: int, bodies: int = NUM_BODIES) -> torch.Tensor:
  rot = torch.eye(3).view(1, 1, 3, 3).expand(batch, bodies, 3, 3).clone()
  return rot


def _base_args(batch: int = 4) -> dict:
  pos = torch.zeros(batch, NUM_BODIES, 3)
  rot = _identity_rot(batch)
  lin = torch.zeros(batch, NUM_BODIES, 3)
  ang = torch.zeros(batch, NUM_BODIES, 3)
  joint = torch.zeros(batch, NUM_JOINTS * 2)
  action = torch.zeros(batch, NUM_JOINTS)
  aux = torch.zeros(batch, 7)
  aux[:, 3] = 1.0  # identity quat wxyz
  target_quat = torch.zeros(batch, NUM_BODIES, 4)
  target_quat[..., 0] = 1.0
  return dict(
    aux_state=aux,
    pred_pos=pos,
    pred_rot_mat=rot,
    pred_lin_vel=lin,
    pred_ang_vel=ang,
    joint_state=joint,
    action=action,
    last_action=action.clone(),
    target_pos=pos.clone(),
    target_quat=target_quat,
    target_lin_vel=lin.clone(),
    target_ang_vel=ang.clone(),
    soft_joint_pos_limits=torch.tensor([[-1.0, 1.0]]).expand(NUM_JOINTS, 2),
    dt=0.02,
  )


def test_waist_roll_lean_lowers_reward() -> None:
  args = _base_args()
  upright = tracking_reward(**args)
  leaned = args["joint_state"].clone()
  leaned[:, WAIST_ROLL] = torch.deg2rad(torch.tensor(-12.0))
  args_lean = {**args, "joint_state": leaned}
  leaned_r = tracking_reward(**args_lean)
  # 12° / 0.08 rad std ≈ 2.6σ → posture term nearly zero → clear gap.
  assert float((upright - leaned_r).mean()) > 0.01


def test_torso_tilt_lowers_reward() -> None:
  args = _base_args()
  upright = tracking_reward(**args)
  rot = args["pred_rot_mat"].clone()
  # Rotate torso +Z toward +Y (~15° lean).
  angle = torch.deg2rad(torch.tensor(15.0))
  c, s = torch.cos(angle), torch.sin(angle)
  rot[:, TORSO, :, 2] = torch.tensor([0.0, s, c])
  rot[:, TORSO, :, 1] = torch.tensor([0.0, c, -s])
  tilted = tracking_reward(**{**args, "pred_rot_mat": rot})
  assert float((upright - tilted).mean()) > 0.005


def test_zero_waist_matches_disabled_posture_weight() -> None:
  args = _base_args()
  with_prior = tracking_reward(**args)
  without = tracking_reward(**args, waist_roll_weight=0.0, torso_upright_weight=0.0)
  # With perfect posture, priors add weight*dt each (1.0 + 1.0) * dt.
  assert torch.allclose(with_prior - without, torch.full_like(with_prior, 0.04), atol=1e-5)


def test_ang_vel_mismatch_is_costly() -> None:
  """Tighter ang-vel kernel (std=0.8) must punish a clear yaw-rate error."""
  args = _base_args()
  matched = tracking_reward(**args)
  bad = args["pred_ang_vel"].clone()
  bad[..., 2] = 0.5  # rad/s yaw-rate error vs zero target
  mismatched = tracking_reward(**{**args, "pred_ang_vel": bad})
  assert float((matched - mismatched).mean()) > 0.005
