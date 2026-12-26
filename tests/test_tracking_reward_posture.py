"""Posture priors in ``tracking_reward`` must punish waist-roll lean."""

from __future__ import annotations

import torch

from supermimic.utils.tracking_reward import tracking_reward, tracking_reward_terms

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


def test_velocity_cmd_wz_mismatch_is_costly() -> None:
  """Commanded yaw-rate tracking must punish ignoring wz_cmd."""
  args = _base_args()
  batch = args["aux_state"].shape[0]
  cmd = torch.zeros(batch, 3)
  cmd[:, 2] = 0.4
  matched = tracking_reward(**args, velocity_cmd=cmd, cmd_lin_vel_weight=0.0)
  # Pred ang vel is zero in world (= body for identity quat) → mismatch vs 0.4.
  mismatched = tracking_reward(
    **{**args, "pred_ang_vel": args["pred_ang_vel"]},
    velocity_cmd=cmd,
    cmd_lin_vel_weight=0.0,
  )
  # Perfect match: set body wz = 0.4.
  good_ang = args["pred_ang_vel"].clone()
  good_ang[..., 0, 2] = 0.4
  followed = tracking_reward(
    **{**args, "pred_ang_vel": good_ang},
    velocity_cmd=cmd,
    cmd_lin_vel_weight=0.0,
  )
  assert float((followed - mismatched).mean()) > 0.01
  # Matched without cmd terms uses default zeros; with cmd=0.4 zeros should score lower.
  zero_cmd = torch.zeros(batch, 3)
  zero_ok = tracking_reward(**args, velocity_cmd=zero_cmd, cmd_lin_vel_weight=0.0)
  assert float((zero_ok - matched).mean()) > 0.01


def test_velocity_cmd_lin_tracks_body_frame() -> None:
  args = _base_args()
  batch = args["aux_state"].shape[0]
  cmd = torch.zeros(batch, 3)
  cmd[:, 0] = 0.55
  good_lin = args["pred_lin_vel"].clone()
  good_lin[..., 0, 0] = 0.55
  followed = tracking_reward(
    **{**args, "pred_lin_vel": good_lin},
    velocity_cmd=cmd,
    cmd_ang_vel_z_weight=0.0,
  )
  ignored = tracking_reward(**args, velocity_cmd=cmd, cmd_ang_vel_z_weight=0.0)
  assert float((followed - ignored).mean()) > 0.005


def test_cmd_heading_mismatch_is_costly() -> None:
  """Absolute yaw vs motion-root heading must matter when velocity_cmd is set."""
  args = _base_args()
  batch = args["aux_state"].shape[0]
  cmd = torch.zeros(batch, 3)
  matched_on = tracking_reward(
    **args, velocity_cmd=cmd, cmd_lin_vel_weight=0.0, cmd_ang_vel_z_weight=0.0
  )
  matched_off = tracking_reward(
    **args,
    velocity_cmd=cmd,
    cmd_lin_vel_weight=0.0,
    cmd_ang_vel_z_weight=0.0,
    cmd_heading_weight=0.0,
  )
  # Perfect heading → term ≈ weight * dt.
  assert float((matched_on - matched_off).mean()) > 0.02

  yaw = torch.deg2rad(torch.tensor(25.0))
  aux = args["aux_state"].clone()
  aux[:, 3] = torch.cos(yaw / 2)
  aux[:, 6] = torch.sin(yaw / 2)
  yawed = {**args, "aux_state": aux}
  mis_on = tracking_reward(
    **yawed, velocity_cmd=cmd, cmd_lin_vel_weight=0.0, cmd_ang_vel_z_weight=0.0
  )
  mis_off = tracking_reward(
    **yawed,
    velocity_cmd=cmd,
    cmd_lin_vel_weight=0.0,
    cmd_ang_vel_z_weight=0.0,
    cmd_heading_weight=0.0,
  )
  # Large heading error → heading bonus nearly vanishes.
  assert float((mis_on - mis_off).mean()) < 0.005
  assert float((matched_on - matched_off).mean()) > float((mis_on - mis_off).mean()) + 0.01


def test_hip_pos_deviation_lowers_reward() -> None:
  """Unitree hip_pos: hip roll/yaw away from 0 must lower reward."""
  args = _base_args()
  upright = tracking_reward(**args)
  leaned = args["joint_state"].clone()
  # left_hip_roll=1, left_hip_yaw=2
  leaned[:, 1] = 0.25
  leaned[:, 2] = -0.25
  leaned_r = tracking_reward(**{**args, "joint_state": leaned})
  assert float((upright - leaned_r).mean()) > 0.005


def test_reward_terms_sum_to_tracking_reward() -> None:
  """Logged term contributions must reconstruct the scalar training reward."""
  args = _base_args()
  cmd = torch.tensor([[0.6, 0.0, 0.2]]).expand(args["aux_state"].shape[0], 3)
  total = tracking_reward(**args, velocity_cmd=cmd)
  terms = tracking_reward_terms(**args, velocity_cmd=cmd)
  parts = (
    terms["root_pos"]
    + terms["root_ori"]
    + terms["body_pos"]
    + terms["body_ori"]
    + terms["body_lin_vel"]
    + terms["body_ang_vel"]
    + terms["cmd_lin_vel"]
    + terms["cmd_yaw_rate"]
    + terms["cmd_heading"]
    + terms["waist_roll"]
    + terms["hip_pos"]
    + terms["torso_upright"]
    + terms["action_rate"]
    + terms["joint_limit"]
  )
  assert torch.allclose(parts, terms["total"])
  assert torch.allclose(terms["total"], total)
