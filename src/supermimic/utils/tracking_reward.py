"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.

Also includes mjlab-velocity-style posture priors (waist roll + torso upright) so
velocity-only training cannot freely lean the torso while the pelvis stays good.

When ``velocity_cmd`` is provided (body-frame ``[vx, vy, wz]``), adds command
tracking terms so the policy is rewarded for following the velocity goal — not
only the motion reference. This closes the goal/reward mismatch created by the
online ``wz`` curriculum (forced zero / held turns on straight clips).

Also ports Unitree G1 anti-drift fine-tune terms (prakash-aryan):
- absolute heading match vs motion-root yaw (not only ``wz`` derivative)
- hip roll/yaw near default (Unitree ``hip_pos``) to suppress lateral drift cause
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
  wrap_to_pi,
  yaw_quat,
)

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul

# Positive weights inside ``tracking_reward`` (used for ``max_step_reward``).
# Tracking: 0.5 + 0.5 + 1 + 1 + 1 + 1 = 5.0; posture: waist_roll 1.0 + upright 1.0;
# optional cmd tracking: lin 1.0 + wz 1.5 + heading 1.5 = 4.0; hip_pos 1.0 → ceiling 12.0.
TRACKING_REWARD_MAX_POSITIVE_WEIGHT = 12.0

# Unitree G1 defaults matching SuperMimic tracking ``body_names`` / joint order.
_G1_TORSO_BODY_INDEX = 7  # torso_link
_G1_WAIST_ROLL_JOINT_INDEX = 13  # waist_roll_joint
_WAIST_ROLL_STD = 0.08  # rad; mjlab velocity posture scale
_WAIST_ROLL_WEIGHT = 1.0
_TORSO_UPRIGHT_STD = 0.447  # ~sqrt(0.2); mjlab-like projected-gravity scale
_TORSO_UPRIGHT_WEIGHT = 1.0
_CMD_LIN_VEL_WEIGHT = 1.0
_CMD_LIN_VEL_STD = 0.5
_CMD_ANG_VEL_Z_WEIGHT = 1.5
_CMD_ANG_VEL_Z_STD = 0.4
# Absolute heading vs motion-root yaw (Unitree yaw_penalty analogue, Gaussian).
_CMD_HEADING_WEIGHT = 1.5
_CMD_HEADING_STD = 0.25  # rad; ~14°
# Hip roll/yaw near default (Unitree hip_pos). Indices in G1 29-DOF joint order.
_G1_HIP_ROLL_YAW_INDICES = (1, 2, 7, 8)  # L/R hip_roll, hip_yaw
_HIP_POS_WEIGHT = 1.0
_HIP_POS_STD = 0.1  # rad


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  *,
  velocity_cmd: torch.Tensor | None = None,
  waist_roll_joint_index: int = _G1_WAIST_ROLL_JOINT_INDEX,
  torso_body_index: int = _G1_TORSO_BODY_INDEX,
  waist_roll_std: float = _WAIST_ROLL_STD,
  waist_roll_weight: float = _WAIST_ROLL_WEIGHT,
  torso_upright_std: float = _TORSO_UPRIGHT_STD,
  torso_upright_weight: float = _TORSO_UPRIGHT_WEIGHT,
  cmd_lin_vel_weight: float = _CMD_LIN_VEL_WEIGHT,
  cmd_lin_vel_std: float = _CMD_LIN_VEL_STD,
  cmd_ang_vel_z_weight: float = _CMD_ANG_VEL_Z_WEIGHT,
  cmd_ang_vel_z_std: float = _CMD_ANG_VEL_Z_STD,
  cmd_heading_weight: float = _CMD_HEADING_WEIGHT,
  cmd_heading_std: float = _CMD_HEADING_STD,
  hip_pos_weight: float = _HIP_POS_WEIGHT,
  hip_pos_std: float = _HIP_POS_STD,
  hip_roll_yaw_indices: tuple[int, ...] = _G1_HIP_ROLL_YAW_INDICES,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.

  Posture priors (defaults tuned for Unitree G1):
  - ``waist_roll`` near 0 (stops a free torso lean while the pelvis tracks)
  - torso body +Z near world up

  Optional ``velocity_cmd`` (body-frame ``[vx, vy, wz]``) adds command-tracking
  terms on the predicted root twist so yaw-rate / heading goals are rewarded.
  """
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    # Tighter than the historical std=3.14 so residual yaw-rate bias is costly.
    (torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 0.8),
  ]
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)

  if velocity_cmd is not None:
    # Predicted root twist in the body frame (mjlab velocity-command convention).
    quat = aux_state[..., 3:7]
    v_b = quat_apply_inverse(quat, pred_lin_vel[..., 0, :])
    w_b = quat_apply_inverse(quat, pred_ang_vel[..., 0, :])
    lin_err = (v_b[..., 0] - velocity_cmd[..., 0]) ** 2 + (
      v_b[..., 1] - velocity_cmd[..., 1]
    ) ** 2
    wz_err = (w_b[..., 2] - velocity_cmd[..., 2]) ** 2
    if cmd_lin_vel_weight != 0.0:
      reward = reward + cmd_lin_vel_weight * torch.exp(
        -lin_err / cmd_lin_vel_std**2
      )
    if cmd_ang_vel_z_weight != 0.0:
      reward = reward + cmd_ang_vel_z_weight * torch.exp(
        -wz_err / cmd_ang_vel_z_std**2
      )
    # Absolute heading (yaw angle), not only yaw-rate — Unitree yaw_penalty.
    if cmd_heading_weight != 0.0:
      qw, qx, qy, qz = quat.unbind(-1)
      pred_yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
      tq = target_quat[..., 0, :]
      tw, tx, ty, tz = tq.unbind(-1)
      tgt_yaw = torch.atan2(2 * (tw * tz + tx * ty), 1 - 2 * (ty * ty + tz * tz))
      heading_err = wrap_to_pi(pred_yaw - tgt_yaw)
      reward = reward + cmd_heading_weight * torch.exp(
        -(heading_err / cmd_heading_std) ** 2
      )

  joint_pos, _ = joint_state.chunk(2, dim=-1)
  if waist_roll_weight != 0.0:
    waist_roll = joint_pos[..., waist_roll_joint_index]
    reward = reward + waist_roll_weight * torch.exp(
      -(waist_roll / waist_roll_std) ** 2
    )

  # Unitree hip_pos: keep hip roll/yaw near default (0) to reduce lateral drift.
  # Index with Python ints (not a CPU LongTensor) so CUDA-graph capture stays valid.
  if hip_pos_weight != 0.0 and len(hip_roll_yaw_indices) > 0:
    hip_err = torch.stack(
      [joint_pos[..., int(i)] for i in hip_roll_yaw_indices], dim=-1
    )
    hip_err_sq = torch.sum(hip_err**2, dim=-1)
    reward = reward + hip_pos_weight * torch.exp(-hip_err_sq / hip_pos_std**2)

  if torso_upright_weight != 0.0:
    # Body +Z expressed in world; upright when its XY components vanish.
    torso_z_world = pred_rot_mat[..., torso_body_index, :, 2]
    lean_sq = torso_z_world[..., 0] ** 2 + torso_z_world[..., 1] ** 2
    reward = reward + torso_upright_weight * torch.exp(
      -lean_sq / torso_upright_std**2
    )

  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (reward - 0.1 * action_rate - 2.0 * joint_limit)


def tracking_reward_terms(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  *,
  velocity_cmd: torch.Tensor | None = None,
  waist_roll_joint_index: int = _G1_WAIST_ROLL_JOINT_INDEX,
  torso_body_index: int = _G1_TORSO_BODY_INDEX,
  waist_roll_std: float = _WAIST_ROLL_STD,
  waist_roll_weight: float = _WAIST_ROLL_WEIGHT,
  torso_upright_std: float = _TORSO_UPRIGHT_STD,
  torso_upright_weight: float = _TORSO_UPRIGHT_WEIGHT,
  cmd_lin_vel_weight: float = _CMD_LIN_VEL_WEIGHT,
  cmd_lin_vel_std: float = _CMD_LIN_VEL_STD,
  cmd_ang_vel_z_weight: float = _CMD_ANG_VEL_Z_WEIGHT,
  cmd_ang_vel_z_std: float = _CMD_ANG_VEL_Z_STD,
  cmd_heading_weight: float = _CMD_HEADING_WEIGHT,
  cmd_heading_std: float = _CMD_HEADING_STD,
  hip_pos_weight: float = _HIP_POS_WEIGHT,
  hip_pos_std: float = _HIP_POS_STD,
  hip_roll_yaw_indices: tuple[int, ...] = _G1_HIP_ROLL_YAW_INDICES,
) -> dict[str, torch.Tensor]:
  """Per-term contributions of ``tracking_reward``, already scaled by ``dt``.

  Positive terms are the Gaussian kernels. ``action_rate`` and ``joint_limit``
  are the signed penalties, so the term values sum to ``total``.
  """
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos, target_quat, target_lin_vel, target_ang_vel, aux_state
  )
  zeros = torch.zeros(aux_state.shape[0], device=aux_state.device, dtype=aux_state.dtype)
  terms = {
    "root_pos": 0.5
    * torch.exp(
      -torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1) / 0.3**2
    ),
    "root_ori": 0.5
    * torch.exp(
      -(
        rotation_error_magnitude(
          pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
        )
        ** 2
      )
      / 0.4**2
    ),
    "body_pos": torch.exp(
      -torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1) / 0.3**2
    ),
    "body_ori": torch.exp(
      -(rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1) / 0.4**2
    ),
    "body_lin_vel": torch.exp(
      -torch.sum((pred_lin_vel - tgt_lin_vel) ** 2, dim=-1).mean(-1) / 1.0**2
    ),
    "body_ang_vel": torch.exp(
      -torch.sum((pred_ang_vel - tgt_ang_vel) ** 2, dim=-1).mean(-1) / 0.8**2
    ),
    "cmd_lin_vel": zeros,
    "cmd_yaw_rate": zeros,
    "cmd_heading": zeros,
    "waist_roll": zeros,
    "hip_pos": zeros,
    "torso_upright": zeros,
  }

  if velocity_cmd is not None:
    quat = aux_state[..., 3:7]
    v_b = quat_apply_inverse(quat, pred_lin_vel[..., 0, :])
    w_b = quat_apply_inverse(quat, pred_ang_vel[..., 0, :])
    lin_err = (v_b[..., 0] - velocity_cmd[..., 0]) ** 2 + (
      v_b[..., 1] - velocity_cmd[..., 1]
    ) ** 2
    wz_err = (w_b[..., 2] - velocity_cmd[..., 2]) ** 2
    if cmd_lin_vel_weight != 0.0:
      terms["cmd_lin_vel"] = cmd_lin_vel_weight * torch.exp(
        -lin_err / cmd_lin_vel_std**2
      )
    if cmd_ang_vel_z_weight != 0.0:
      terms["cmd_yaw_rate"] = cmd_ang_vel_z_weight * torch.exp(
        -wz_err / cmd_ang_vel_z_std**2
      )
    if cmd_heading_weight != 0.0:
      qw, qx, qy, qz = quat.unbind(-1)
      pred_yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
      tq = target_quat[..., 0, :]
      tw, tx, ty, tz = tq.unbind(-1)
      tgt_yaw = torch.atan2(2 * (tw * tz + tx * ty), 1 - 2 * (ty * ty + tz * tz))
      heading_err = wrap_to_pi(pred_yaw - tgt_yaw)
      terms["cmd_heading"] = cmd_heading_weight * torch.exp(
        -(heading_err / cmd_heading_std) ** 2
      )
      terms["heading_err"] = heading_err

  joint_pos, _ = joint_state.chunk(2, dim=-1)
  if waist_roll_weight != 0.0:
    waist_roll = joint_pos[..., waist_roll_joint_index]
    terms["waist_roll"] = waist_roll_weight * torch.exp(
      -(waist_roll / waist_roll_std) ** 2
    )
  if hip_pos_weight != 0.0 and len(hip_roll_yaw_indices) > 0:
    hip_err = torch.stack(
      [joint_pos[..., int(i)] for i in hip_roll_yaw_indices], dim=-1
    )
    hip_err_sq = torch.sum(hip_err**2, dim=-1)
    terms["hip_pos"] = hip_pos_weight * torch.exp(-hip_err_sq / hip_pos_std**2)
  if torso_upright_weight != 0.0:
    torso_z_world = pred_rot_mat[..., torso_body_index, :, 2]
    lean_sq = torso_z_world[..., 0] ** 2 + torso_z_world[..., 1] ** 2
    terms["torso_upright"] = torso_upright_weight * torch.exp(
      -lean_sq / torso_upright_std**2
    )

  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  scaled = {name: dt * value for name, value in terms.items() if name != "heading_err"}
  if "heading_err" in terms:
    scaled["heading_err"] = terms["heading_err"]
  scaled["action_rate"] = dt * (-0.1 * action_rate)
  scaled["joint_limit"] = dt * (-2.0 * joint_limit)
  scaled["total"] = (
    scaled["root_pos"]
    + scaled["root_ori"]
    + scaled["body_pos"]
    + scaled["body_ori"]
    + scaled["body_lin_vel"]
    + scaled["body_ang_vel"]
    + scaled["cmd_lin_vel"]
    + scaled["cmd_yaw_rate"]
    + scaled["cmd_heading"]
    + scaled["waist_roll"]
    + scaled["hip_pos"]
    + scaled["torso_upright"]
    + scaled["action_rate"]
    + scaled["joint_limit"]
  )
  return scaled
