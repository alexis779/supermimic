"""Windowed means of the SuperMimic tracking-reward breakdown."""

from __future__ import annotations

import torch

from supermimic.utils.tracking_reward import tracking_reward_terms

REWARD_LOG_KEYS = (
  "root_pos",
  "root_ori",
  "body_pos",
  "body_ori",
  "body_lin_vel",
  "body_ang_vel",
  "cmd_lin_vel",
  "cmd_yaw_rate",
  "cmd_heading",
  "waist_roll",
  "hip_pos",
  "torso_upright",
  "action_rate",
  "joint_limit",
  "total",
  "heading_err",
)


def reward_terms_from_state(
  representation,
  motion,
  state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  motion_times: torch.Tensor,
  velocity_cmd: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
  """Score one post-step state with the same terms the world-model env uses."""
  rep_state = representation.represent(state)
  aux_state = representation.extract_aux_state(state)
  return tracking_reward_terms(
    aux_state,
    *representation.world_frame_bodies(aux_state, rep_state),
    representation.joint_state(rep_state),
    action,
    last_action,
    *motion.body_state(motion_times),
    representation._soft_joint_pos_limits,
    representation.dt,
    velocity_cmd=velocity_cmd,
  )


class RewardLog:
  """Mean of each reward term over the steps since the last flush."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self._sums: dict[str, torch.Tensor] = {}
    self._count = 0

  def add(self, terms: dict[str, torch.Tensor]) -> None:
    if terms["total"].numel() == 0:
      return
    self._count += int(terms["total"].numel())
    for key in REWARD_LOG_KEYS:
      if key not in terms:
        continue
      total = terms[key].sum()
      self._sums[key] = total if key not in self._sums else self._sums[key] + total

  def flush(self) -> dict[str, float]:
    if self._count == 0:
      self.reset()
      return {}
    out = {
      f"Reward/{key}": float(total / self._count) for key, total in self._sums.items()
    }
    self.reset()
    return out
