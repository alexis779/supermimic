"""Shared helpers for SuperMimic play / demo rollouts."""

from __future__ import annotations

import torch


def disable_motion_wrap_teleport(env) -> None:
  """Keep the motion timeline looping without writing reference pose to sim.

  mjlab's ``MotionCommand`` resamples at clip end and teleports the robot onto
  the next clip's start pose. For velocity/azimuth demos the policy is driven by
  twist goals, so that teleport shows up as a sudden pose discontinuity (often
  near ~5 s for short walk clips). This keeps the reference index wrapping while
  leaving the simulated robot state untouched.
  """
  cmd = env.unwrapped.command_manager.get_term("motion")

  def _resample_timeline_only(env_ids: torch.Tensor) -> None:
    ends = cmd.motion.motion_ends
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    # Wrap fired because time_steps equals an exclusive clip end; rewind that clip.
    cur = cmd.time_steps[env_ids]
    clip_idx = torch.searchsorted(ends, cur).clamp(max=len(starts) - 1)
    frames = starts[clip_idx]
    on_last = torch.isin(frames, ends - 1)
    frames = torch.where(on_last, frames - 1, frames)
    cmd.set_time_steps(env_ids, frames)
    # Intentionally skip _write_reference_state_to_sim / robot.reset.
    cmd._pending_forward = False

  cmd._resample_command = _resample_timeline_only  # type: ignore[method-assign]
