"""Load a packed walk directory into the mjlab motion command."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionLoader

from supermimic.envs.g1_constants import G1_XML, TRACKED_BODIES
from supermimic.envs.motion_clip import MotionClip


class PackedMotion:
  """MotionClip fields plus the body arrays mjlab's MotionCommand reads."""

  def __init__(
    self,
    path: Path,
    body_indexes: torch.Tensor,
    device: str | torch.device,
  ) -> None:
    clip = MotionClip(path, G1_XML, device=device)
    self.joint_pos = clip.joint_pos
    self.joint_vel = clip.joint_vel
    self.root_pos_w = clip.root_pos_w
    self.root_quat_w = clip.root_quat_w
    self.root_lin_vel_w = clip.root_lin_vel_w
    self.root_ang_vel_w = clip.root_ang_vel_w
    self.motion_ends = clip.motion_ends
    self.time_step_total = clip.time_step_total
    self.body_indexes = body_indexes
    self._clip = clip
    self.fk = clip.fk
    frames = torch.arange(clip.time_step_total, device=clip.joint_pos.device)
    pos, quat, lin, ang = clip.body_state(frames)
    self.body_pos_w = pos
    self.body_quat_w = quat
    self.body_lin_vel_w = lin
    self.body_ang_vel_w = ang

  def body_state(
    self, times: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return self._clip.body_state(times)


def _attach_npz_aliases(motion: MotionLoader) -> None:
  if not hasattr(motion, "motion_ends"):
    motion.motion_ends = torch.tensor(
      [motion.time_step_total], dtype=torch.long, device=motion.joint_pos.device
    )
  if not hasattr(motion, "root_quat_w"):
    motion.root_pos_w = motion.body_pos_w[:, 0]
    motion.root_quat_w = motion.body_quat_w[:, 0]
    motion.root_lin_vel_w = motion.body_lin_vel_w[:, 0]
    motion.root_ang_vel_w = motion.body_ang_vel_w[:, 0]
  if not hasattr(motion, "body_state"):
    def body_state(times: torch.Tensor):
      return (
        motion.body_pos_w[times],
        motion.body_quat_w[times],
        motion.body_lin_vel_w[times],
        motion.body_ang_vel_w[times],
      )
    motion.body_state = body_state


def _external_sampling(self: MotionCommand, env_ids: torch.Tensor) -> None:
  dist = getattr(self, "_external_distribution", None)
  if dist is None:
    self._uniform_sampling(env_ids)
    return
  bins = torch.multinomial(dist, len(env_ids), replacement=True)
  frames_per_bin = self.motion.time_step_total / max(self.bin_count, 1)
  offset = torch.rand(len(env_ids), device=self.device)
  steps = ((bins.float() + offset) * frames_per_bin).long()
  self.time_steps[env_ids] = steps.clamp(max=self.motion.time_step_total - 1)
  self.metrics["sampling_entropy"][:] = 1.0
  self.metrics["sampling_top1_prob"][:] = float(dist.max())
  self.metrics["sampling_top1_bin"][:] = float(dist.argmax()) / max(self.bin_count, 1)


def _set_sampling_distribution(self: MotionCommand, weights: torch.Tensor) -> None:
  weights = weights.to(device=self.device, dtype=torch.float32).clamp(min=0)
  total = weights.sum()
  if float(total) <= 0:
    self._external_distribution = None
    return
  self._external_distribution = weights / total


def install_motion_loader_patch() -> None:
  """Teach mjlab MotionLoader to open a packed walk directory."""
  if getattr(MotionLoader, "_supermimic_packed", False):
    return
  original = MotionLoader.__init__

  def __init__(
    self,
    motion_file: str,
    body_indexes: torch.Tensor,
    device: str = "cpu",
  ) -> None:
    path = Path(motion_file)
    if path.is_dir():
      packed = PackedMotion(path, body_indexes, device)
      self.__dict__.update(packed.__dict__)
      self.body_state = packed.body_state
      return
    original(self, motion_file, body_indexes, device)
    _attach_npz_aliases(self)

  MotionLoader.__init__ = __init__
  MotionLoader._supermimic_packed = True

  original_resample = MotionCommand._resample_command

  def _resample_command(self: MotionCommand, env_ids: torch.Tensor) -> None:
    if self.cfg.sampling_mode != "external":
      original_resample(self, env_ids)
      return
    _external_sampling(self, env_ids)
    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()
    # Reuse the stock pose/velocity noise and sim write by calling the tail of
    # the original method through a temporary uniform sample already stored.
    # The original method resamples first, so apply noise here the same way.
    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori = quat_mul(orientations_delta, root_ori)
    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel += rand_samples[:, :3]
    root_ang_vel += rand_samples[:, 3:]
    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids].clone()
    joint_pos += sample_uniform(
      self.cfg.joint_position_range[0],
      self.cfg.joint_position_range[1],
      joint_pos.shape,
      device=self.device,
    )
    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      joint_vel,
    )

  MotionCommand._resample_command = _resample_command
  MotionCommand.set_sampling_distribution = _set_sampling_distribution
