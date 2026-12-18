"""Per-task specs for the multi-encoder actor.

A ``TaskSpec`` bundles everything needed to route one task through the actor:
the goal width and two pure functions that turn either a motion clip
(training) or a user-supplied command (inference) into the ``goal_obs``
tensor the encoder consumes. Reward is motion-tracking for every
task and lives in the WM env, not here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, wrap_to_pi
from tensordict import TensorDict

from supermimic.representations import actor_goal_dim


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
  """Planar heading (rad) from root quaternion ``(w, x, y, z)``."""
  forward = quat_apply(
    quat,
    torch.tensor([1.0, 0.0, 0.0], device=quat.device, dtype=quat.dtype).expand(
      quat.shape[0], 3
    ),
  )
  return torch.atan2(forward[:, 1], forward[:, 0])


def speed_bearing_to_twist(
  speed: torch.Tensor,
  bearing: torch.Tensor,
  robot_yaw: torch.Tensor,
  *,
  heading_control_stiffness: float = 0.5,
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14),
  cross_track_error: torch.Tensor | None = None,
  cross_track_stiffness: float = 0.3,
) -> torch.Tensor:
  """Map world azimuth command to body-frame twist ``[vx, vy, wz]``.

  Walks forward at ``speed`` while yaw-rate-correcting toward ``bearing``
  (same outer loop as mjlab ``UniformVelocityCommand`` heading mode).

  Optional ``cross_track_error`` adds Unitree/legged_gym path correction:
  signed lateral offset into the yaw-rate command (``-lat`` when ``lat`` is left
  of the bearing line), so the robot steers back onto the commanded path.
  """
  heading_error = wrap_to_pi(bearing - robot_yaw)
  wz = heading_control_stiffness * heading_error
  if cross_track_error is not None and cross_track_stiffness != 0.0:
    wz = wz + cross_track_stiffness * cross_track_error
  wz = torch.clamp(wz, min=ang_vel_z_range[0], max=ang_vel_z_range[1])
  zeros = torch.zeros_like(speed)
  return torch.stack([speed, zeros, wz], dim=-1)


def cross_track_error_from_pose(
  pos_xy: torch.Tensor,
  origin_xy: torch.Tensor,
  bearing: torch.Tensor,
) -> torch.Tensor:
  """Signed cross-track error for ``speed_bearing_to_twist`` (Unitree convention).

  ``lat`` is left-of-bearing displacement; returned value is ``-lat`` so positive
  left offset yields a rightward (negative) yaw-rate correction when stiffness>0.
  ``pos_xy``/``origin_xy`` are ``(..., 2)``; ``bearing`` broadcasts over batch.
  """
  delta = pos_xy - origin_xy
  # lat = -dx sin θ + dy cos θ
  lat = -delta[..., 0] * torch.sin(bearing) + delta[..., 1] * torch.cos(bearing)
  return -lat


if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.representations import StateRepresentation


@dataclass(frozen=True)
class ContinuousGoalSpec:
  """Slider control for one raw-goal dim (viewer UI)."""

  name: str
  min: float
  max: float
  step: float
  default: float


@dataclass(frozen=True)
class DiscreteGoalSpec:
  """Dropdown control for one raw-goal dim with a fixed value set."""

  name: str
  choices: tuple[float, ...]
  default: float


type GoalSpec = ContinuousGoalSpec | DiscreteGoalSpec


ExtractFromMotion = Callable[["MotionLoader", torch.Tensor, torch.Tensor], torch.Tensor]
BuildInferenceGoalObs = Callable[[torch.Tensor], torch.Tensor]
PrecomputeReplayGoal = Callable[["MotionLoader"], torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
  """Contract for one task slot of the multi-encoder actor."""

  name: str
  goal_dim: int
  extract_training_goal: ExtractFromMotion
  goal_specs: tuple[GoalSpec, ...] = ()
  build_inference_goal_obs: BuildInferenceGoalObs | None = None
  raw_goal_dim: int = 0
  precompute_replay_goal: PrecomputeReplayGoal | None = None
  """Optional noise-free per-frame command table for ONNX-export sanity
  checks and viewer replay mode. Returns shape ``(num_frames, raw_goal_dim)``."""


def build_actor_obs_td(
  goals_by_name: dict[str, torch.Tensor],
  history: torch.Tensor,
  critic: torch.Tensor | None = None,
) -> TensorDict:
  """``history`` (B, H, obs_dim) (+ optional ``critic``) plus one ``goal_<name>``
  key per task. The newest frame ``history[:, -1]`` is the current obs."""
  obs: dict[str, torch.Tensor] = {"history": history}
  if critic is not None:
    obs["critic"] = critic
  obs.update({f"goal_{name}": goal for name, goal in goals_by_name.items()})
  return TensorDict(obs, batch_size=[history.shape[0]], device=history.device)


def make_motion_task(representation: "StateRepresentation", num_goals: int) -> TaskSpec:
  """Motion-tracking task: goal is the full motion target (actor side)."""

  def extract(motion, motion_times, aux_state):
    _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
    return actor_goal

  return TaskSpec(
    name="motion",
    goal_dim=actor_goal_dim(num_goals),
    extract_training_goal=extract,
  )


def make_velocity_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
  window_frames: int,
  command_noise: tuple[float, float, float],
  device: str = "cpu",
  *,
  wz_zero_prob: float = 0.0,
  wz_turn_prob: float = 0.0,
  wz_turn_rates: tuple[float, ...] = (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6),
) -> TaskSpec:
  """Velocity-command task: 3D body-frame ``[vx_b, vy_b, wz_b]``.

  Matches mjlab's velocity-tracking command convention: linear x/y in the
  root body frame, yaw rate about the body z-axis. At training time the
  command is projected from the motion's root velocity into the body frame
  and perturbed by fresh per-step uniform noise (``command_noise``,
  per-axis half-width) clamped to the configured ranges; at inference time
  the slider widgets supply it directly.

  Optional yaw curriculum (after noise, before clamp):
  - ``wz_zero_prob``: force ``wz=0`` so a CW residual is explicitly wrong
  - ``wz_turn_prob``: replace ``wz`` with a sample from ``wz_turn_rates``

  ``window_frames`` controls a centered mean over N motion frames around
  ``t`` (``0`` or ``1`` = raw instantaneous). The reference motion is
  known offline, so there is no causality constraint — centering avoids
  the ~N/2 * dt lag a causal window would introduce. The window clamps to
  the concatenated motion array (not per clip), so frames within ~N/2 of a
  clip boundary average in a neighbouring clip's velocity.
  """
  lo = torch.tensor(
    [lin_vel_x_range[0], lin_vel_y_range[0], ang_vel_z_range[0]], device=device
  )
  hi = torch.tensor(
    [lin_vel_x_range[1], lin_vel_y_range[1], ang_vel_z_range[1]], device=device
  )
  noise_half = torch.tensor(command_noise, device=device)
  turn_rates = torch.tensor(wz_turn_rates, device=device, dtype=torch.float32)

  def _clamp(cmd):
    return torch.clamp(cmd, lo.to(cmd.device), hi.to(cmd.device))

  def _centered_mean(track, motion_times):
    if window_frames <= 1:
      return track[motion_times]
    half = window_frames // 2
    offsets = (
      torch.arange(window_frames, device=motion_times.device, dtype=motion_times.dtype)
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(min=0, max=track.shape[0] - 1)
    return track[idx].mean(dim=1)

  def _body_frame_cmd(motion, times, quat):
    v_b = quat_apply_inverse(quat, _centered_mean(motion.root_lin_vel_w, times))
    w_b = quat_apply_inverse(quat, _centered_mean(motion.root_ang_vel_w, times))
    return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)

  def _apply_wz_curriculum(cmd: torch.Tensor) -> torch.Tensor:
    # Keep this CUDA-graph safe: no host sync (``.any()`` / ``.item()`` / bool()).
    if wz_zero_prob <= 0.0 and wz_turn_prob <= 0.0:
      return cmd
    out = cmd.clone()
    n = out.shape[0]
    u = torch.rand(n, device=out.device)
    wz = out[:, 2]
    if wz_zero_prob > 0.0:
      wz = torch.where(u < wz_zero_prob, torch.zeros_like(wz), wz)
    if wz_turn_prob > 0.0 and turn_rates.numel() > 0:
      # Sample turns on a disjoint band after the zero band.
      turn_mask = (u >= wz_zero_prob) & (u < wz_zero_prob + wz_turn_prob)
      rates = turn_rates.to(device=out.device, dtype=out.dtype)
      idx = torch.randint(0, rates.numel(), (n,), device=out.device)
      wz = torch.where(turn_mask, rates[idx], wz)
    out[:, 2] = wz
    return out

  def extract(motion, motion_times, aux_state):
    cmd = _body_frame_cmd(motion, motion_times, aux_state[:, 3:7])
    noise = (torch.rand_like(cmd) * 2 - 1) * noise_half.to(cmd.device)
    return _clamp(_apply_wz_curriculum(cmd + noise))

  def precompute_replay_goal(motion):
    """Project each frame's centered-mean world velocity into the body frame
    using the motion's reference root quat (on-manifold assumption); no noise
    added, but cfg range clamping is preserved so the encoder sees the same
    value distribution as training.
    """
    device = motion.root_lin_vel_w.device
    times = torch.arange(motion.root_lin_vel_w.shape[0], device=device)
    cmd = _body_frame_cmd(motion, times, motion.root_quat_w)
    return _clamp(cmd)

  return TaskSpec(
    name="velocity",
    goal_dim=3,
    extract_training_goal=extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=3,
    precompute_replay_goal=precompute_replay_goal,
  )


@dataclass(frozen=True)
class VelocityTaskCfg:
  """Body-frame velocity-command task."""

  lin_vel_x_range: tuple[float, float] = (-1.5, 1.5)
  lin_vel_y_range: tuple[float, float] = (-0.5, 0.5)
  ang_vel_z_range: tuple[float, float] = (-3.14, 3.14)
  window_frames: int = 25
  """Centered-mean window over motion-velocity command. 0/1 = raw instantaneous."""
  command_noise: tuple[float, float, float] = (0.5, 0.5, 0.785)
  """Uniform noise half-width per axis (lin_x, lin_y, ang_z) added to the
  velocity command each step, then clamped to the configured ranges."""
  wz_zero_prob: float = 0.2
  """Fraction of training steps that force ``wz=0`` (kill CW residual)."""
  wz_turn_prob: float = 0.25
  """Fraction of training steps that replace ``wz`` with a turn-rate sample."""
  wz_turn_rates: tuple[float, ...] = (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6)
  """Discrete body yaw rates used by ``wz_turn_prob``."""


@dataclass(frozen=True)
class TasksCfg:
  """Per-task hyperparameters. Field order defines slot block ordering."""

  velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)


def resolve_task_specs(
  tasks: TasksCfg,
  representation: "StateRepresentation",
  num_goals: int,
  device: str = "cpu",
) -> list[TaskSpec]:
  return [
    make_motion_task(representation, num_goals),
    make_velocity_task(
      tasks.velocity.lin_vel_x_range,
      tasks.velocity.lin_vel_y_range,
      tasks.velocity.ang_vel_z_range,
      tasks.velocity.window_frames,
      tasks.velocity.command_noise,
      device,
      wz_zero_prob=tasks.velocity.wz_zero_prob,
      wz_turn_prob=tasks.velocity.wz_turn_prob,
      wz_turn_rates=tasks.velocity.wz_turn_rates,
    ),
  ]
