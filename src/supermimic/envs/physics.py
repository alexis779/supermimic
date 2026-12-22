"""Simulator-agnostic surface the collector reads and steps.

The world-model learner never touches this. Only the data collector does,
so a MuJoCo env and a Genesis env can fill the same replay buffer.
"""

from __future__ import annotations

from typing import Protocol

import torch


class PhysicsEnv(Protocol):
    """One control step of a batched humanoid, in the gencoord layout.

    ``full_state`` is ``[root_pos(3), root_quat(4), q(J), root_lin_vel(3),
    root_ang_vel(3), dq(J)]``. ``step`` consumes raw policy actions; the
    implementation applies ``action * scale + offset`` and holds it for
    ``decimation`` physics steps.
    """

    num_envs: int
    step_dt: float
    decimation: int
    num_joints: int

    def reset(self, env_ids: torch.Tensor | None = None) -> None: ...

    def step(self, raw_actions: torch.Tensor) -> None: ...

    def full_state(self) -> torch.Tensor: ...

    def default_joint_pos(self) -> torch.Tensor: ...

    def action_scale(self) -> torch.Tensor: ...

    def action_offset(self) -> torch.Tensor: ...

    def soft_joint_limits(self) -> torch.Tensor: ...

    def foot_friction(self) -> torch.Tensor: ...

    def base_com(self) -> torch.Tensor: ...

    def encoder_bias(self) -> torch.Tensor: ...
