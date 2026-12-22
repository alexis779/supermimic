"""MuJoCo / mjlab implementation of :class:`PhysicsEnv`.

Every ``sim.model``, ``asset.data``, and action-manager read the collector
used to do inline lives here. The observation terms and ``SimContext`` call
these functions instead of touching the simulator themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supermimic.sim_context import CoMOffsetSpec, EncoderBiasSpec, FootFrictionSpec

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_FULL_STATE_ORDER = (
    "root_pos",
    "root_ori",
    "joint_pos",
    "root_lin_vel",
    "root_ang_vel",
    "joint_vel",
)


def _robot(env: object):
    return env.scene["robot"]


def gencoord_state_terms(env: object) -> dict[str, torch.Tensor]:
    """The six gencoord ``full_state`` columns, unconcatenated.

    Root position has the env origin removed, matching the observation group
    the MuJoCo collector used to build inline.
    """
    robot = _robot(env)
    data = robot.data
    return {
        "root_pos": data.root_link_pos_w - env.scene.env_origins,
        "root_ori": data.root_link_quat_w,
        "joint_pos": data.joint_pos,
        "root_lin_vel": data.root_link_lin_vel_w,
        "root_ang_vel": data.root_link_ang_vel_w,
        "joint_vel": data.joint_vel,
    }


def read_full_state(env: object) -> torch.Tensor:
    """Gencoord full state ``(num_envs, 13 + 2J)``."""
    terms = gencoord_state_terms(env)
    return torch.cat([terms[name] for name in _FULL_STATE_ORDER], dim=-1)


def action_scale_offset(env: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Action scale and default offset from the env's action manager.

    Returns tensors shaped ``(1, num_joints)`` when the manager stores a batch.
    ``env`` may be a vec wrapper or the unwrapped manager env.
    """
    unwrapped = getattr(env, "unwrapped", env)
    action_manager = unwrapped.action_manager
    action_term = action_manager.get_term(action_manager.active_terms[0])
    device = unwrapped.device
    scale = action_term.scale.to(device).float()
    if scale.dim() > 1:
        scale = scale[0:1]
    offset = action_term._offset.to(device).float()
    if offset.dim() > 1:
        offset = offset[0:1]
    return scale, offset


def foot_friction_column(env: object, geom_idx: int) -> torch.Tensor:
    """Tangential friction of one geom, ``(num_envs, 1)``."""
    return env.sim.model.geom_friction[:, geom_idx : geom_idx + 1, 0]


def base_com_column(env: object, body_id: int) -> torch.Tensor:
    """Body inertial position the center-of-mass event writes, ``(num_envs, 3)``."""
    return env.sim.model.body_ipos[:, body_id, :]


def encoder_bias_column(env: object, asset_name: str) -> torch.Tensor:
    """Per-joint encoder bias, ``(num_envs, num_joints)``."""
    return env.scene[asset_name].data.encoder_bias


class MjlabPhysics:
    """:class:`PhysicsEnv` view of an already-built ``ManagerBasedRlEnv``."""

    def __init__(self, env: ManagerBasedRlEnv):
        self.env = env
        self.num_envs = int(env.num_envs)
        self.step_dt = float(env.step_dt)
        self.decimation = int(env.cfg.decimation)
        self.num_joints = int(_robot(env).num_joints)
        events = env.cfg.events
        self._friction = FootFrictionSpec() if "foot_friction" in events else None
        self._com = CoMOffsetSpec() if "base_com" in events else None
        self._bias = EncoderBiasSpec() if "encoder_bias" in events else None
        for spec in (self._friction, self._com, self._bias):
            if spec is not None:
                spec.bind(env)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.env.reset()
            return
        self.env.reset(env_ids=env_ids)

    def step(self, raw_actions: torch.Tensor) -> None:
        self.env.step(raw_actions)

    def full_state(self) -> torch.Tensor:
        return read_full_state(self.env)

    def default_joint_pos(self) -> torch.Tensor:
        return _robot(self.env).data.default_joint_pos[0]

    def action_scale(self) -> torch.Tensor:
        return action_scale_offset(self.env)[0]

    def action_offset(self) -> torch.Tensor:
        return action_scale_offset(self.env)[1]

    def soft_joint_limits(self) -> torch.Tensor:
        return _robot(self.env).data.soft_joint_pos_limits[0]

    def foot_friction(self) -> torch.Tensor:
        if self._friction is None or self._friction._geom_idx is None:
            raise RuntimeError("foot friction was not bound")
        return foot_friction_column(self.env, self._friction._geom_idx)

    def base_com(self) -> torch.Tensor:
        if self._com is None or self._com._body_id is None:
            raise RuntimeError("base com was not bound")
        return base_com_column(self.env, self._com._body_id)

    def encoder_bias(self) -> torch.Tensor:
        if self._bias is None or self._bias._asset_name is None:
            raise RuntimeError("encoder bias was not bound")
        return encoder_bias_column(self.env, self._bias._asset_name)
