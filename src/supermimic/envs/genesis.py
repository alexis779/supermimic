"""Genesis implementation of :class:`PhysicsEnv` for the Unitree G1.

``genesis`` is imported inside the constructor so this module can be imported
on a machine that does not have the simulator, and so the MuJoCo training
path never initializes a Genesis scene.
"""

from __future__ import annotations

import torch

from supermimic.utils.lab_math import quat_apply_inverse

from supermimic.envs.g1_constants import (
    DECIMATION,
    G1_XML,
    ROOT_POS,
    ROOT_QUAT,
    SIM_DT,
    SOFT_JOINT_FACTOR,
    STEP_DT,
    actuator_for,
    default_joint_position,
)


class GenesisPhysics:
    """Batched G1, position-servoed with the mjlab gains, at the checkpoint pose."""

    def __init__(self, num_envs: int = 1, *, backend: str = "gpu", show_viewer: bool = False):
        import genesis as gs

        if not G1_XML.is_file():
            raise FileNotFoundError(f"G1 MJCF not found: {G1_XML}")
        if not getattr(gs, "_initialized", False):
            gs.init(
                backend=gs.gpu if backend == "gpu" else gs.cpu,
                precision="32",
                logging_level="warning",
            )

        self.num_envs = num_envs
        self.step_dt = STEP_DT
        self.decimation = DECIMATION
        self.num_joints = 29
        self.device = gs.device

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=SIM_DT, substeps=1),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=True,
                # Each env carries its own contact set. 1024 is the single-robot budget.
                max_collision_pairs=max(1024, 1024 * num_envs),
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.8, -1.6, 1.4),
                camera_lookat=(0.0, 0.0, 0.8),
                camera_fov=55,
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(gs.morphs.MJCF(file=str(G1_XML)))
        # Spread the envs so their capsules do not start inside each other.
        self.scene.build(n_envs=num_envs, env_spacing=(3.0, 3.0))

        self._motor_dof_idx: list[int] = []
        self._motor_q_idx: list[int] = []
        names: list[str] = []
        kp, kv, armature, effort, vel_limit = [], [], [], [], []
        root = None
        for joint in self.robot.joints:
            if joint.name == "floating_base_joint":
                root = joint
            if joint.n_dofs != 1:
                continue
            actuator = actuator_for(joint.name)
            self._motor_dof_idx.append(joint.dofs_idx_local[0])
            self._motor_q_idx.append(joint.qs_idx_local[0])
            names.append(joint.name)
            kp.append(actuator.stiffness)
            kv.append(actuator.damping)
            armature.append(actuator.armature)
            effort.append(actuator.effort_limit)
            vel_limit.append(actuator.velocity_limit)
        if root is None or len(self._motor_dof_idx) != self.num_joints:
            raise RuntimeError(f"expected a floating base and 29 hinges, found {len(self._motor_dof_idx)}")
        self._root_q = list(root.qs_idx_local)
        self._root_dof = list(root.dofs_idx_local)
        self.joint_names = names

        dofs = self._motor_dof_idx
        self.robot.set_dofs_kp(kp, dofs)
        self.robot.set_dofs_kv(kv, dofs)
        self.robot.set_dofs_armature(armature, dofs)
        self.robot.set_dofs_force_range([-e for e in effort], effort, dofs)
        self.robot.set_dofs_vel_limit(vel_limit, dofs)

        scale = [actuator_for(name).action_scale for name in names]
        offset = [default_joint_position(name) for name in names]
        self._scale = torch.tensor(scale, dtype=torch.float32, device=self.device).view(1, -1)
        self._offset = torch.tensor(offset, dtype=torch.float32, device=self.device).view(1, -1)
        self._default_root_pos = torch.tensor(ROOT_POS, dtype=torch.float32, device=self.device)
        self._default_root_quat = torch.tensor(ROOT_QUAT, dtype=torch.float32, device=self.device)
        self._env_offset = torch.tensor(self.scene.envs_offset, dtype=torch.float32, device=self.device)
        if self._env_offset.ndim == 1:
            self._env_offset = self._env_offset.view(1, 3)

        limits, friction, com = _model_columns(names)
        self._soft_limits = limits.to(self.device)
        self._friction = friction.to(self.device).view(1, 1)
        self._com = com.to(self.device).view(1, 3)

        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        count = self.num_envs if env_ids is None else int(env_ids.shape[0])
        self.write_state(
            env_ids,
            self._default_root_pos.expand(count, 3),
            self._default_root_quat.expand(count, 4),
            self._offset.expand(count, -1),
        )

    def write_state(
        self,
        env_ids: torch.Tensor | None,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel: torch.Tensor | None = None,
        root_ang_vel: torch.Tensor | None = None,
        joint_vel: torch.Tensor | None = None,
    ) -> None:
        """Place envs at a root pose and joint position. ``root_pos`` is local to the env."""
        count = self.num_envs if env_ids is None else int(env_ids.shape[0])
        offset = self._env_offset if env_ids is None else self._env_offset[env_ids]
        qpos = torch.zeros((count, self.robot.n_qs), dtype=torch.float32, device=self.device)
        qpos[:, self._root_q[0:3]] = root_pos + offset
        qpos[:, self._root_q[3:7]] = root_quat
        qpos[:, self._motor_q_idx] = joint_pos
        self.robot.set_qpos(qpos, envs_idx=env_ids, zero_velocity=True)
        self.robot.control_dofs_position(joint_pos, self._motor_dof_idx, envs_idx=env_ids)
        if root_lin_vel is not None and root_ang_vel is not None:
            # Free-joint linear dofs are world-frame. Angular dofs are link-frame.
            # The clip stores both in the world frame, so the spin has to be rotated.
            ang_link = quat_apply_inverse(root_quat, root_ang_vel)
            twist = torch.cat((root_lin_vel, ang_link), dim=-1)
            self.robot.set_dofs_velocity(twist, self._root_dof, envs_idx=env_ids)
        if joint_vel is not None:
            self.robot.set_dofs_velocity(joint_vel, self._motor_dof_idx, envs_idx=env_ids)

    def step(self, raw_actions: torch.Tensor) -> None:
        target = raw_actions * self._scale + self._offset
        self.robot.control_dofs_position(target, self._motor_dof_idx)
        for _ in range(self.decimation):
            self.scene.step()

    def full_state(self) -> torch.Tensor:
        pos = self._batch(self.robot.get_pos()) - self._env_offset
        quat = self._batch(self.robot.get_quat())
        lin = self._batch(self.robot.get_vel())
        ang = self._batch(self.robot.get_ang())
        joint_pos = self._batch(self.robot.get_dofs_position(self._motor_dof_idx))
        joint_vel = self._batch(self.robot.get_dofs_velocity(self._motor_dof_idx))
        return torch.cat((pos, quat, joint_pos, lin, ang, joint_vel), dim=-1)

    def default_joint_pos(self) -> torch.Tensor:
        return self._offset.view(-1)

    def action_scale(self) -> torch.Tensor:
        return self._scale

    def action_offset(self) -> torch.Tensor:
        return self._offset

    def soft_joint_limits(self) -> torch.Tensor:
        return self._soft_limits

    def foot_friction(self) -> torch.Tensor:
        return self._friction.expand(self.num_envs, 1)

    def base_com(self) -> torch.Tensor:
        return self._com.expand(self.num_envs, 3)

    def encoder_bias(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, self.num_joints, dtype=torch.float32, device=self.device)

    def _batch(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 1:
            return value.unsqueeze(0)
        return value


def _model_columns(joint_names: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft joint limits, foot friction, and torso inertial offset from the MJCF."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    limits = []
    hinge = 0
    for jnt in range(model.njnt):
        if int(model.jnt_type[jnt]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            continue
        lo, hi = (float(model.jnt_range[jnt, 0]), float(model.jnt_range[jnt, 1]))
        if hi <= lo:
            lo, hi = -3.14, 3.14
        mid = 0.5 * (lo + hi)
        limits.append(
            (
                mid + SOFT_JOINT_FACTOR * (lo - mid),
                mid + SOFT_JOINT_FACTOR * (hi - mid),
            )
        )
        hinge += 1
    if hinge != len(joint_names):
        raise RuntimeError(f"MJCF has {hinge} hinges, the robot has {len(joint_names)}")
    foot = None
    for geom in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if "foot" in name:
            foot = float(model.geom_friction[geom, 0])
            break
    if foot is None:
        raise RuntimeError("G1 MJCF has no foot geom")
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    com = torch.tensor(model.body_ipos[torso], dtype=torch.float32)
    return torch.tensor(limits, dtype=torch.float32), torch.tensor([foot], dtype=torch.float32), com


def verify_rollout(num_envs: int = 2, steps: int = 8, *, backend: str = "gpu") -> None:
    """Hold the checkpoint pose for a few control steps and check ``full_state``."""
    physics = GenesisPhysics(num_envs=num_envs, backend=backend)
    actions = torch.zeros(num_envs, physics.num_joints, device=physics.device)
    for _ in range(steps):
        physics.step(actions)
    state = physics.full_state()
    if state.shape != (num_envs, 13 + 2 * physics.num_joints):
        raise SystemExit(f"full_state shape {tuple(state.shape)}")
    height = state[:, 2]
    if not torch.isfinite(height).all():
        raise SystemExit(f"pelvis height is not finite: {height.tolist()}")
    print(
        f"genesis rollout ok: full_state {tuple(state.shape)}, "
        f"pelvis z {float(height.mean()):.3f} m"
    )
