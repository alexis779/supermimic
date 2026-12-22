"""Differentiable Unitree G1 forward kinematics from the MJCF.

The world-model reward needs body poses of predicted states. MuJoCo's
``mj_kinematics`` is not differentiable, so the tree is evaluated in torch.
Constants (parent offsets, joint axes) come from the same ``g1_mjlab.xml``
the simulator loads. A one-pose check against ``mj_kinematics`` lives in
``__main__``.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

from supermimic.utils.lab_math import quat_apply, quat_mul


def _axis_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """wxyz quaternion for a rotation of ``angle`` about a unit ``axis``."""
    half = angle.unsqueeze(-1) * 0.5
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)


class G1Kinematics(nn.Module):
    """Batched FK for a fixed list of bodies, pelvis first in ``body_names``."""

    def __init__(self, xml_path: Path, body_names: tuple[str, ...], device: str | torch.device = "cpu"):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        name_to_id = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)
        }
        missing = [name for name in body_names if name not in name_to_id]
        if missing:
            raise KeyError(f"G1 MJCF has no bodies {missing}")
        self.body_names = tuple(body_names)
        self._body_ids = [name_to_id[name] for name in body_names]

        parents: list[int] = []
        is_free: list[bool] = []
        q_index: list[int] = []
        body_pos = []
        body_quat = []
        axis = []
        for i in range(1, model.nbody):
            parent = int(model.body_parentid[i])
            if parent >= i:
                raise RuntimeError(f"body {i} is not after its parent {parent}")
            parents.append(parent)
            jnt = int(model.body_jntadr[i])
            if int(model.body_jntnum[i]) != 1 or jnt < 0:
                raise RuntimeError(f"body {i} is expected to carry one joint")
            jnt_type = int(model.jnt_type[jnt])
            is_free.append(jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
            # Free joint occupies qpos 0:7. Hinge qpos follows, so the policy
            # joint vector is qpos[7:].
            q_index.append(-1 if is_free[-1] else int(model.jnt_qposadr[jnt]) - 7)
            body_pos.append(model.body_pos[i].copy())
            body_quat.append(model.body_quat[i].copy())
            axis.append(model.jnt_axis[jnt].copy())

        self._parents = parents
        self._is_free = is_free
        self._q_index = q_index
        dev = torch.device(device)
        self.register_buffer(
            "_body_pos", torch.tensor(np.asarray(body_pos), dtype=torch.float32, device=dev), persistent=False
        )
        self.register_buffer(
            "_body_quat", torch.tensor(np.asarray(body_quat), dtype=torch.float32, device=dev), persistent=False
        )
        self.register_buffer("_axis", torch.tensor(np.asarray(axis), dtype=torch.float32, device=dev), persistent=False)
        # pos[:, body_id] is that body; index 0 is the world. A device index,
        # because a Python list becomes a CPU tensor and CUDA-graph capture
        # refuses that copy.
        self.register_buffer(
            "_tracked",
            torch.tensor(self._body_ids, dtype=torch.long, device=dev),
            persistent=False,
        )

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        joint_pos: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """World pose and spatial velocity of ``body_names``.

        Returns ``(pos, quat, lin_vel, ang_vel)`` with shapes
        ``(B, n_bodies, 3)``, ``(B, n_bodies, 4)``, and the same for velocities.
        """
        batch = root_pos.shape[0]
        device = root_pos.device
        dtype = root_pos.dtype
        body_pos = self._body_pos.to(device=device, dtype=dtype)
        body_quat = self._body_quat.to(device=device, dtype=dtype)
        axis = self._axis.to(device=device, dtype=dtype)
        # Lists, not sliced writes. An in-place ``quat[:, i] =`` bumps the
        # version of a tensor the reward still needs for backward.
        ident = root_quat.new_zeros(batch, 4)
        ident = ident.clone()
        ident[:, 0] = 1.0
        pos_l = [root_pos.new_zeros(batch, 3)]
        quat_l = [ident]
        lin_l = [root_pos.new_zeros(batch, 3)]
        ang_l = [root_pos.new_zeros(batch, 3)]

        for i, parent in enumerate(self._parents):
            if self._is_free[i]:
                pos_l.append(root_pos)
                quat_l.append(root_quat)
                lin_l.append(root_lin_vel)
                ang_l.append(root_ang_vel)
                continue
            parent_quat = quat_l[parent]
            offset = quat_apply(parent_quat, body_pos[i].expand(batch, 3))
            pos_i = pos_l[parent] + offset
            joint_q = _axis_quat(axis[i].expand(batch, 3), joint_pos[:, self._q_index[i]])
            quat_i = quat_mul(quat_mul(parent_quat, body_quat[i].expand(batch, 4)), joint_q)
            ang_i = ang_l[parent] + quat_apply(
                quat_i, axis[i] * joint_vel[:, self._q_index[i]].unsqueeze(-1)
            )
            lin_i = lin_l[parent] + torch.cross(ang_l[parent], offset, dim=-1)
            pos_l.append(pos_i)
            quat_l.append(quat_i)
            lin_l.append(lin_i)
            ang_l.append(ang_i)

        index = self._tracked
        pos = torch.stack(pos_l, dim=1)
        quat = torch.stack(quat_l, dim=1)
        lin = torch.stack(lin_l, dim=1)
        ang = torch.stack(ang_l, dim=1)
        return pos[:, index], quat[:, index], lin[:, index], ang[:, index]


def _check(xml_path: Path) -> None:
    """Compare one random pose with MuJoCo. Raises if the tree drifted."""
    from supermimic.envs.g1_constants import TRACKED_BODIES

    kin = G1Kinematics(xml_path, TRACKED_BODIES)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    rng = torch.Generator().manual_seed(0)
    q = torch.randn(29, generator=rng) * 0.4
    qd = torch.randn(29, generator=rng)
    root_pos = torch.tensor([0.2, -0.1, 0.8])
    # A non-identity yaw so the free joint is exercised.
    yaw = 0.4
    root_quat = torch.tensor([torch.cos(torch.tensor(yaw / 2)), 0.0, 0.0, torch.sin(torch.tensor(yaw / 2))])
    root_lin = torch.tensor([0.5, -0.2, 0.1])
    root_ang = torch.tensor([0.05, -0.1, 0.3])
    from supermimic.utils.lab_math import matrix_from_quat

    data.qpos[:3] = root_pos.numpy()
    data.qpos[3:7] = root_quat.numpy()
    data.qpos[7:] = q.numpy()
    # Free-joint qvel is world linear velocity and body-frame angular velocity.
    data.qvel[:3] = root_lin.numpy()
    local_ang = matrix_from_quat(root_quat).transpose(-1, -2) @ root_ang
    data.qvel[3:6] = local_ang.numpy()
    data.qvel[6:] = qd.numpy()
    mujoco.mj_forward(model, data)

    pos, quat, lin, ang = kin(
        root_pos[None],
        root_quat[None],
        q[None],
        root_lin[None],
        root_ang[None],
        qd[None],
    )
    for local, name in enumerate(TRACKED_BODIES):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if not torch.allclose(pos[0, local], torch.tensor(data.xpos[bid], dtype=torch.float32), atol=1e-4):
            raise SystemExit(f"{name} pos {pos[0, local].tolist()} vs {data.xpos[bid].tolist()}")
        mj_quat = torch.tensor(data.xquat[bid], dtype=torch.float32)
        got = quat[0, local]
        if torch.dot(got, mj_quat) < 0:
            got = -got
        if not torch.allclose(got, mj_quat, atol=1e-4):
            raise SystemExit(f"{name} quat {got.tolist()} vs {mj_quat.tolist()}")
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
        vel = torch.tensor(vel, dtype=torch.float32)
        # mj_objectVelocity writes (angular, linear) in the world frame.
        if not torch.allclose(ang[0, local], vel[:3], atol=1e-3):
            raise SystemExit(f"{name} ang {ang[0, local].tolist()} vs {vel[:3].tolist()}")
        # mj_objectVelocity is the body COM. Origin velocity undoes w × (com - origin).
        com = torch.tensor(data.xipos[bid] - data.xpos[bid], dtype=torch.float32)
        origin_lin = vel[3:] - torch.cross(vel[:3], com, dim=0)
        if not torch.allclose(lin[0, local], origin_lin, atol=1e-3):
            raise SystemExit(f"{name} lin {lin[0, local].tolist()} vs {origin_lin.tolist()}")
    print("fk matches mujoco")


if __name__ == "__main__":
    from supermimic.envs.g1_constants import G1_XML

    _check(G1_XML)
