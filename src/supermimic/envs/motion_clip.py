"""Motion pack reader that does not build a MuJoCo simulation.

The packed directory is the one ``bootstrap_bones_walk_motions.pack_npz_dir``
writes: per-field ``.npy`` files plus ``motion_ends.npy``. Body poses are the
forward kinematics of those root and joint trajectories, in the tracking-body
order the reward expects.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from supermimic.envs.g1_constants import TRACKED_BODIES
from supermimic.envs.g1_fk import G1Kinematics

_FIELDS = (
    "joint_pos",
    "joint_vel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
)


class MotionClip:
    """Concatenated clips. ``body_state`` matches the mjlab motion loader."""

    def __init__(self, path: Path, xml_path: Path, device: str | torch.device = "cpu"):
        path = Path(path)
        if path.is_dir():
            arrays = {name: np.load(path / f"{name}.npy") for name in _FIELDS}
            ends = np.load(path / "motion_ends.npy")
            self.joint_names = json.loads((path / "joint_names.json").read_text())
            fps = float(np.asarray(np.load(path / "fps.npy")).reshape(-1)[0])
        else:
            with np.load(path) as data:
                arrays = {name: data[name] for name in _FIELDS}
                ends = np.array([arrays["joint_pos"].shape[0]])
                self.joint_names = data["joint_names"].tolist()
                fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        self.fps = fps
        dev = torch.device(device)
        self.joint_pos = torch.tensor(arrays["joint_pos"], dtype=torch.float32, device=dev)
        self.joint_vel = torch.tensor(arrays["joint_vel"], dtype=torch.float32, device=dev)
        self.root_pos_w = torch.tensor(arrays["root_pos_w"], dtype=torch.float32, device=dev)
        self.root_quat_w = torch.tensor(arrays["root_quat_w"], dtype=torch.float32, device=dev)
        self.root_lin_vel_w = torch.tensor(arrays["root_lin_vel_w"], dtype=torch.float32, device=dev)
        self.root_ang_vel_w = torch.tensor(arrays["root_ang_vel_w"], dtype=torch.float32, device=dev)
        self.motion_ends = torch.tensor(ends, dtype=torch.long, device=dev)
        self.time_step_total = int(self.joint_pos.shape[0])
        self.fk = G1Kinematics(xml_path, TRACKED_BODIES, device=dev)
        self._body_pos, self._body_quat, self._body_lin, self._body_ang = self._precompute()

    def _precompute(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chunks = []
        step = 4096
        with torch.no_grad():
            for start in range(0, self.time_step_total, step):
                end = min(start + step, self.time_step_total)
                chunks.append(
                    self.fk(
                        self.root_pos_w[start:end],
                        self.root_quat_w[start:end],
                        self.joint_pos[start:end],
                        self.root_lin_vel_w[start:end],
                        self.root_ang_vel_w[start:end],
                        self.joint_vel[start:end],
                    )
                )
        return tuple(torch.cat(part, dim=0) for part in zip(*chunks, strict=True))

    def body_state(
        self, times: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tracked-body pose and velocity at ``times``. Shapes ``(B, n_bodies, *)``."""
        return (
            self._body_pos[times],
            self._body_quat[times],
            self._body_lin[times],
            self._body_ang[times],
        )
