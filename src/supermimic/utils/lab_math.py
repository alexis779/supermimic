"""Quaternion helpers, and a stand-in for ``mjlab.utils.lab_api.math``.

The Genesis interpreter does not have mjlab installed. Training imports the
same learner modules, which expect those names. When mjlab is present the
real module is used.
"""

from __future__ import annotations

import torch


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions. Applies ``q2`` then ``q1``."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    return quat_conjugate(q)


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by a wxyz quaternion."""
    xyz = quat[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + quat[..., :1] * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by the inverse of a wxyz quaternion."""
    return quat_apply(quat_conjugate(quat), vec)


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def matrix_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrix from a wxyz quaternion. Shape ``(..., 3, 3)``."""
    w, x, y, z = quat.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    row0 = torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1)
    row1 = torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def yaw_quat(quat: torch.Tensor) -> torch.Tensor:
    """wxyz quaternion keeping only the yaw of ``quat``."""
    w, x, y, z = quat.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    half = 0.5 * yaw
    out = torch.zeros_like(quat)
    out[..., 0] = torch.cos(half)
    out[..., 3] = torch.sin(half)
    return out


def axis_angle_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Axis-angle (axis times angle, radians) of a wxyz quaternion."""
    w = quat[..., 0].clamp(-1.0, 1.0)
    xyz = quat[..., 1:]
    sin_half = torch.linalg.norm(xyz, dim=-1)
    angle = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half > 1e-8, angle / sin_half.clamp(min=1e-8), torch.ones_like(sin_half))
    return xyz * scale.unsqueeze(-1)


def subtract_frame_transforms(
    t01: torch.Tensor,
    q01: torch.Tensor,
    t02: torch.Tensor,
    q02: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose of frame 2 relative to frame 1. Both poses are in the same parent."""
    q10 = quat_inv(q01)
    return quat_apply(q10, t02 - t01), quat_mul(q10, q02)


_EXPORTS = {
    "quat_mul": quat_mul,
    "quat_conjugate": quat_conjugate,
    "quat_inv": quat_inv,
    "quat_apply": quat_apply,
    "quat_apply_inverse": quat_apply_inverse,
    "wrap_to_pi": wrap_to_pi,
    "matrix_from_quat": matrix_from_quat,
    "yaw_quat": yaw_quat,
    "axis_angle_from_quat": axis_angle_from_quat,
    "subtract_frame_transforms": subtract_frame_transforms,
}


def install_mjlab_math_shim() -> None:
    """Register ``mjlab.utils.lab_api.math`` when the real package is absent."""
    import importlib
    import sys
    import types

    try:
        importlib.import_module("mjlab.utils.lab_api.math")
        return
    except ModuleNotFoundError:
        pass

    def ensure(name: str) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        return mod

    ensure("mjlab")
    ensure("mjlab.utils")
    ensure("mjlab.utils.lab_api")
    math = types.ModuleType("mjlab.utils.lab_api.math")
    for name, fn in _EXPORTS.items():
        setattr(math, name, fn)
    sys.modules["mjlab.utils.lab_api.math"] = math
