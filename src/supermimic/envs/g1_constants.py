"""Unitree G1 numbers shared by the Genesis physics env.

Gains match ``mjlab.asset_zoo.robots.unitree_g1.g1_constants``: 10 Hz natural
frequency and damping ratio 2. The action scale is ``0.25 * effort / stiffness``.
The default pose is the checkpoint init state, not the knees-bent stand.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

SIM_DT = 0.005
DECIMATION = 4
STEP_DT = SIM_DT * DECIMATION

def _g1_xml() -> Path:
    """Capsule G1 model from the installed MuJoCo Menagerie package."""
    import mujoco_menagerie

    path = mujoco_menagerie.get("unitree_g1").xml("g1_mjlab")
    if not path.is_file():
        raise FileNotFoundError(f"G1 MJCF not found: {path}")
    return path


G1_XML = _g1_xml()

ROOT_POS = (0.0, 0.0, 0.76)
ROOT_QUAT = (1.0, 0.0, 0.0, 0.0)

# Order is the tracking-body order the reward indexes (torso is 7, pelvis is 0).
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# mjlab softens the hard stops by this factor around the range center.
SOFT_JOINT_FACTOR = 0.9

# Domain-randomization ranges the MuJoCo collector normalizes against.
# Genesis holds the model value, so the normalized context is a constant.
FRICTION_RANGE = (0.3, 1.6)
COM_RANGES = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))
ENCODER_BIAS_RANGE = (-0.01, 0.01)

# Anchor termination thresholds from the G1 tracking task.
ANCHOR_POS_THRESHOLD = 0.25
ANCHOR_ORI_THRESHOLD = 0.8

_NATURAL_FREQ = 10 * 2.0 * math.pi
_DAMPING_RATIO = 2.0


def _reflected_inertia(rotor_inertia: tuple[float, float, float], gear_ratio: tuple[float, float, float]) -> float:
    return (
        rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
        + rotor_inertia[1] * gear_ratio[2] ** 2
        + rotor_inertia[2]
    )


def _pd(armature: float) -> tuple[float, float]:
    stiffness = armature * _NATURAL_FREQ**2
    damping = 2.0 * _DAMPING_RATIO * armature * _NATURAL_FREQ
    return stiffness, damping


_ARMATURE_5020 = _reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16))
_ARMATURE_7520_14 = _reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22))
_ARMATURE_7520_22 = _reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
_ARMATURE_4010 = _reflected_inertia((0.068e-4, 0.0, 0.0), (1, 5, 5))
_STIFFNESS_5020, _DAMPING_5020 = _pd(_ARMATURE_5020)
_STIFFNESS_7520_14, _DAMPING_7520_14 = _pd(_ARMATURE_7520_14)
_STIFFNESS_7520_22, _DAMPING_7520_22 = _pd(_ARMATURE_7520_22)
_STIFFNESS_4010, _DAMPING_4010 = _pd(_ARMATURE_4010)


@dataclass(frozen=True)
class Actuator:
    pattern: re.Pattern[str]
    stiffness: float
    damping: float
    effort_limit: float
    armature: float
    velocity_limit: float

    @property
    def action_scale(self) -> float:
        return 0.25 * self.effort_limit / self.stiffness


ACTUATORS = (
    Actuator(
        re.compile(r".*(?:elbow|shoulder_pitch|shoulder_roll|shoulder_yaw|wrist_roll)_joint"),
        _STIFFNESS_5020,
        _DAMPING_5020,
        25.0,
        _ARMATURE_5020,
        37.0,
    ),
    Actuator(
        re.compile(r"(?:.*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint)"),
        _STIFFNESS_7520_14,
        _DAMPING_7520_14,
        88.0,
        _ARMATURE_7520_14,
        32.0,
    ),
    Actuator(
        re.compile(r"(?:.*_hip_roll_joint|.*_knee_joint)"),
        _STIFFNESS_7520_22,
        _DAMPING_7520_22,
        139.0,
        _ARMATURE_7520_22,
        20.0,
    ),
    Actuator(
        re.compile(r".*_wrist_(?:pitch|yaw)_joint"),
        _STIFFNESS_4010,
        _DAMPING_4010,
        5.0,
        _ARMATURE_4010,
        22.0,
    ),
    Actuator(
        re.compile(r"waist_(?:pitch|roll)_joint"),
        _STIFFNESS_5020 * 2,
        _DAMPING_5020 * 2,
        50.0,
        _ARMATURE_5020 * 2,
        37.0,
    ),
    Actuator(
        re.compile(r".*_ankle_(?:pitch|roll)_joint"),
        _STIFFNESS_5020 * 2,
        _DAMPING_5020 * 2,
        50.0,
        _ARMATURE_5020 * 2,
        37.0,
    ),
)


def actuator_for(joint_name: str) -> Actuator:
    matches = [actuator for actuator in ACTUATORS if actuator.pattern.fullmatch(joint_name)]
    if len(matches) != 1:
        raise KeyError(f"{joint_name} matched {len(matches)} actuators")
    return matches[0]


def default_joint_position(joint_name: str) -> float:
    """Checkpoint default pose. The stand demo's knees-bent pose is a different controller."""
    if joint_name.endswith("_hip_pitch_joint"):
        return -0.312
    if joint_name.endswith("_knee_joint"):
        return 0.669
    if joint_name.endswith("_ankle_pitch_joint"):
        return -0.363
    if joint_name.endswith("_elbow_joint"):
        return 0.6
    if joint_name == "left_shoulder_roll_joint":
        return 0.2
    if joint_name == "right_shoulder_roll_joint":
        return -0.2
    if joint_name.endswith("_shoulder_pitch_joint"):
        return 0.2
    return 0.0
