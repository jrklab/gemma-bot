#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Standalone forward/inverse kinematics for the SO101 arm's 5-joint chain
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll -> gripper_frame_link).

lerobot.model.kinematics.RobotKinematics already does this via the `placo` library, but
placo has no aarch64 wheels on PyPI (verified: `pip download --platform
manylinux2014_aarch64 placo` only resolves ancient 0.1.x versions, nothing installable) --
building it from source on a Raspberry Pi 4 is the same category of risk that caused the
torch SIGILL crash this web app's episode_recorder.py was rewritten to avoid. So this
reimplements plain closed-form FK + numeric damped-least-squares IK with zero dependencies
beyond numpy, which is already proven safe on this hardware.

The joint-chain constants below (origin xyz/rpy, in meters/radians, and joint limits) are
extracted from urdf/so101_new_calib.urdf's <joint> parent/child/origin/limit tags, in
kinematic order base -> tip. That URDF is gitignored (`*.urdf`) and not guaranteed to be
present wherever this module runs, so the numbers are hardcoded here rather than parsed
from it at import time.
"""

from __future__ import annotations

from gemma_bot.models.chain import (
    Chain,
    matrix_to_rotvec as matrix_to_rotvec,
    quat_to_matrix,
    rotvec_to_matrix,
    rotz as _rotz,  # noqa: F401 (the module's old name)
    urdf_transform,
)

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# (xyz, rpy) fixed transform from the previous frame to this joint's own frame; the joint
# then rotates about its local +Z axis (true for every revolute joint in this chain).
_JOINT_ORIGINS: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
    ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),  # shoulder_pan
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),  # shoulder_lift
    ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),  # elbow_flex
    ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),  # wrist_flex
    ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),  # wrist_roll
]
# Fixed (non-actuated) transform from wrist_roll's child frame (gripper_link) to the TCP
# frame (gripper_frame_link -- the frame lerobot.model.kinematics targets by default too).
_TCP_ORIGIN: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.0079, -0.000218121, -0.0981274),
    (0.0, 3.14159, 0.0),
)

# (lower, upper) in radians, from the URDF's <limit> tags -- IK output is clamped to these.
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
}


_ORIGIN_TRANSFORMS = [urdf_transform(xyz, rpy) for xyz, rpy in _JOINT_ORIGINS]
_TCP_TRANSFORM = urdf_transform(*_TCP_ORIGIN)

# The chain; the module's functions are its methods (chain.py), the names they always had.
CHAIN = Chain(JOINT_NAMES, _ORIGIN_TRANSFORMS, _TCP_TRANSFORM, JOINT_LIMITS)
tool_orientation = CHAIN.tool_orientation
tool_pitch_roll = CHAIN.tool_pitch_roll
forward_kinematics = CHAIN.forward_kinematics
inverse_kinematics = CHAIN.inverse_kinematics
__all__ = ["CHAIN", "JOINT_LIMITS", "JOINT_NAMES", "forward_kinematics", "inverse_kinematics", "matrix_to_rotvec",
           "quat_to_matrix", "rotvec_to_matrix", "tool_orientation", "tool_pitch_roll"]
