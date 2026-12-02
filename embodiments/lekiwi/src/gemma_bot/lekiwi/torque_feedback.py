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
#
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec)
# lerobot/teleoperators/torque_feedback.py (a fork-only file), unchanged in behaviour
# (test_parity_leader_with_lerobot.py at fbb75e2, deleted with LeRobot).

"""Torque feedback for the leader arm: the follower's motor loads mapped to the leader's
Torque_Limit, so the operator feels the follower stall (leader_keyboard_client.py; the design is in
embodiments/lekiwi/torque_feedback.md).

The map, per motor:
0. Speed gate: a motor moving faster than speed_threshold is not stalled, so no feedback.
1. Threshold: load at or below the motor's threshold (a ratio of 1000) gives no feedback.
2. Scale: load from [threshold, 1000] to [0, 1], times global_scale_factor.
3. Per motor: times the motor's scale (default 0: no feedback unless set), to [0, 1000].
"""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TorqueFeedbackConfig:
    """Attributes:
    enabled: whether torque feedback is on.
    global_scale_factor: 0-1, the feedback's size relative to the follower's load.
    per_motor_scales: motor -> 0-1 scale; a motor not listed gets 0 (no feedback).
    per_motor_thresholds: motor -> 0-1 load ratio below which there's no feedback; a motor not
        listed gets 1 (feedback off).
    speed_threshold: speed in raw steps/s (Present_Velocity's unit) above which a motor counts as
        moving (not stalled) and gets no feedback, however high its load; 0 turns the speed gate off.
    """

    enabled: bool = True
    global_scale_factor: float = 1.0
    per_motor_scales: dict[str, float] = field(default_factory=dict)
    per_motor_thresholds: dict[str, float] = field(default_factory=dict)
    speed_threshold: float = 0.0

    def __post_init__(self):
        if not 0.0 <= self.global_scale_factor <= 1.0:
            raise ValueError(f"global_scale_factor must be in [0, 1], got {self.global_scale_factor}")
        for motor, scale in self.per_motor_scales.items():
            if not 0.0 <= scale <= 1.0:
                raise ValueError(f"per_motor_scales[{motor}] must be in [0, 1], got {scale}")
        for motor, threshold in self.per_motor_thresholds.items():
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"per_motor_thresholds[{motor}] must be in [0, 1], got {threshold}")
        if self.speed_threshold < 0.0:
            raise ValueError(f"speed_threshold must be >= 0, got {self.speed_threshold}")


def map_load_to_torque_limit(
    load_dict: dict[str, float],
    config: TorqueFeedbackConfig,
    motor_names: list[str] | None = None,
    speed_dict: dict[str, float] | None = None,
) -> dict[str, float]:
    """The follower's loads (motor -> Present_Load, 0-1000) as the leader's torque limits (motor ->
    0-1000, for its Torque_Limit registers). `motor_names`, if given, are the motors expected: a
    missing one is logged. `speed_dict` (motor -> |speed|, raw steps/s) feeds the speed gate."""
    if not config.enabled:
        return dict.fromkeys(load_dict, 0)

    torque_limits = {}

    for motor, load in load_dict.items():
        # Layer 0: Speed gate – if motor is moving fast enough, it is not stalled
        if speed_dict is not None and config.speed_threshold > 0:
            motor_speed = abs(speed_dict.get(motor, 0.0))
            if motor_speed > config.speed_threshold:
                torque_limits[motor] = 0.0
                continue

        # Get motor-specific threshold, default to 1.0 (100%, effectively disabled)
        threshold_ratio = config.per_motor_thresholds.get(motor, 1.0)
        threshold = threshold_ratio * 1000.0

        # Layer 1: Threshold
        if load <= threshold:
            torque_limits[motor] = 0.0
            continue

        # Layer 2: Scale from [threshold, 1000] to [0, 1000]
        # Normalize to [0, 1] range, scale, then map to [0, 1000]
        normalized_load = (load - threshold) / (1000.0 - threshold)
        scaled = normalized_load * config.global_scale_factor

        # Layer 3: Per-motor adjustment (default 0.0 = no feedback if not specified)
        motor_scale = config.per_motor_scales.get(motor, 0.0)
        torque_limit = scaled * motor_scale * 1000.0

        # Clamp to valid range [0, 1000]
        torque_limits[motor] = min(1000.0, max(0.0, torque_limit))

    # Log warnings for missing motors
    if motor_names:
        missing = set(motor_names) - set(load_dict.keys())
        if missing:
            logger.warning(f"Missing load values for motors: {missing}")

    return torque_limits
