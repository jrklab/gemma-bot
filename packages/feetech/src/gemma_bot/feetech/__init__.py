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
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec) lerobot/motors/__init__.py
# and lerobot/motors/feetech/__init__.py (the names they export).

"""The Feetech STS/SMS servo bus, ported from LeRobot's (lerobot.motors), without LeRobot:

    bus                FeetechBus (alias FeetechMotorsBus), Motor, MotorCalibration, MotorNormMode,
                       OperatingMode, DriveMode, TorqueMode
    tables             the control table, sign bits, model numbers and resolutions
    encoding           sign-magnitude
    calibration_store  the calibration files at LeRobot's path, in its format
"""

from .bus import (
    DeviceAlreadyConnectedError,
    DeviceNotConnectedError,
    DriveMode,
    FeetechBus,
    FeetechMotorsBus,
    Motor,
    MotorCalibration,
    MotorNormMode,
    OperatingMode,
    TorqueMode,
)

__all__ = [
    "DeviceAlreadyConnectedError",
    "DeviceNotConnectedError",
    "DriveMode",
    "FeetechBus",
    "FeetechMotorsBus",
    "Motor",
    "MotorCalibration",
    "MotorNormMode",
    "OperatingMode",
    "TorqueMode",
]
