#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
# lerobot/teleoperators/so_leader/so_leader.py and config_so_leader.py, with what they use of
# lerobot/teleoperators/teleoperator.py (the calibration file) and config.py (id,
# calibration_dir), without draccus.

"""The SO-101 leader arm (the operator's, for leader_keyboard_client.py): six STS3215 servos on a
Feetech bus, ids 1-6, read for their positions and, with torque feedback, written a Torque_Limit.
LeRobot's SOLeader (the fork's, with send_feedback), behaving as it does, packet for packet
(test_parity_leader_with_lerobot.py at 5ba6e8b, deleted with LeRobot).

Differences from LeRobot's: a plain dataclass config, no draccus TeleoperatorConfig registry and no
Teleoperator base class (the calibration file is handled here, through
gemma_bot.feetech.calibration_store: same path, teleoperators/so_leader/<id>.json, and same bytes);
setup_motors is left out (nothing here calls it).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from gemma_bot.feetech import FeetechBus, Motor, MotorCalibration, MotorNormMode, OperatingMode
from gemma_bot.feetech.bus import check_if_already_connected, check_if_not_connected
from gemma_bot.feetech.calibration_store import (
    TELEOPERATORS,
    calibration_path,
    load_calibration,
    save_calibration,
)

logger = logging.getLogger(__name__)


@dataclass
class SOLeaderConfig:
    port: str  # port to connect to the arm
    id: str | None = None  # the calibration file's name
    # The calibration file's directory, if not LeRobot's (calibration_store.calibration_path).
    calibration_dir: Path | None = None
    # Whether to use degrees for angles (LeKiwi's units are not: leader_keyboard_client.py sets False)
    use_degrees: bool = True


class SOLeader:
    """Generic SO leader for SO-100/101 teleoperators."""

    config_class = SOLeaderConfig
    name = "so_leader"

    def __init__(self, config: SOLeaderConfig):
        # The calibration file (LeRobot's Teleoperator.__init__): its directory made, the file loaded if there.
        self.id = config.id
        self.calibration_fpath = calibration_path(
            self.name, str(self.id), kind=TELEOPERATORS, calibration_dir=config.calibration_dir
        )
        self.calibration_dir = self.calibration_fpath.parent
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        self.calibration: dict[str, MotorCalibration] = {}
        if self.calibration_fpath.is_file():
            self.load_calibration()

        self.config = config
        norm_mode_body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        self.bus = FeetechBus(
            port=self.config.port,
            motors={
                "shoulder_pan": Motor(1, "sts3215", norm_mode_body),
                "shoulder_lift": Motor(2, "sts3215", norm_mode_body),
                "elbow_flex": Motor(3, "sts3215", norm_mode_body),
                "wrist_flex": Motor(4, "sts3215", norm_mode_body),
                "wrist_roll": Motor(5, "sts3215", norm_mode_body),
                "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )

    def __str__(self) -> str:
        return f"{self.id} {self.__class__.__name__}"

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.disconnect()

    def __del__(self) -> None:
        """Destructor safety net: disconnects if garbage collected while connected."""
        try:
            if self.is_connected:
                self.disconnect()
        except Exception:  # nosec B110
            pass

    # --- the calibration file (LeRobot's Teleoperator._load_calibration, _save_calibration) ---

    def load_calibration(self, fpath: Path | None = None) -> None:
        self.calibration = load_calibration(self.calibration_fpath if fpath is None else fpath)

    def save_calibration(self, fpath: Path | None = None) -> None:
        save_calibration(self.calibration, self.calibration_fpath if fpath is None else fpath)

    _load_calibration = load_calibration
    _save_calibration = save_calibration

    # --- features ---

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {f"{motor}.torque": float for motor in self.bus.motors}

    # --- connecting, calibrating, configuring ---

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            logger.info(
                "Mismatch between calibration values in the motor and the calibration file or no calibration file found"
            )
            self.calibrate()

        self.configure()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return self.bus.is_calibrated

    def calibrate(self) -> None:
        """At the keyboard: connect() on a mismatch between the file and the motors."""
        if self.calibration:
            # Calibration file exists, ask user whether to use it or run new calibration
            user_input = input(
                f"Press ENTER to use provided calibration file associated with the id {self.id}, or type 'c' and press ENTER to run calibration: "
            )
            if user_input.strip().lower() != "c":
                logger.info(f"Writing calibration file associated with the id {self.id} to the motors")
                self.bus.write_calibration(self.calibration)
                return

        logger.info(f"\nRunning calibration of {self}")
        self.bus.disable_torque()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

        input(f"Move {self} to the middle of its range of motion and press ENTER....")
        homing_offsets = self.bus.set_half_turn_homings()

        print(
            "Move all joints sequentially through their entire ranges of motion."
            "\nRecording positions. Press ENTER to stop..."
        )
        range_mins, range_maxes = self.bus.record_ranges_of_motion(list(self.bus.motors))

        self.calibration = {}
        for motor, m in self.bus.motors.items():
            self.calibration[motor] = MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=homing_offsets[motor],
                range_min=range_mins[motor],
                range_max=range_maxes[motor],
            )

        self.bus.write_calibration(self.calibration)
        self.save_calibration()
        print(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        self.bus.disable_torque()
        self.bus.configure_motors()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

    # --- reading and feedback ---

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        start = time.perf_counter()
        action = self.bus.sync_read("Present_Position")
        action = {f"{motor}.pos": val for motor, val in action.items()}
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read action: {dt_ms:.1f}ms")
        return action

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, float]) -> None:
        """Torque/resistance feedback to the leader's motors: torque enabled, with Torque_Limit set,
        on motors with a non-zero value; torque disabled on the rest, so the arm stays passive while
        the follower has no load.

        Args:
            feedback: "<motor>.torque" -> torque limit (0-1000), as map_load_to_torque_limit() gives.
        """
        start = time.perf_counter()

        # Strip .torque suffix; build enable dict: 1 if feedback > 0, else 0
        feedback_clean = {key.removesuffix(".torque"): val for key, val in feedback.items()}
        torque_enable_dict = {
            motor: (1 if torque_value > 0 else 0) for motor, torque_value in feedback_clean.items()
        }
        self.bus.sync_write("Torque_Enable", torque_enable_dict)

        torque_limit_dict = {
            motor: int(torque_value) for motor, torque_value in feedback_clean.items() if torque_value > 0
        }
        if torque_limit_dict:
            self.bus.sync_write("Torque_Limit", torque_limit_dict)

        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} sent feedback: {dt_ms:.1f}ms")

    @check_if_not_connected
    def disconnect(self) -> None:
        self.bus.disconnect()
        logger.info(f"{self} disconnected.")


SO100Leader = SOLeader
SO101Leader = SOLeader
SO100LeaderConfig = SOLeaderConfig
SO101LeaderConfig = SOLeaderConfig
