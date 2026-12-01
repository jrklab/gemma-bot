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

"""The SO-101 desk arm's robot class: LeKiwi's arm without the base (gemma_bot.lekiwi.robot). The same six STS3215
motors, ids 1-6, named as on LeKiwi (arm_shoulder_pan ... arm_gripper), so LeKiwi's executor
(gemma_bot.executor.robot_bridge, auto_control) runs on it unchanged; no wheels: the base reads
still and every base action is dropped. Its calibration is its own file (robots/so101_desk/<id>.json
under LeRobot's calibration folder, gemma_bot.feetech.calibration_store). It behaves as it did on
LeRobot's LeKiwi, packet for packet (test_parity_so101_desk_with_lerobot.py at fbb75e2, deleted with LeRobot)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from gemma_bot.executor.camera import CameraConfig
from gemma_bot.feetech import FeetechBus, Motor, MotorNormMode
from gemma_bot.feetech.bus import check_if_not_connected
from gemma_bot.lekiwi.robot import (
    READ_STATS_EVERY,
    TEMP_READ_EVERY,
    LeKiwi,
    LeKiwiConfig,
    RobotAction,
    RobotObservation,
    logger,
)

STILL = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


@dataclass
class SO101DeskConfig(LeKiwiConfig):
    # The arm's servo bus on this Mac: a Cereb node in wired mode (an ESP32-C3's native USB, the
    # bytes passed through to the bus at 1 Mbit/s; ~/Work/Cereb docs/guides/wired.md), Nov 21. The
    # name follows the USB socket it's plugged into, not the board. The board before it, a Feetech
    # adapter: /dev/cu.usbmodem5B8F0877801 (--port-name).
    port: str = "/dev/cu.usbmodem1101"
    id: str = "so101_desk"
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # the wrist camera, set by the server
    # The servos' position gain (P_Coefficient) where it differs from LeRobot's 16 for the SO-101:
    # the joints carrying the arm's weight. The owner's 7.4 V servos (on 7.4 V since Nov 16) held
    # 8-11 mm short of their commands after moves against gravity (the descent probe).
    p_coefficient: dict[str, int] = field(default_factory=lambda: {"arm_shoulder_lift": 24, "arm_elbow_flex": 24})
    # The integral gain (I_Coefficient) where it differs from LeRobot's 0: an experiment (branch
    # desk-i-gain, Nov 17) on whether it removes the steady shortfall the P term leaves under load.
    i_coefficient: dict[str, int] = field(default_factory=dict)


class SO101Desk(LeKiwi):
    config_class = SO101DeskConfig
    name = "so101_desk"

    def __init__(self, config: SO101DeskConfig):
        super().__init__(config)  # LeKiwi's bus, with wheels: replaced before anything connects
        body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        self.bus = FeetechBus(
            port=config.port,
            motors={
                "arm_shoulder_pan": Motor(1, "sts3215", body),
                "arm_shoulder_lift": Motor(2, "sts3215", body),
                "arm_elbow_flex": Motor(3, "sts3215", body),
                "arm_wrist_flex": Motor(4, "sts3215", body),
                "arm_wrist_roll": Motor(5, "sts3215", body),
                "arm_gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )
        self.arm_motors = list(self.bus.motors)
        self.base_motors = []
        self._temps: dict[str, float] = {}

    def configure(self) -> None:
        """LeRobot's set-up (position mode; P 16, I 0, D 32 on every arm motor), then this arm's
        own gains (SO101DeskConfig.p_coefficient, i_coefficient). Torque is off for a moment: the
        arm should lie at rest."""
        super().configure()
        self.bus.disable_torque()
        for name, p in self.config.p_coefficient.items():
            self.bus.write("P_Coefficient", name, p)
        for name, i in self.config.i_coefficient.items():
            self.bus.write("I_Coefficient", name, i)
        self.bus.enable_torque()
        logger.info(f"{self.name}: position gains {self.config.p_coefficient}, the other motors LeRobot's 16; "
                    f"integral gains {self.config.i_coefficient or 'none'}, the others 0")

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        """LeKiwi's observation (positions, loads, speeds, the gripper's temperature, cameras),
        the base still."""
        start = time.perf_counter()
        arm_pos = self.bus.sync_read("Present_Position", self.arm_motors)
        obs = {f"{k}.pos": v for k, v in arm_pos.items()}
        obs.update({f"{k}.load": abs(v) for k, v in self.bus.sync_read("Present_Load", self.arm_motors).items()})
        obs.update({f"{k}.speed": v for k, v in self._arm_speeds(arm_pos, start).items()})
        if self._obs_count % TEMP_READ_EVERY == 0:  # every motor's, for the integral gain's heat
            self._temps = {k: float(v) for k, v in self.bus.sync_read("Present_Temperature", self.arm_motors).items()}
            self._gripper_temp = self._temps["arm_gripper"]
        self._obs_count += 1
        obs.update({f"{k}.temp": v for k, v in self._temps.items()})
        obs["arm_gripper.temp"] = self._gripper_temp
        obs.update(STILL)
        self._read_ms.append((time.perf_counter() - start) * 1e3)
        if len(self._read_ms) >= READ_STATS_EVERY:
            logger.info(f"{self} motor reads: mean {np.mean(self._read_ms):.1f} ms, max {np.max(self._read_ms):.1f} ms")
            self._read_ms = []
        for cam_key, cam in self.cameras.items():
            obs[cam_key] = cam.read_latest()
        return obs

    def send_action(self, action: RobotAction) -> RobotAction:
        """The arm's goal positions; base velocities dropped (there's no base)."""
        goal = {k.removesuffix(".pos"): v for k, v in action.items() if k.endswith(".pos")}
        self.bus.sync_write("Goal_Position", goal)
        return {**{f"{k}.pos": v for k, v in goal.items()}, **STILL}

    def stop_base(self) -> None:
        pass

    def wheel_raw_to_body(self, *wheels) -> dict[str, float]:
        return dict(STILL)

    _wheel_raw_to_body = wheel_raw_to_body
