#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec) lerobot/robots/lekiwi/lekiwi.py
# and lerobot/robots/lekiwi/config_lekiwi.py, with what they use of lerobot/robots/robot.py (the
# calibration file), lerobot/robots/config.py (id, calibration_dir, the cameras' check) and
# lerobot/robots/utils.py (ensure_safe_goal_position), without draccus.

"""LeKiwi: the three-omniwheel base and the SO-101 arm on one Feetech bus, ids 1-9, and its
two cameras. LeRobot's LeKiwi with the fork's additions (the arm's loads and speeds, the
gripper's temperature every TEMP_READ_EVERY reads, the read-time log every READ_STATS_EVERY, the
faster wheels' max_raw 4500, the cameras by USB port in MJPG with a connect retry), behaving as
LeRobot's does, packet for packet (test_parity_lekiwi_with_lerobot.py at fbb75e2, deleted with LeRobot).

Differences from LeRobot's:
- A plain dataclass config, no draccus RobotConfig registry; no Robot base class (its calibration
  file handling is here, through gemma_bot.feetech.calibration_store, same path and bytes).
- The wheel kinematics and the calibration save are public (body_to_wheel_raw, wheel_raw_to_body,
  degps_to_raw, raw_to_degps, save_calibration, load_calibration); the _-prefixed names stay as
  aliases.
- send_action's max_relative_target clipping works: LeRobot's looked the present positions up by
  "<motor>.pos" in a dict keyed by "<motor>" and raised KeyError. Nothing in gemma-bot sets it.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from functools import cached_property, wraps
from itertools import chain
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np

from gemma_bot.executor.camera import (
    CameraConfig,
    Cv2Rotation,
    OpenCVCameraConfig,
    make_cameras_from_configs,
)
from gemma_bot.feetech import FeetechBus, Motor, MotorCalibration, MotorNormMode, OperatingMode
from gemma_bot.feetech.bus import DeviceNotConnectedError, check_if_already_connected
from gemma_bot.feetech.calibration_store import calibration_path, load_calibration, save_calibration

logger = logging.getLogger(__name__)

# The gripper temperature is read every this many observations (~2 s at 30 Hz).
TEMP_READ_EVERY = 60
# The motor read time per observation is logged every this many observations (~1 min at 30 Hz).
READ_STATS_EVERY = 1800

type RobotAction = dict[str, Any]
type RobotObservation = dict[str, Any]

def check_if_bus_not_connected(func):
    """check_if_not_connected for the motor bus alone, for the calls the control loop makes every
    tick (send_action, get_observation). A robot's is_connected counts its cameras too, and the
    executor's camera watchdog disconnects a camera to reconnect it: with the whole-robot check,
    every send_action() raised "not connected" for those seconds, the arm and wheels got no
    commands, and the brain's move failed ("tracking error 27.5 deg", LeKiwi, Dec 1: the wrist
    camera's USB dropped 0.7 s into the first move, a loose plug)."""

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if not self.bus.is_connected:
            raise DeviceNotConnectedError(f"{self.__class__.__name__}'s motor bus is not connected. Run `.connect()` first.")
        return func(self, *args, **kwargs)

    return wrapper


# The wheels' rolling radius when nothing is measured: LeRobot's LeKiwi (its 100 mm wheels). The
# printed 108 mm wheels roll at ~53.1 mm (the box marker against the odometry, 1.054-1.069 over four
# drives, Nov 15 and 17): drive_test.py measures it and writes it here (<id>.base.json).
WHEEL_RADIUS_M = 0.05
# What a written wheel radius may be (m): well around any SO-101 base's wheels, a check against a
# wrong unit or a bad fit, not a tuning range.
WHEEL_RADIUS_RANGE_M = (0.03, 0.08)  # convention


_CAMERA_BY_PATH = "/dev/v4l/by-path/platform-fd500000.pcie-pci-0000:01:00.0-usb-0:{port}:1.0-video-index0"


def lekiwi_cameras_config() -> dict[str, CameraConfig]:
    return {
        "front": OpenCVCameraConfig(
            # Stable USB-topology-keyed path (physical port 1.2), not a raw /dev/videoN index
            # -- both cameras are the same model and report the identical USB serial number,
            # so /dev/v4l/by-id/ can't tell them apart (it silently collides/aliases), unlike
            # the motor bus's /dev/serial/by-id/ path elsewhere in this project. by-path is
            # keyed by physical port position instead, which stays stable across a USB
            # disconnect/reconnect re-enumeration event (confirmed to happen on this hardware)
            # even though the raw /dev/videoN index it points to can change.
            index_or_path=_CAMERA_BY_PATH.format(port="1.2"),
            fps=30,
            width=640,
            height=480,
            # Mounted the right way up since 2026-10-25 (was upside down: ROTATE_180).
            rotation=Cv2Rotation.NO_ROTATION,
            fourcc="MJPG",
            warmup_s=5,
            # Right after boot (or a fresh host restart) these USB UVC cameras can take up to
            # ~90s to reliably deliver frames while the driver/hardware settles, then work fine.
            # Retry instead of failing the whole host process over a transient boot-time hiccup.
            connect_retry_timeout_s=120,
            connect_retry_interval_s=3,
        ),
        "wrist": OpenCVCameraConfig(
            # Physical port 1.1 -- was hardcoded as /dev/video0 until a real USB
            # disconnect/reconnect re-enumerated it to /dev/video1, which then made every
            # connect attempt fail against the now-stale /dev/video0 path until fixed here.
            index_or_path=_CAMERA_BY_PATH.format(port="1.1"),
            fps=30,
            width=640,
            height=480,
            fourcc="MJPG",
            warmup_s=5,
            connect_retry_timeout_s=120,
            connect_retry_interval_s=3,
        ),
    }


@dataclass
class LeKiwiConfig:
    port: str = "/dev/ttyUSB0"  # port to connect to the bus
    id: str = "kiwi_sn_0"  # robot id: the calibration file's name

    disable_torque_on_disconnect: bool = True

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a dictionary that maps motor
    # names to the max_relative_target value for that motor.
    max_relative_target: float | dict[str, float] | None = None

    cameras: dict[str, CameraConfig] = field(default_factory=lekiwi_cameras_config)

    # Set to `True` for backward compatibility with previous policies/dataset
    use_degrees: bool = False

    # The calibration file's directory, if not LeRobot's (calibration_store.calibration_path).
    calibration_dir: Path | None = None

    def __post_init__(self):
        for config in (self.cameras or {}).values():
            for attr in ["width", "height", "fps"]:
                if getattr(config, attr) is None:
                    raise ValueError(f"Specifying '{attr}' is required for the camera to be used in a robot")


def ensure_safe_goal_position(
    goal_present_pos: dict[str, tuple[float, float]], max_relative_target: float | dict[str, float]
) -> dict[str, float]:
    """Caps relative action target magnitude for safety."""

    if isinstance(max_relative_target, float):
        diff_cap = dict.fromkeys(goal_present_pos, max_relative_target)
    elif isinstance(max_relative_target, dict):
        if not set(goal_present_pos) == set(max_relative_target):
            raise ValueError("max_relative_target keys must match those of goal_present_pos.")
        diff_cap = max_relative_target
    else:
        raise TypeError(max_relative_target)

    warnings_dict = {}
    safe_goal_positions = {}
    for key, (goal_pos, present_pos) in goal_present_pos.items():
        diff = goal_pos - present_pos
        max_diff = diff_cap[key]
        safe_diff = min(diff, max_diff)
        safe_diff = max(safe_diff, -max_diff)
        safe_goal_pos = present_pos + safe_diff
        safe_goal_positions[key] = safe_goal_pos
        if abs(safe_goal_pos - goal_pos) > 1e-4:
            warnings_dict[key] = {
                "original goal_pos": goal_pos,
                "safe goal_pos": safe_goal_pos,
            }

    if warnings_dict:
        logging.warning(
            "Relative goal position magnitude had to be clamped to be safe.\n"
            f"{pformat(warnings_dict, indent=4)}"
        )

    return safe_goal_positions


class LeKiwi:
    """
    The robot includes a three omniwheel mobile base and a remote follower arm.
    The leader arm is connected locally (on the laptop) and its joint positions are recorded and then
    forwarded to the remote follower arm (after applying a safety clamp).
    In parallel, keyboard teleoperation is used to generate raw velocity commands for the wheels.
    """

    config_class = LeKiwiConfig
    name = "lekiwi"

    def __init__(self, config: LeKiwiConfig):
        # The calibration file (LeRobot's Robot.__init__): its directory made, the file loaded if there.
        self.robot_type = self.name
        self.id = config.id
        self.calibration_fpath = calibration_path(self.name, self.id, calibration_dir=config.calibration_dir)
        self.calibration_dir = self.calibration_fpath.parent
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        self.calibration: dict[str, MotorCalibration] = {}
        if self.calibration_fpath.is_file():
            self.load_calibration()
        # The base's measured values, beside the motors' file (LeRobot's format has no room for them).
        self.base_calibration_fpath = self.calibration_fpath.with_suffix(".base.json")
        self.wheel_radius_m, self.wheel_radius_source = WHEEL_RADIUS_M, "default"
        if self.base_calibration_fpath.is_file():
            self.wheel_radius_m = float(json.loads(self.base_calibration_fpath.read_text())["wheel_radius_m"])
            self.wheel_radius_source = "measured"

        self.config = config
        self._prev_arm: tuple[float, dict[str, float]] | None = None  # (time, positions) for _arm_speeds
        self._obs_count = 0
        self._gripper_temp = float("nan")
        self._read_ms: list[float] = []
        # Cameras that gave no frame in the last get_observation(): name -> why. The executor's
        # watchdog reconnects them (robot_bridge.RobotBridge._maybe_recover_cameras).
        self.camera_errors: dict[str, str] = {}
        norm_mode_body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        self.bus = FeetechBus(
            port=self.config.port,
            motors={
                # arm
                "arm_shoulder_pan": Motor(1, "sts3215", norm_mode_body),
                "arm_shoulder_lift": Motor(2, "sts3215", norm_mode_body),
                "arm_elbow_flex": Motor(3, "sts3215", norm_mode_body),
                "arm_wrist_flex": Motor(4, "sts3215", norm_mode_body),
                "arm_wrist_roll": Motor(5, "sts3215", norm_mode_body),
                "arm_gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
                # base
                "base_left_wheel": Motor(7, "sts3215", MotorNormMode.RANGE_M100_100),
                "base_back_wheel": Motor(8, "sts3215", MotorNormMode.RANGE_M100_100),
                "base_right_wheel": Motor(9, "sts3215", MotorNormMode.RANGE_M100_100),
            },
            calibration=self.calibration,
        )
        self.arm_motors = [motor for motor in self.bus.motors if motor.startswith("arm")]
        self.base_motors = [motor for motor in self.bus.motors if motor.startswith("base")]
        self.cameras = make_cameras_from_configs(config.cameras)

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

    # --- the calibration file (LeRobot's Robot._load_calibration, _save_calibration) ---

    def load_calibration(self, fpath: Path | None = None) -> None:
        """self.calibration from the file (by default self.calibration_fpath)."""
        self.calibration = load_calibration(self.calibration_fpath if fpath is None else fpath)

    def save_calibration(self, fpath: Path | None = None) -> None:
        """self.calibration to the file (by default self.calibration_fpath), as LeRobot writes it."""
        save_calibration(self.calibration, self.calibration_fpath if fpath is None else fpath)

    _load_calibration = load_calibration
    _save_calibration = save_calibration

    def set_wheel_radius(self, radius_m: float, save: bool, how: str = "") -> None:
        """The wheels' rolling radius used by both wheel conversions from the next tick, and in
        <id>.base.json when save (read at start). Raises ValueError outside WHEEL_RADIUS_RANGE_M."""
        lo, hi = WHEEL_RADIUS_RANGE_M
        if not lo <= radius_m <= hi:
            raise ValueError(f"wheel radius {radius_m} m outside {lo}-{hi} m")
        self.wheel_radius_m, self.wheel_radius_source = float(radius_m), "measured"
        if save:
            self.base_calibration_fpath.write_text(
                json.dumps({"wheel_radius_m": round(float(radius_m), 5), "how": how}, indent=1) + "\n"
            )

    # --- features ---

    @property
    def _state_ft(self) -> dict[str, type]:
        return dict.fromkeys(
            (
                "arm_shoulder_pan.pos",
                "arm_shoulder_lift.pos",
                "arm_elbow_flex.pos",
                "arm_wrist_flex.pos",
                "arm_wrist_roll.pos",
                "arm_gripper.pos",
                "x.vel",
                "y.vel",
                "theta.vel",
            ),
            float,
        )

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._state_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._state_ft

    # --- connecting, calibrating, configuring ---

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            logger.info(
                "Mismatch between calibration values in the motor and the calibration file or no calibration file found"
            )
            self.calibrate()

        for cam in self.cameras.values():
            cam.connect()

        self.configure()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return self.bus.is_calibrated

    def calibrate(self) -> None:
        """At the keyboard (connect() on a mismatch, run by hand: the server without
        --allow-uncalibrated in a terminal)."""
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

        motors = self.arm_motors + self.base_motors

        self.bus.disable_torque(self.arm_motors)
        for name in self.arm_motors:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

        input("Move robot to the middle of its range of motion and press ENTER....")
        homing_offsets = self.bus.set_half_turn_homings(self.arm_motors)

        homing_offsets.update(dict.fromkeys(self.base_motors, 0))

        # Wheels are true full-turn motors (no mechanical stop); wrist_roll has a physical
        # stop on SO-101 and must have its actual range recorded.
        full_turn_motors = [motor for motor in motors if "wheel" in motor]
        unknown_range_motors = [motor for motor in motors if motor not in full_turn_motors]

        print(
            "Move all arm joints sequentially through their "
            "entire ranges of motion.\nRecording positions. Press ENTER to stop..."
        )
        range_mins, range_maxes = self.bus.record_ranges_of_motion(unknown_range_motors)
        for name in full_turn_motors:
            range_mins[name] = 0
            range_maxes[name] = 4095

        self.calibration = {}
        for name, motor in self.bus.motors.items():
            self.calibration[name] = MotorCalibration(
                id=motor.id,
                drive_mode=0,
                homing_offset=homing_offsets[name],
                range_min=range_mins[name],
                range_max=range_maxes[name],
            )

        self.bus.write_calibration(self.calibration)
        self.save_calibration()
        print("Calibration saved to", self.calibration_fpath)

    def configure(self):
        # Set-up arm actuators (position mode)
        # We assume that at connection time, arm is in a rest position,
        # and torque can be safely disabled to run calibration.
        self.bus.disable_torque()
        self.bus.configure_motors()
        for name in self.arm_motors:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
            # Set P_Coefficient to lower value to avoid shakiness (Default is 32)
            self.bus.write("P_Coefficient", name, 16)
            # Set I_Coefficient and D_Coefficient to default value 0 and 32
            self.bus.write("I_Coefficient", name, 0)
            self.bus.write("D_Coefficient", name, 32)

        for name in self.base_motors:
            self.bus.write("Operating_Mode", name, OperatingMode.VELOCITY.value)

        self.bus.enable_torque()

    def setup_motors(self) -> None:
        for motor in chain(reversed(self.arm_motors), reversed(self.base_motors)):
            input(f"Connect the controller board to the '{motor}' motor only and press enter.")
            self.bus.setup_motor(motor)
            print(f"'{motor}' motor id set to {self.bus.motors[motor].id}")

    # --- the base's kinematics ---

    @staticmethod
    def degps_to_raw(degps: float) -> int:
        steps_per_deg = 4096.0 / 360.0
        speed_in_steps = degps * steps_per_deg
        speed_int = int(round(speed_in_steps))
        # Cap the value to fit within signed 16-bit range (-32768 to 32767)
        if speed_int > 0x7FFF:
            speed_int = 0x7FFF  # 32767 -> maximum positive value
        elif speed_int < -0x8000:
            speed_int = -0x8000  # -32768 -> minimum negative value
        return speed_int

    @staticmethod
    def raw_to_degps(raw_speed: int) -> float:
        steps_per_deg = 4096.0 / 360.0
        magnitude = raw_speed
        degps = magnitude / steps_per_deg
        return degps

    def body_to_wheel_raw(
        self,
        x: float,
        y: float,
        theta: float,
        wheel_radius: float | None = None,
        base_radius: float = 0.125,
        max_raw: int = 4500,
    ) -> dict:
        """
        Convert desired body-frame velocities into wheel raw commands.

        Parameters:
          x_cmd      : Linear velocity in x (m/s).
          y_cmd      : Linear velocity in y (m/s).
          theta_cmd  : Rotational velocity (deg/s).
          wheel_radius: Radius of each wheel (meters); None: wheel_radius_m, measured or the default.
          base_radius : Distance from the center of rotation to each wheel (meters).
          max_raw    : Maximum allowed raw command (ticks) per wheel.

        Returns:
          A dictionary with wheel raw commands:
             {"base_left_wheel": value, "base_back_wheel": value, "base_right_wheel": value}.

        Notes:
          - Internally, the method converts theta_cmd to rad/s for the kinematics.
          - The raw command is computed from the wheels angular speed in deg/s
            using degps_to_raw(). If any command exceeds max_raw, all commands
            are scaled down proportionally.
        """
        # Convert rotational velocity from deg/s to rad/s.
        theta_rad = theta * (np.pi / 180.0)
        # Create the body velocity vector [x, y, theta_rad].
        velocity_vector = np.array([x, y, theta_rad])

        # Define the wheel mounting angles with a -90° offset.
        angles = np.radians(np.array([240, 0, 120]) - 90)
        # Build the kinematic matrix: each row maps body velocities to a wheel’s linear speed.
        # The third column (base_radius) accounts for the effect of rotation.
        m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])

        # Compute each wheel’s linear speed (m/s) and then its angular speed (rad/s).
        wheel_linear_speeds = m.dot(velocity_vector)
        wheel_angular_speeds = wheel_linear_speeds / (self.wheel_radius_m if wheel_radius is None else wheel_radius)

        # Convert wheel angular speeds from rad/s to deg/s.
        wheel_degps = wheel_angular_speeds * (180.0 / np.pi)

        # Scaling
        steps_per_deg = 4096.0 / 360.0
        raw_floats = [abs(degps) * steps_per_deg for degps in wheel_degps]
        max_raw_computed = max(raw_floats)
        if max_raw_computed > max_raw:
            scale = max_raw / max_raw_computed
            wheel_degps = wheel_degps * scale

        # Convert each wheel’s angular speed (deg/s) to a raw integer.
        wheel_raw = [self.degps_to_raw(deg) for deg in wheel_degps]

        return {
            "base_left_wheel": wheel_raw[0],
            "base_back_wheel": wheel_raw[1],
            "base_right_wheel": wheel_raw[2],
        }

    def wheel_raw_to_body(
        self,
        left_wheel_speed,
        back_wheel_speed,
        right_wheel_speed,
        wheel_radius: float | None = None,
        base_radius: float = 0.125,
    ) -> dict[str, Any]:
        """
        Convert wheel raw command feedback back into body-frame velocities.

        Parameters:
          wheel_raw   : Vector with raw wheel commands ("base_left_wheel", "base_back_wheel", "base_right_wheel").
          wheel_radius: Radius of each wheel (meters); None: wheel_radius_m, measured or the default.
          base_radius : Distance from the robot center to each wheel (meters).

        Returns:
          A dict (x.vel, y.vel, theta.vel) all in m/s
        """

        # Convert each raw command back to an angular speed in deg/s.
        wheel_degps = np.array(
            [
                self.raw_to_degps(left_wheel_speed),
                self.raw_to_degps(back_wheel_speed),
                self.raw_to_degps(right_wheel_speed),
            ]
        )

        # Convert from deg/s to rad/s.
        wheel_radps = wheel_degps * (np.pi / 180.0)
        # Compute each wheel’s linear speed (m/s) from its angular speed.
        wheel_linear_speeds = wheel_radps * (self.wheel_radius_m if wheel_radius is None else wheel_radius)

        # Define the wheel mounting angles with a -90° offset.
        angles = np.radians(np.array([240, 0, 120]) - 90)
        m = np.array([[np.cos(a), np.sin(a), base_radius] for a in angles])

        # Solve the inverse kinematics: body_velocity = M⁻¹ · wheel_linear_speeds.
        m_inv = np.linalg.inv(m)
        velocity_vector = m_inv.dot(wheel_linear_speeds)
        x, y, theta_rad = velocity_vector
        theta = theta_rad * (180.0 / np.pi)
        return {
            "x.vel": x,
            "y.vel": y,
            "theta.vel": theta,
        }  # m/s and deg/s

    # LeRobot's names, kept for the code that called them.
    _degps_to_raw = degps_to_raw
    _raw_to_degps = raw_to_degps
    _body_to_wheel_raw = body_to_wheel_raw
    _wheel_raw_to_body = wheel_raw_to_body

    # --- observing and acting ---

    def _arm_speeds(self, arm_pos: dict[str, float], now: float) -> dict[str, float]:
        """|speed| of each arm motor in raw steps/s (Present_Velocity's unit) from the change in
        its normalized position since the previous call, through its calibration range; 0 on the
        first call."""
        prev, self._prev_arm = self._prev_arm, (now, dict(arm_pos))
        if prev is None or now <= prev[0]:
            return dict.fromkeys(arm_pos, 0.0)
        dt = now - prev[0]
        speeds = {}
        for m, pos in arm_pos.items():
            mode = self.bus.motors[m].norm_mode
            if mode is MotorNormMode.DEGREES:
                steps_per_unit = 4096 / 360
            else:
                cal = self.calibration[m]
                steps_per_unit = (cal.range_max - cal.range_min) / (200 if mode is MotorNormMode.RANGE_M100_100 else 100)
            speeds[m] = abs(pos - prev[1][m]) * steps_per_unit / dt
        return speeds

    @check_if_bus_not_connected
    def get_observation(self) -> RobotObservation:
        # Read actuators position for arm and vel for base
        start = time.perf_counter()
        arm_pos = self.bus.sync_read("Present_Position", self.arm_motors)
        base_wheel_vel = self.bus.sync_read("Present_Velocity", self.base_motors)

        base_vel = self.wheel_raw_to_body(
            base_wheel_vel["base_left_wheel"],
            base_wheel_vel["base_back_wheel"],
            base_wheel_vel["base_right_wheel"],
        )

        arm_state = {f"{k}.pos": v for k, v in arm_pos.items()}

        # Read arm motor loads for torque feedback; sync_read applies sign-magnitude decoding
        arm_load = self.bus.sync_read("Present_Load", self.arm_motors)
        arm_load_state = {f"{k}.load": abs(v) for k, v in arm_load.items()}

        # Arm speeds for stall detection, from the position change since the last read instead
        # of a Present_Velocity read (one bus round trip less per tick).
        arm_speed_state = {f"{k}.speed": v for k, v in self._arm_speeds(arm_pos, start).items()}

        # Gripper temperature (deg C) for the auto mode's hold protection (auto_control.py): it
        # changes over minutes, so it's read every TEMP_READ_EVERY observations, not every tick.
        if self._obs_count % TEMP_READ_EVERY == 0:
            self._gripper_temp = float(self.bus.sync_read("Present_Temperature", ["arm_gripper"])["arm_gripper"])
        self._obs_count += 1

        obs_dict = {**arm_state, **base_vel, **arm_load_state, **arm_speed_state, "arm_gripper.temp": self._gripper_temp}

        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")
        self._read_ms.append(dt_ms)
        if len(self._read_ms) >= READ_STATS_EVERY:
            logger.info(
                f"{self} motor reads: mean {np.mean(self._read_ms):.1f} ms, max {np.max(self._read_ms):.1f} ms "
                f"over {len(self._read_ms)} observations"
            )
            self._read_ms = []

        self._read_cameras(obs_dict)
        return obs_dict

    def _read_cameras(self, obs: RobotObservation) -> None:
        """Each camera's latest frame into obs. A camera with no frame (unplugged, reconnecting,
        stale) is left out and named in camera_errors, and the motors' readings still go out: a
        camera's error used to fail the whole observation, freezing the joints the executor
        tracks moves with."""
        errors = {}
        for cam_key, cam in self.cameras.items():
            try:
                obs[cam_key] = cam.read_latest()
            except Exception as e:  # DeviceNotConnectedError, RuntimeError (no frames, stale), OSError
                errors[cam_key] = f"{type(e).__name__}: {e}"
        self.camera_errors = errors

    @check_if_bus_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Command lekiwi to move to a target joint configuration.

        The relative action magnitude may be clipped depending on the configuration parameter
        `max_relative_target`. In this case, the action sent differs from original action.
        Thus, this function always returns the action actually sent.

        Raises:
            DeviceNotConnectedError: if robot is not connected.

        Returns:
            RobotAction: the action sent to the motors, potentially clipped.
        """

        arm_goal_pos = {k: v for k, v in action.items() if k.endswith(".pos")}
        base_goal_vel = {k: v for k, v in action.items() if k.endswith(".vel")}

        base_wheel_goal_vel = self.body_to_wheel_raw(
            base_goal_vel["x.vel"], base_goal_vel["y.vel"], base_goal_vel["theta.vel"]
        )

        # Cap goal position when too far away from present position.
        # /!\ Slower fps expected due to reading from the follower.
        if self.config.max_relative_target is not None:
            present_pos = self.bus.sync_read("Present_Position", self.arm_motors)
            # By motor name: LeRobot's looked up "<motor>.pos" here and raised KeyError.
            goal_present_pos = {
                key: (g_pos, present_pos[key.removesuffix(".pos")]) for key, g_pos in arm_goal_pos.items()
            }
            arm_safe_goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
            arm_goal_pos = arm_safe_goal_pos

        # Send goal position to the actuators
        arm_goal_pos_raw = {k.replace(".pos", ""): v for k, v in arm_goal_pos.items()}
        self.bus.sync_write("Goal_Position", arm_goal_pos_raw)
        self.bus.sync_write("Goal_Velocity", base_wheel_goal_vel)

        return {**arm_goal_pos, **base_goal_vel}

    def stop_base(self):
        self.bus.sync_write("Goal_Velocity", dict.fromkeys(self.base_motors, 0), num_retry=5)
        logger.info("Base motors stopped")

    @check_if_bus_not_connected
    def disconnect(self):
        """The wheels stopped, the motor bus closed (the torque off with disable_torque_on_disconnect),
        then each camera closed on its own. Guarded on the bus alone: with a camera away (unplugged,
        or the watchdog reconnecting it), the whole-robot check raised "not connected" before the
        wheels were stopped or the torque turned off (issue #1). A camera that fails to close is
        logged; the others still close."""
        self.stop_base()
        self.bus.disconnect(self.config.disable_torque_on_disconnect)
        for name, cam in self.cameras.items():
            if not cam.is_connected:
                continue
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001 -- one camera must not keep the others open
                logger.exception("closing the %s camera failed", name)

        logger.info(f"{self} disconnected.")
