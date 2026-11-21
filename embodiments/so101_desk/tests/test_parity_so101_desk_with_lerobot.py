"""Parity of the desk arm's robot class on gemma_bot.lekiwi.robot.LeKiwi with the one it replaced,
on LeRobot's LeKiwi (the fork's, still installed).

_LeRobotSO101Desk below is gemma_bot.so101_desk.robot.SO101Desk as it was before the move (commit
970e41a), on LeRobot's classes. Each runs on the same scripted servos (feetech_fakes, from
packages/feetech/tests) with the same calibration file, and must send the same packets and return
the same values for connect (with this arm's gains), observations (across the temperature
interval), send_action, stop_base and disconnect; the calibration file is the same path and
re-saves byte for byte.

The whole module skips without LeRobot: it goes with LeRobot (phase 5 of the plan to drop it).
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")

TESTS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TESTS / "packages" / "feetech" / "tests"))
sys.path.insert(0, str(TESTS / "embodiments" / "lekiwi" / "tests"))

import lerobot.robots.robot as lr_robot_module  # noqa: E402
import test_parity_lekiwi_with_lerobot as lekiwi_parity  # noqa: E402
from feetech_fakes import FakeServos, fake_sdk  # noqa: E402
from lerobot.cameras import CameraConfig as LrCameraConfig  # noqa: E402
from lerobot.motors import Motor as LrMotor, MotorNormMode as LrNormMode  # noqa: E402
from lerobot.motors.feetech import FeetechMotorsBus as LrBus  # noqa: E402
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig as LrLeKiwiConfig  # noqa: E402
from lerobot.robots.lekiwi.lekiwi import (  # noqa: E402
    READ_STATS_EVERY,
    TEMP_READ_EVERY,
    LeKiwi as LrLeKiwi,
    logger as lr_logger,
)
from lerobot.utils.decorators import check_if_not_connected as lr_check_if_not_connected  # noqa: E402

from gemma_bot.feetech import tables  # noqa: E402
from gemma_bot.feetech.encoding import encode_sign_magnitude  # noqa: E402
from gemma_bot.so101_desk.robot import SO101Desk, SO101DeskConfig  # noqa: E402

plain, outcome, set_reg = lekiwi_parity.plain, lekiwi_parity.outcome, lekiwi_parity.set_reg
TABLE = tables.STS_SMS_SERIES_CONTROL_TABLE
ROBOT_ID = "desk_parity"
CALIBRATION = {m: c for m, c in lekiwi_parity.CALIBRATION.items() if m.startswith("arm_")}
ARM = list(CALIBRATION)

# --- the desk arm's robot class before the move, on LeRobot's LeKiwi (commit 970e41a) ---

STILL = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}


@dataclass
class _LeRobotSO101DeskConfig(LrLeKiwiConfig):
    port: str = "/dev/cu.usbmodem5B8F0877801"
    id: str = "so101_desk"
    cameras: dict[str, LrCameraConfig] = field(default_factory=dict)
    p_coefficient: dict[str, int] = field(default_factory=lambda: {"arm_shoulder_lift": 24, "arm_elbow_flex": 24})
    i_coefficient: dict[str, int] = field(default_factory=dict)


class _LeRobotSO101Desk(LrLeKiwi):
    config_class = _LeRobotSO101DeskConfig
    name = "so101_desk"

    def __init__(self, config):
        super().__init__(config)
        body = LrNormMode.DEGREES if config.use_degrees else LrNormMode.RANGE_M100_100
        self.bus = LrBus(
            port=config.port,
            motors={
                "arm_shoulder_pan": LrMotor(1, "sts3215", body),
                "arm_shoulder_lift": LrMotor(2, "sts3215", body),
                "arm_elbow_flex": LrMotor(3, "sts3215", body),
                "arm_wrist_flex": LrMotor(4, "sts3215", body),
                "arm_wrist_roll": LrMotor(5, "sts3215", body),
                "arm_gripper": LrMotor(6, "sts3215", LrNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )
        self.arm_motors = list(self.bus.motors)
        self.base_motors = []
        self._temps: dict[str, float] = {}

    def configure(self) -> None:
        super().configure()
        self.bus.disable_torque()
        for name, p in self.config.p_coefficient.items():
            self.bus.write("P_Coefficient", name, p)
        for name, i in self.config.i_coefficient.items():
            self.bus.write("I_Coefficient", name, i)
        self.bus.enable_torque()
        lr_logger.info(f"{self.name}: position gains {self.config.p_coefficient}")

    @lr_check_if_not_connected
    def get_observation(self):
        start = time.perf_counter()
        arm_pos = self.bus.sync_read("Present_Position", self.arm_motors)
        obs = {f"{k}.pos": v for k, v in arm_pos.items()}
        obs.update({f"{k}.load": abs(v) for k, v in self.bus.sync_read("Present_Load", self.arm_motors).items()})
        obs.update({f"{k}.speed": v for k, v in self._arm_speeds(arm_pos, start).items()})
        if self._obs_count % TEMP_READ_EVERY == 0:
            self._temps = {k: float(v) for k, v in self.bus.sync_read("Present_Temperature", self.arm_motors).items()}
            self._gripper_temp = self._temps["arm_gripper"]
        self._obs_count += 1
        obs.update({f"{k}.temp": v for k, v in self._temps.items()})
        obs["arm_gripper.temp"] = self._gripper_temp
        obs.update(STILL)
        self._read_ms.append((time.perf_counter() - start) * 1e3)
        if len(self._read_ms) >= READ_STATS_EVERY:
            lr_logger.info(f"{self} motor reads: mean {np.mean(self._read_ms):.1f} ms")
            self._read_ms = []
        for cam_key, cam in self.cameras.items():
            obs[cam_key] = cam.read_latest()
        return obs

    def send_action(self, action):
        goal = {k.removesuffix(".pos"): v for k, v in action.items() if k.endswith(".pos")}
        self.bus.sync_write("Goal_Position", goal)
        return {**{f"{k}.pos": v for k, v in goal.items()}, **STILL}

    def stop_base(self) -> None:
        pass

    def _wheel_raw_to_body(self, *wheels) -> dict[str, float]:
        return dict(STILL)


_LeRobotSO101Desk.__name__ = _LeRobotSO101Desk.__qualname__ = "SO101Desk"  # str(robot), error messages


# --- the scripted servos and the runs ---


def desk_servos(calibrated=True) -> FakeServos:
    servos = FakeServos(range(1, 7))
    for c in CALIBRATION.values():
        id_ = c["id"]
        if calibrated:
            set_reg(servos, "Min_Position_Limit", {id_: c["range_min"]})
            set_reg(servos, "Max_Position_Limit", {id_: c["range_max"]})
            set_reg(servos, "Homing_Offset", {id_: encode_sign_magnitude(c["homing_offset"], 11)})
        set_reg(servos, "Present_Position", {id_: (c["range_min"] + c["range_max"]) // 2})
        set_reg(servos, "Present_Temperature", {id_: 30 + id_})
    return servos


@pytest.fixture
def calibration_dir(tmp_path, monkeypatch):
    """The calibration file at LeRobot's path for the desk arm (robots/so101_desk/<id>.json) under a
    temporary HF_LEROBOT_CALIBRATION (LeRobot's module constant patched too: it reads it at import)."""
    root = tmp_path / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    monkeypatch.setattr(lr_robot_module, "HF_LEROBOT_CALIBRATION", root)
    path = root / "robots" / "so101_desk" / f"{ROBOT_ID}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(CALIBRATION, indent=4))
    return path


@pytest.fixture
def clock(monkeypatch):
    """time.perf_counter as a fixed 1/30 s step (the arm speeds come from it); reset per run."""
    state = {}

    def reset():
        state["it"] = itertools.count()

    reset()
    monkeypatch.setattr(time, "perf_counter", lambda: next(state["it"]) / 30.0)
    return reset


def build(impl, servos, **config):
    with fake_sdk(servos):
        if impl == "lerobot":
            return _LeRobotSO101Desk(_LeRobotSO101DeskConfig(port="/dev/fake", id=ROBOT_ID, **config))
        return SO101Desk(SO101DeskConfig(port="/dev/fake", id=ROBOT_ID, **config))


def parity(scenario, clock, servos_factory=desk_servos, **config):
    runs = {}
    for impl in ("lerobot", "ours"):
        clock()
        servos = servos_factory()
        robot = build(impl, servos, **config)
        results = scenario(robot, servos)
        runs[impl] = (list(servos.log), results)
    assert runs["ours"][0] == runs["lerobot"][0]
    assert runs["ours"][1] == runs["lerobot"][1]
    return runs["ours"]


def test_construction_reads_the_same_calibration_file(calibration_dir):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    assert ours.calibration_fpath == lr.calibration_fpath == calibration_dir
    assert {m: vars(c) for m, c in ours.bus.calibration.items()} == CALIBRATION
    assert (ours.arm_motors, ours.base_motors) == (lr.arm_motors, lr.base_motors)
    assert {m: (v.id, v.model, v.norm_mode.value) for m, v in ours.bus.motors.items()} == {
        m: (v.id, v.model, v.norm_mode.value) for m, v in lr.bus.motors.items()
    }
    assert ours.observation_features == lr.observation_features
    assert ours.action_features == lr.action_features
    assert str(ours) == str(lr) and ours.name == lr.name == "so101_desk"
    assert SO101DeskConfig().id == _LeRobotSO101DeskConfig().id
    assert SO101DeskConfig().port == _LeRobotSO101DeskConfig().port
    assert SO101DeskConfig().p_coefficient == _LeRobotSO101DeskConfig().p_coefficient
    assert SO101DeskConfig().cameras == _LeRobotSO101DeskConfig().cameras == {}


@pytest.mark.parametrize("i_gain", [{}, {"arm_shoulder_lift": 3, "arm_elbow_flex": 3}], ids=["no-i", "i-gain"])
def test_a_session_connect_observe_act_stop_disconnect(calibration_dir, clock, i_gain):
    """connect(calibrate=False) (configure with this arm's gains), 62 observations (the
    temperatures read at the 1st and the 61st), actions (base velocities dropped), stop_base,
    the wheels' body velocity, disconnect, an observation after."""

    def scenario(robot, servos):
        out = [outcome(robot.connect, calibrate=False), outcome(lambda: robot.is_calibrated)]
        for i in range(62):
            set_reg(servos, "Present_Position", {id_: 1500 + 7 * i * id_ for id_ in range(1, 7)})
            set_reg(servos, "Present_Load", {id_: encode_sign_magnitude((-1) ** id_ * 20 * id_, 10) for id_ in range(1, 7)})
            set_reg(servos, "Present_Temperature", {id_: 40 + i + id_ for id_ in range(1, 7)})
            out.append(outcome(robot.get_observation))
        for x, y, theta in [(0.1, 0.0, 0.0), (0.0, -0.2, 30.0)]:
            action = {f"{m}.pos": 10.0 * k - 30.0 for k, m in enumerate(ARM)}
            action["arm_gripper.pos"] = 42.5
            out.append(outcome(robot.send_action, {**action, "x.vel": x, "y.vel": y, "theta.vel": theta}))
        out.append(outcome(robot.send_action, {"arm_gripper.pos": 5.0}))  # the arm alone
        out.append(outcome(robot.stop_base))
        out.append(outcome(robot._wheel_raw_to_body, 1, 2, 3))
        out.append(outcome(robot.disconnect))
        out.append(outcome(lambda: robot.is_connected))
        out.append(outcome(robot.get_observation))  # not connected
        return out

    log, results = parity(scenario, clock, i_coefficient=i_gain)
    reads = [e for e in log if e[0] == "sync_read" and e[1] == TABLE["Present_Temperature"][0]]
    assert len(reads) == 2
    assert results[-1][1] == "DeviceNotConnectedError"


def test_connect_with_calibrate_writes_the_file_to_mismatched_motors(calibration_dir, clock, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    def scenario(robot, servos):
        return [outcome(robot.connect), outcome(lambda: robot.is_calibrated)]

    _, results = parity(scenario, clock, servos_factory=lambda: desk_servos(calibrated=False))
    assert results[-1] is True


def test_the_base_reads_still(calibration_dir):
    ours = build("ours", FakeServos([]))
    assert ours.wheel_raw_to_body(1, 2, 3) == ours._wheel_raw_to_body(4, 5, 6) == STILL


def test_calibration_saves_byte_identical(calibration_dir, tmp_path):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    lr._save_calibration(tmp_path / "lr.json")
    ours.save_calibration(tmp_path / "ours.json")
    assert (tmp_path / "ours.json").read_bytes() == (tmp_path / "lr.json").read_bytes()
    original = calibration_dir.read_bytes()
    ours.save_calibration()
    assert calibration_dir.read_bytes() == original
