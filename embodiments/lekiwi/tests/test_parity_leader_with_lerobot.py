"""Parity of the operator's tools in gemma_bot.lekiwi with LeRobot's (the fork's, still installed):
the leader arm (leader.py vs lerobot.teleoperators.so_leader), the torque-feedback map
(torque_feedback.py vs lerobot.teleoperators.torque_feedback) and the keyboard (keyboard_input.py
vs lerobot.teleoperators.keyboard.KeyboardTeleop).

- The leader: LeRobot's SO101Leader and ours, each on the same scripted servos (feetech_fakes,
  from packages/feetech/tests), with the same calibration file, must send the same packets and
  return the same values for connect (with and without calibrating, both calibrate() branches),
  get_action, send_feedback and disconnect; the calibration file is at the same path and re-saves
  byte for byte.
- The map: map_load_to_torque_limit equal on a grid of loads, speeds and configs, and the configs'
  validation raises alike.
- The keyboard: both driven by the same fake pynput (no real keyboard, no pynput needed), the
  same events give the same get_action() and the same connection state, ESC included.

The whole module skips without LeRobot: it goes with LeRobot (phase 5 of the plan to drop it).
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages" / "feetech" / "tests"))

import lerobot.motors.motors_bus as lr_bus_module  # noqa: E402
import lerobot.teleoperators.keyboard.teleop_keyboard as lr_keyboard_module  # noqa: E402
import lerobot.teleoperators.teleoperator as lr_teleoperator_module  # noqa: E402
from feetech_fakes import FakeServos, fake_sdk  # noqa: E402
from lerobot.teleoperators.so_leader import (  # noqa: E402
    SO101Leader as LrLeader,
    SO101LeaderConfig as LrLeaderConfig,
)
from lerobot.teleoperators.torque_feedback import (  # noqa: E402
    TorqueFeedbackConfig as LrTorqueFeedbackConfig,
    map_load_to_torque_limit as lr_map_load_to_torque_limit,
)
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION as LR_DEFAULT_CALIBRATION  # noqa: E402

import gemma_bot.feetech.bus as our_bus_module  # noqa: E402
from gemma_bot.feetech import tables  # noqa: E402
from gemma_bot.feetech.calibration_store import calibration_path  # noqa: E402
from gemma_bot.feetech.encoding import encode_sign_magnitude  # noqa: E402
from gemma_bot.lekiwi import keyboard_input  # noqa: E402
from gemma_bot.lekiwi.keyboard_input import KeyboardListener  # noqa: E402
from gemma_bot.lekiwi.leader import SO101Leader, SO101LeaderConfig  # noqa: E402
from gemma_bot.lekiwi.leader_keyboard_client import TORQUE_FEEDBACK_CONFIG  # noqa: E402
from gemma_bot.lekiwi.torque_feedback import TorqueFeedbackConfig, map_load_to_torque_limit  # noqa: E402

TABLE = tables.STS_SMS_SERIES_CONTROL_TABLE
LEADER_ID = "leader_parity"
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CALIBRATION = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": -2021, "range_min": 659, "range_max": 3391},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": -1083, "range_min": 839, "range_max": 3199},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 1180, "range_min": 880, "range_max": 3105},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": -2047, "range_min": 830, "range_max": 3220},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 2047, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 1500, "range_min": 2010, "range_max": 3300},
}
REAL_LEADER_FILE = LR_DEFAULT_CALIBRATION / "teleoperators" / "so_leader" / "leader_arm_1.json"


def plain(x):
    """Results compared by value and type (np.float64 vs float shows)."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (int, float, np.number)) and not isinstance(x, bool):
        return (type(x).__name__, x)
    return x


def outcome(fn, *args, **kwargs):
    try:
        return plain(fn(*args, **kwargs))
    except Exception as e:  # noqa: BLE001 - the failure itself is what's compared
        message = (
            str(e).replace("FeetechBus", "FeetechMotorsBus").replace("KeyboardListener", "KeyboardTeleop")
        )
        return ("raise", type(e).__name__, message)


def set_reg(servos, name, values: dict[int, int]):
    addr, length = TABLE[name]
    for id_, v in values.items():
        servos.set(id_, addr, length, v)


def leader_servos(calibrated=True) -> FakeServos:
    servos = FakeServos(range(1, 7))
    for c in CALIBRATION.values():
        id_ = c["id"]
        if calibrated:
            set_reg(servos, "Min_Position_Limit", {id_: c["range_min"]})
            set_reg(servos, "Max_Position_Limit", {id_: c["range_max"]})
            set_reg(servos, "Homing_Offset", {id_: encode_sign_magnitude(c["homing_offset"], 11)})
        set_reg(servos, "Present_Position", {id_: (c["range_min"] + c["range_max"]) // 2})
    set_reg(servos, "Phase", {3: 0x1C})  # bit 4 set on one servo: configure_motors clears it
    return servos


@pytest.fixture
def calibration_root(tmp_path, monkeypatch):
    """A temporary HF_LEROBOT_CALIBRATION (read at each call by ours, at import by LeRobot's: its
    module constant patched too)."""
    root = tmp_path / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    monkeypatch.setattr(lr_teleoperator_module, "HF_LEROBOT_CALIBRATION", root)
    return root


@pytest.fixture
def calibration_file(calibration_root):
    path = calibration_root / "teleoperators" / "so_leader" / f"{LEADER_ID}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(CALIBRATION, indent=4))
    return path


def build(impl, servos, leader_id=LEADER_ID, **config):
    with fake_sdk(servos):
        if impl == "lerobot":
            return LrLeader(LrLeaderConfig(port="/dev/fake", id=leader_id, use_degrees=False, **config))
        return SO101Leader(SO101LeaderConfig(port="/dev/fake", id=leader_id, use_degrees=False, **config))


def parity(scenario, servos_factory=leader_servos, **config):
    runs = {}
    for impl in ("lerobot", "ours"):
        servos = servos_factory()
        leader = build(impl, servos, **config)
        results = scenario(leader, servos)
        runs[impl] = (list(servos.log), results)
    assert runs["ours"][0] == runs["lerobot"][0]
    assert runs["ours"][1] == runs["lerobot"][1]
    return runs["ours"]


# --- the leader arm ---


def test_construction_and_the_calibration_path(calibration_file):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    assert ours.calibration_fpath == lr.calibration_fpath == calibration_file
    assert {m: vars(c) for m, c in ours.calibration.items()} == {
        m: vars(c) for m, c in lr.calibration.items()
    }
    assert {m: vars(c) for m, c in ours.bus.calibration.items()} == CALIBRATION
    assert {m: (v.id, v.model, v.norm_mode.value) for m, v in ours.bus.motors.items()} == {
        m: (v.id, v.model, v.norm_mode.value) for m, v in lr.bus.motors.items()
    }
    assert ours.action_features == lr.action_features
    assert ours.feedback_features == lr.feedback_features
    assert str(ours) == str(lr)


def test_the_default_path_is_the_existing_leader_file():
    """The file the client uses on this Mac, teleoperators/so_leader/leader_arm_1.json, where LeRobot
    keeps it (not built: that would make directories under the real home)."""
    for var in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        if var in os.environ:
            pytest.skip(f"{var} is set: LeRobot read it at import")
    assert calibration_path("so_leader", "leader_arm_1", kind="teleoperators") == REAL_LEADER_FILE


def test_a_session_connect_read_feedback_disconnect(calibration_file):
    """connect(calibrate=False) (configure), get_action at several poses, send_feedback for the
    client's config and others over a range of loads and speeds, disconnect, then calls after it."""
    configs = [
        TorqueFeedbackConfig(
            **{**vars(TORQUE_FEEDBACK_CONFIG), "enabled": True}
        ),  # the client's, switched on
        TorqueFeedbackConfig(
            global_scale_factor=0.5,
            per_motor_scales={"shoulder_pan": 0.5, "gripper": 0.3},
            per_motor_thresholds={"shoulder_pan": 0.3, "gripper": 0.2},
            speed_threshold=50,
        ),
        TorqueFeedbackConfig(enabled=False),
    ]

    def scenario(leader, servos):
        out = [outcome(leader.connect, calibrate=False), outcome(lambda: leader.is_calibrated)]
        for i in range(5):
            set_reg(
                servos,
                "Present_Position",
                {
                    c["id"]: c["range_min"] + 311 * i * c["id"] % (c["range_max"] - c["range_min"])
                    for c in CALIBRATION.values()
                },
            )
            out.append(outcome(leader.get_action))
        for config in configs:
            for load, speed in itertools.product([0, 150, 301, 520, 999, 1000], [0, 49, 51, -200]):
                loads = {m: min(load + 7 * k, 1000) for k, m in enumerate(MOTORS)}
                speeds = dict.fromkeys(MOTORS, speed)
                limits = map_load_to_torque_limit(loads, config, list(loads), speed_dict=speeds)
                out.append(outcome(leader.send_feedback, {f"{m}.torque": v for m, v in limits.items()}))
        out.append(outcome(leader.send_feedback, {"gripper.torque": 12.9, "wrist_roll.torque": 0}))
        out.append(outcome(leader.send_feedback, {f"{m}.torque": 0 for m in MOTORS}))
        out.append(outcome(leader.bus.write, "Goal_Position", "elbow_flex", 12.5))  # the client's stall hold
        out.append(outcome(leader.disconnect))
        out.append(outcome(lambda: leader.is_connected))
        out.append(outcome(leader.get_action))
        out.append(outcome(leader.send_feedback, {"gripper.torque": 5}))
        out.append(outcome(leader.disconnect))
        return out

    log, results = parity(scenario)
    assert any(e[0] == "sync_write" and e[1] == TABLE["Torque_Limit"][0] for e in log)
    assert results[2] != results[3]


def test_connect_twice_raises_alike(calibration_file):
    def scenario(leader, servos):
        return [outcome(leader.connect, calibrate=False), outcome(leader.connect, calibrate=False)]

    parity(scenario)


def test_connect_with_calibrate_writes_the_file_to_mismatched_motors(calibration_file, monkeypatch):
    """calibrate()'s first branch (ENTER at its prompt): the file written to the motors."""
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    def scenario(leader, servos):
        return [outcome(leader.connect), outcome(lambda: leader.is_calibrated)]

    _, results = parity(scenario, servos_factory=lambda: leader_servos(calibrated=False))
    assert results[1] is True


def test_calibrate_from_scratch(calibration_root, monkeypatch, capsys):
    """calibrate()'s second branch (no file): half-turn homings, the ranges recorded until ENTER,
    written to the motors and saved; the saved files byte-identical."""
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    files = {}

    def scenario(leader, servos):
        reads = {"n": 0}

        def on_sync_read(s, addr):
            if addr != TABLE["Present_Position"][0]:
                return
            reads["n"] += 1
            for id_ in range(1, 7):
                s.set(id_, addr, 2, 2047 + ((-1) ** reads["n"]) * 60 * id_ * min(reads["n"], 4))

        servos.on_sync_read = on_sync_read
        presses = itertools.chain([False] * 5, itertools.repeat(True))
        monkeypatch.setattr(lr_bus_module, "enter_pressed", lambda: next(presses))
        monkeypatch.setattr(our_bus_module, "enter_pressed", lambda: next(presses))
        out = [outcome(leader.connect), outcome(lambda: {m: vars(c) for m, c in leader.calibration.items()})]
        out.append(capsys.readouterr().out)
        files[type(leader).__module__] = leader.calibration_fpath.read_bytes()
        leader.calibration_fpath.unlink()
        return out

    parity(scenario, servos_factory=lambda: leader_servos(calibrated=False))
    assert len(set(files.values())) == 1 and len(files) == 2


def test_calibration_saves_byte_identical(calibration_root, tmp_path):
    """The real leader file, if this computer has it (read only, copied), else the synthetic one:
    loaded alike by both, re-saved to its own bytes."""
    path = calibration_root / "teleoperators" / "so_leader" / f"{LEADER_ID}.json"
    path.parent.mkdir(parents=True)
    if REAL_LEADER_FILE.is_file():
        shutil.copyfile(REAL_LEADER_FILE, path)
    else:
        path.write_text(json.dumps(CALIBRATION, indent=4))
    original = path.read_bytes()
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    assert {m: vars(c) for m, c in ours.calibration.items()} == {
        m: vars(c) for m, c in lr.calibration.items()
    }
    lr._save_calibration(tmp_path / "lr.json")
    ours.save_calibration(tmp_path / "ours.json")
    assert (tmp_path / "ours.json").read_bytes() == (tmp_path / "lr.json").read_bytes()
    ours.save_calibration()
    assert path.read_bytes() == original


# --- the torque-feedback map ---

CONFIGS = [
    {},
    {"enabled": False},
    {"global_scale_factor": 0.5, "per_motor_scales": {"shoulder_pan": 0.8, "gripper": 0.5}},
    {
        "global_scale_factor": 1.0,
        "per_motor_scales": dict.fromkeys(MOTORS, 1.0),
        "per_motor_thresholds": {"shoulder_pan": 0.3, "shoulder_lift": 0.5, "gripper": 0.2},
        "speed_threshold": 50,
    },
    {"per_motor_scales": {"gripper": 0.3}, "per_motor_thresholds": {"gripper": 0.0}, "speed_threshold": 0},
    {"per_motor_scales": {"gripper": 1.0}, "per_motor_thresholds": {"gripper": 1.0}},
    {**vars(TORQUE_FEEDBACK_CONFIG), "enabled": True},  # the client's, switched on
]


@pytest.mark.parametrize("config", CONFIGS)
def test_map_load_to_torque_limit_grid(config, caplog):
    lr_config, our_config = LrTorqueFeedbackConfig(**config), TorqueFeedbackConfig(**config)
    loads = [0, 1, 150, 200, 299.5, 300, 301, 500, 999, 1000, 1500, -50]
    speeds = [None, 0, 50, 50.5, -51, 400]
    for load, speed, names in itertools.product(loads, speeds, [None, ["gripper"], MOTORS]):
        load_dict = {m: load + 3 * k for k, m in enumerate(["shoulder_pan", "gripper", "elbow_flex"])}
        speed_dict = None if speed is None else {"shoulder_pan": speed, "gripper": -speed}
        caplog.clear()
        # A load over 1000 on a motor with threshold 1 divides by zero in both: compared too.
        theirs = outcome(lr_map_load_to_torque_limit, load_dict, lr_config, names, speed_dict=speed_dict)
        lr_logs = [r.getMessage() for r in caplog.records]
        caplog.clear()
        ours = outcome(map_load_to_torque_limit, load_dict, our_config, names, speed_dict=speed_dict)
        assert ours == theirs
        assert [r.getMessage() for r in caplog.records] == lr_logs


@pytest.mark.parametrize(
    "config",
    [
        {"global_scale_factor": 1.1},
        {"global_scale_factor": -0.1},
        {"per_motor_scales": {"gripper": 2.0}},
        {"per_motor_thresholds": {"gripper": -0.5}},
        {"speed_threshold": -1},
    ],
)
def test_torque_feedback_config_validation(config):
    with pytest.raises(ValueError) as theirs:
        LrTorqueFeedbackConfig(**config)
    with pytest.raises(ValueError) as ours:
        TorqueFeedbackConfig(**config)
    assert str(ours.value) == str(theirs.value)


# --- the keyboard ---


class FakeKey:
    def __init__(self, name):
        self.name = name


class FakeKeyCode:
    def __init__(self, char):
        self.char = char


class FakeListener:
    """pynput.keyboard.Listener: start/stop/is_alive, and the callbacks for the test to call."""

    def __init__(self, on_press=None, on_release=None):
        self.on_press, self.on_release = on_press, on_release
        self.alive = False

    def start(self):
        self.alive = True

    def stop(self):
        self.alive = False

    def is_alive(self):
        return self.alive


def fake_pynput_keyboard():
    return types.SimpleNamespace(
        Listener=FakeListener, Key=types.SimpleNamespace(esc=FakeKey("esc"), shift=FakeKey("shift"))
    )


@pytest.fixture
def keyboards(monkeypatch, calibration_root):
    """LeRobot's KeyboardTeleop and our KeyboardListener, both on one fake pynput.keyboard."""
    fake = fake_pynput_keyboard()
    monkeypatch.setattr(lr_keyboard_module, "keyboard", fake)
    monkeypatch.setattr(lr_keyboard_module, "PYNPUT_AVAILABLE", True)
    monkeypatch.setattr(lr_keyboard_module, "require_package", lambda *a, **k: None)
    monkeypatch.setattr(keyboard_input, "_import_pynput_keyboard", lambda: fake)
    lr = lr_keyboard_module.KeyboardTeleop(
        lr_keyboard_module.KeyboardTeleopConfig(id="leader_keyboard_client")
    )
    return fake, lr, KeyboardListener(id="leader_keyboard_client")


def test_keyboard_reports_the_same_keys(keyboards):
    fake, lr, ours = keyboards
    w, a, b, shift = FakeKeyCode("w"), FakeKeyCode("a"), FakeKeyCode("b"), fake.Key.shift
    events = [
        [],
        [("press", w)],
        [("press", a), ("press", shift)],
        [("press", w)],  # auto-repeat
        [("release", w), ("press", b)],
        [("release", b), ("press", b), ("release", b)],  # within one tick: the last event wins
        [("release", shift), ("release", a)],
        [("press", FakeKeyCode(None))],  # a key with char None (pynput's dead keys)
    ]
    results = {}
    for name, kb in (("lerobot", lr), ("ours", ours)):
        out = [outcome(lambda kb=kb: kb.is_connected), outcome(kb.get_action)]
        kb.connect()
        out.append(outcome(lambda kb=kb: kb.is_connected))
        for tick in events:
            for kind, key in tick:
                (kb.listener.on_press if kind == "press" else kb.listener.on_release)(key)
            out.append(outcome(kb.get_action))
        out.append(outcome(kb.connect))
        out.append(outcome(kb.disconnect))
        out.append(outcome(lambda kb=kb: kb.is_connected))
        out.append(outcome(kb.get_action))
        results[name] = out
    assert results["ours"] == results["lerobot"]
    assert results["ours"][4] == {"w": None}


def test_keyboard_esc_disconnects(keyboards):
    fake, lr, ours = keyboards
    results = {}
    for name, kb in (("lerobot", lr), ("ours", ours)):
        kb.connect()
        kb.listener.on_press(FakeKeyCode("w"))
        kb.listener.on_release(fake.Key.esc)
        results[name] = [
            outcome(lambda kb=kb: kb.is_connected),
            outcome(kb.get_action),
            outcome(kb.disconnect),
        ]
    assert results["ours"] == results["lerobot"]
    assert results["ours"][0] is False


def test_keyboard_without_pynput_does_not_connect(monkeypatch):
    """No pynput (or Linux without DISPLAY): connect starts no listener, as LeRobot's; the client
    then stops with its "needs a graphical session" error."""
    monkeypatch.setattr(keyboard_input, "_import_pynput_keyboard", lambda: None)
    kb = KeyboardListener()
    kb.connect()
    assert kb.listener is None and not kb.is_connected


def test_keyboard_import_guard_skips_pynput_without_display(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setitem(sys.modules, "pynput", None)  # importing it would fail anyway
    assert keyboard_input._import_pynput_keyboard() is None
