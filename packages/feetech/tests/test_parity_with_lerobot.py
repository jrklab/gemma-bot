"""Parity of gemma_bot.feetech with LeRobot's motor bus (the fork's, still installed): both buses
run the same calls on the same scripted servos (feetech_fakes), and must send the same packets
(every ping, read, write, sync read and sync write: id, address, length, data) and return the same
values (or raise the same errors, the class name aside). Also: sign-magnitude, the normalisation on
a grid of values, the register tables, and the calibration files (same path, same bytes).

The whole module skips without LeRobot: it goes with LeRobot (phase 5 of the plan to drop it).
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("lerobot")

import lerobot.motors.feetech.feetech as lr_feetech_module  # noqa: E402
import lerobot.motors.motors_bus as lr_bus_module  # noqa: E402
from feetech_fakes import COMM_RX_TIMEOUT, COMM_TX_FAIL, FakeServos, make_bus  # noqa: E402
from lerobot.motors import (  # noqa: E402
    Motor as LrMotor,
    MotorCalibration as LrCalibration,
    MotorNormMode as LrNorm,
)
from lerobot.motors.encoding_utils import (  # noqa: E402
    decode_sign_magnitude as lr_decode,
    encode_sign_magnitude as lr_encode,
)
from lerobot.motors.feetech import (  # noqa: E402
    FeetechMotorsBus as LrBus,
    OperatingMode as LrOperatingMode,
    tables as lr_tables,
)
from lerobot.robots.robot import Robot as LrRobot  # noqa: E402

import gemma_bot.feetech.bus as our_bus_module  # noqa: E402
from gemma_bot.feetech import (  # noqa: E402
    FeetechBus,
    Motor,
    MotorCalibration,
    MotorNormMode,
    OperatingMode,
    calibration_store,
    tables,
)
from gemma_bot.feetech.encoding import decode_sign_magnitude, encode_sign_magnitude  # noqa: E402

LEROBOT = SimpleNamespace(
    name="lerobot", Bus=LrBus, Motor=LrMotor, Calibration=LrCalibration, Norm=LrNorm, module=lr_bus_module
)
OURS = SimpleNamespace(
    name="ours", Bus=FeetechBus, Motor=Motor, Calibration=MotorCalibration, Norm=MotorNormMode, module=our_bus_module
)

# LeKiwi's motors (lekiwi.py), norm modes by name.
LEKIWI = [
    ("arm_shoulder_pan", 1, "RANGE_M100_100"),
    ("arm_shoulder_lift", 2, "RANGE_M100_100"),
    ("arm_elbow_flex", 3, "RANGE_M100_100"),
    ("arm_wrist_flex", 4, "RANGE_M100_100"),
    ("arm_wrist_roll", 5, "RANGE_M100_100"),
    ("arm_gripper", 6, "RANGE_0_100"),
    ("base_left_wheel", 7, "RANGE_M100_100"),
    ("base_back_wheel", 8, "RANGE_M100_100"),
    ("base_right_wheel", 9, "RANGE_M100_100"),
]
DEGREES_ARM = [(n, i, "DEGREES" if i <= 5 else m) for n, i, m in LEKIWI[:6]]
# The desk arm's file (Nov), one drive_mode 1 and a negative offset added for coverage; the wheels
# as LeKiwi's calibrate writes them.
CALIBRATION = {
    "arm_shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1727, "range_min": 795, "range_max": 3299},
    "arm_shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 1552, "range_min": 857, "range_max": 3099},
    "arm_elbow_flex": {"id": 3, "drive_mode": 1, "homing_offset": 943, "range_min": 946, "range_max": 3150},
    "arm_wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": -2047, "range_min": 850, "range_max": 3200},
    "arm_wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 2047, "range_min": 0, "range_max": 4095},
    "arm_gripper": {"id": 6, "drive_mode": 0, "homing_offset": -1001, "range_min": 2030, "range_max": 3501},
    "base_left_wheel": {"id": 7, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
    "base_back_wheel": {"id": 8, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
    "base_right_wheel": {"id": 9, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
}


def plain(x):
    """A value both implementations' results compare by: dataclasses and enums by content, numbers
    with their type (an int where LeRobot gives an int)."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"<dataclass>": type(x).__name__, **{k: plain(v) for k, v in dataclasses.asdict(x).items()}}
    if isinstance(x, Enum):
        return ("<enum>", type(x).__name__, x.value)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return (type(x).__name__, x)
    return repr(x)


def failure(e: BaseException):
    return ("raise", type(e).__name__, str(e).replace("FeetechBus", "FeetechMotorsBus"))


class Recorder:
    def __init__(self):
        self.results = []

    def __call__(self, fn, *args, **kwargs):
        try:
            out = fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - the failure itself is what's compared
            self.results.append(failure(e))
            return None
        self.results.append(plain(out))
        return out


def build(impl, motors=LEKIWI, calibration=CALIBRATION, servos_ids=None, setup=None, connect=False, **servo_kwargs):
    ids = servos_ids if servos_ids is not None else [i for _, i, _ in motors]
    servos = FakeServos(ids, **servo_kwargs)
    if setup:
        setup(servos)
    bus_motors = {n: impl.Motor(i, "sts3215", impl.Norm[m]) for n, i, m in motors}
    cal = {n: impl.Calibration(**c) for n, c in calibration.items() if n in bus_motors} if calibration else None
    bus = make_bus(impl.Bus, servos, bus_motors, cal)
    if connect:
        bus.connect(handshake=False)
        servos.log.clear()
    return bus, servos


def parity(scenario, **build_kwargs):
    """Runs scenario(bus, impl, rec, servos) on each implementation; asserts the same packets and
    results, and returns them for scenario-specific checks."""
    runs = {}
    for impl in (LEROBOT, OURS):
        bus, servos = build(impl, **build_kwargs)
        rec = Recorder()
        scenario(bus, impl, rec, servos)
        runs[impl.name] = (servos.log, rec.results)
    lr_log, lr_results = runs["lerobot"]
    our_log, our_results = runs["ours"]
    assert our_log == lr_log
    assert our_results == lr_results
    return lr_log, lr_results


def set_reg(servos, ids, addr, length, value):
    for id_ in ids:
        servos.set(id_, addr, length, value)


# --- connecting ---


def test_connect_with_handshake_and_set_timeout():
    def scenario(bus, impl, rec, servos):
        rec(lambda: bus.is_connected)
        rec(bus.connect)
        rec(lambda: bus.is_connected)
        rec(bus.connect)  # already connected

    log, results = parity(scenario)
    assert ("ping", 9) in log and ("setPacketTimeoutMillis", 1000) in log
    assert results[-1][1] == "DeviceAlreadyConnectedError"


@pytest.mark.parametrize(
    "case",
    ["missing motor", "wrong model", "mixed firmware", "port won't open", "no handshake"],
)
def test_connect_failures(case):
    kwargs = {}
    if case == "missing motor":
        kwargs["servos_ids"] = [1, 2, 3, 4, 6, 7, 8, 9]

    def setup(servos):
        if case == "wrong model":
            servos.set(4, 3, 2, 2825)
        elif case == "mixed firmware":
            servos.set(8, 1, 1, 11)
        elif case == "port won't open":
            servos.open_ok = False

    def scenario(bus, impl, rec, servos):
        rec(bus.connect, handshake=case != "no handshake")
        rec(lambda: bus.is_connected)

    parity(scenario, setup=setup, **kwargs)


def test_calls_before_connect_raise():
    def scenario(bus, impl, rec, servos):
        rec(bus.read, "Present_Position", "arm_gripper")
        rec(bus.write, "Goal_Position", "arm_gripper", 10)
        rec(bus.sync_read, "Present_Position")
        rec(bus.sync_write, "Goal_Position", 0)
        rec(bus.disconnect)
        rec(lambda: bus.is_calibrated)

    _, results = parity(scenario)
    assert all(r[1] == "DeviceNotConnectedError" for r in results)


def test_construction_checks_and_repr():
    for impl in (LEROBOT, OURS):
        with pytest.raises(ValueError, match="same id"):
            build(impl, motors=[("a", 1, "RANGE_0_100"), ("b", 1, "RANGE_0_100")], calibration=None)
        with pytest.raises(KeyError):
            make_bus(impl.Bus, FakeServos([1]), {"a": impl.Motor(1, "nope", impl.Norm.RANGE_0_100)})
        with pytest.raises(RuntimeError, match="incompatible protocol"):
            make_bus(impl.Bus, FakeServos([1]), {"a": impl.Motor(1, "sts3215", impl.Norm.RANGE_0_100)}, protocol_version=1)
    lr, _ = build(LEROBOT)
    ours, _ = build(OURS)
    assert repr(ours).replace("FeetechBus", "FeetechMotorsBus") == repr(lr)
    assert len(ours) == len(lr) == 9 and ours.ids == lr.ids and ours.models == lr.models


def test_disconnect():
    def scenario(bus, impl, rec, servos):
        rec(bus.disconnect, disable_torque=False)
        rec(lambda: bus.is_connected)
        rec(bus.connect, handshake=False)
        bus.port_handler.is_using = True
        rec(bus.disconnect)  # torque off on every motor, 5 retries, after clearing the port
        rec(lambda: (bus.is_connected, bus.port_handler.is_using))

    def setup(servos):
        servos.failures = {("write", 9, 55): [(COMM_TX_FAIL, 0)] * 3, ("write", 2, 40): [(COMM_RX_TIMEOUT, 0)] * 5}

    parity(scenario, setup=setup, connect=True)


# --- single reads and writes ---

REGISTERS = ["Present_Position", "Goal_Position", "Present_Load", "Present_Velocity", "Homing_Offset",
             "Min_Position_Limit", "Max_Torque_Limit", "Present_Temperature", "Torque_Limit", "Phase"]


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("register", REGISTERS)
def test_read(register, normalize):
    raws = [0, 1, 795, 2047, 2048, 3299, 4095, 0x400 | 300, 0x800 | 2047, 0x8000 | 5, 0xFFFF]
    addr, length = tables.STS_SMS_SERIES_CONTROL_TABLE[register]

    def scenario(bus, impl, rec, servos):
        for raw in raws:
            for name, id_, _ in LEKIWI:
                servos.set(id_, addr, length, raw & ((1 << (8 * length)) - 1))
                rec(bus.read, register, name, normalize=normalize)

    parity(scenario, connect=True)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("register", ["Goal_Position", "Goal_Velocity", "Homing_Offset", "Torque_Limit",
                                      "Operating_Mode", "P_Coefficient", "Min_Position_Limit", "Lock"])
def test_write(register, normalize):
    values = [0, 1, -1, 16, 50.7, -50.7, 99.99, 100, 150, -150, 255, 256, 2047, -2047, 2048, 4095, 32767,
              -32767, 32768, 65535, 65536, OperatingMode.VELOCITY.value]

    def scenario(bus, impl, rec, servos):
        for v in values:
            for name, _, _ in LEKIWI:
                rec(bus.write, register, name, v, normalize=normalize)

    parity(scenario, connect=True)


def test_degrees_mode():
    def scenario(bus, impl, rec, servos):
        for raw in (0, 795, 2047, 3299, 4095):
            set_reg(servos, range(1, 7), 56, 2, raw)
            rec(bus.sync_read, "Present_Position")
        for deg in (-200.0, -90.0, -0.3, 0, 12.34, 90, 179.9):
            rec(bus.sync_write, "Goal_Position", {n: deg for n, _, _ in DEGREES_ARM[:5]})
            rec(bus.write, "Goal_Position", "arm_gripper", abs(deg) / 2)

    parity(scenario, motors=DEGREES_ARM, connect=True)


# --- sync reads and writes ---


def test_sync_read():
    def scenario(bus, impl, rec, servos):
        for i, (_, id_, _) in enumerate(LEKIWI):
            servos.set(id_, 56, 2, [10, 900, 2047, 0x8000 | 3, 3299, 2500, 4095, 1, 0][i])
            servos.set(id_, 58, 2, [0, 5, 0x8000 | 7, 100, 0x8000 | 4500, 0, 4500, 0x8000 | 4500, 3][i])
            servos.set(id_, 60, 2, [0, 1023, 0x400 | 1023, 500, 0x400 | 1, 45, 0, 0, 0][i])
            servos.set(id_, 63, 1, 25 + i)
        arm = [n for n, _, _ in LEKIWI[:6]]
        wheels = [n for n, _, _ in LEKIWI[6:]]
        rec(bus.sync_read, "Present_Position", arm)
        rec(bus.sync_read, "Present_Position", arm, normalize=False)
        rec(bus.sync_read, "Present_Position")
        rec(bus.sync_read, "Present_Load", arm)
        rec(bus.sync_read, "Present_Velocity", wheels)
        rec(bus.sync_read, "Present_Velocity", 8)
        rec(bus.sync_read, "Present_Temperature", ["arm_gripper"])
        rec(bus.sync_read, "Present_Position", [1, "arm_gripper"])
        rec(bus.sync_read, "Present_Position", "arm_gripper", normalize=False)

    parity(scenario, connect=True)


def test_sync_write():
    def scenario(bus, impl, rec, servos):
        arm = [n for n, _, _ in LEKIWI[:6]]
        rec(bus.sync_write, "Goal_Position", dict(zip(arm, [-100, -33.3, 0, 12.5, 99.9, 42.0], strict=True)))
        rec(bus.sync_write, "Goal_Position", dict(zip(arm, [0, 1000, 2047, 3000, 4095, 1], strict=True)), normalize=False)
        rec(bus.sync_write, "Goal_Velocity", {"base_left_wheel": -4500, "base_back_wheel": 0, "base_right_wheel": 4500})
        rec(bus.sync_write, "Goal_Velocity", dict.fromkeys(["base_left_wheel", "base_back_wheel", "base_right_wheel"], 0), num_retry=5)
        rec(bus.sync_write, "Goal_Velocity", 32768)  # magnitude over 15 bits
        rec(bus.sync_write, "Goal_Position", 10.0)  # one value for every motor
        rec(bus.sync_write, "Torque_Limit", {"arm_gripper": 500.9})
        rec(bus.sync_write, "Goal_Position", [1, 2])  # neither a value nor a dict

    parity(scenario, connect=True)


def test_retries_and_errors():
    def setup(servos):
        servos.failures = {
            ("read", 1, 56): [(COMM_RX_TIMEOUT, 0)] * 2,
            ("read", 2, 56): [(COMM_RX_TIMEOUT, 0)] * 9,
            ("read", 3, 56): [(0, 0x20)],  # a status error (overload)
            ("write", 4, 42): [(COMM_TX_FAIL, 0)] * 3,
            ("write", 5, 42): [(0, 0x08)],
            ("sync_read", None, 60): [(COMM_RX_TIMEOUT,)] * 3,
            ("sync_write", None, 46): [(COMM_TX_FAIL,)] * 2,
            ("ping", 6, None): [(COMM_RX_TIMEOUT, 0)],
        }

    def scenario(bus, impl, rec, servos):
        rec(bus.read, "Present_Position", "arm_shoulder_pan", normalize=False, num_retry=2)
        rec(bus.read, "Present_Position", "arm_shoulder_lift", num_retry=3)
        rec(bus.read, "Present_Position", "arm_elbow_flex")
        rec(bus.write, "Goal_Position", "arm_wrist_flex", 2000, normalize=False, num_retry=2)
        rec(bus.write, "Goal_Position", "arm_wrist_flex", 2000, normalize=False, num_retry=5)
        rec(bus.write, "Goal_Position", "arm_wrist_roll", 0.0)
        rec(bus.sync_read, "Present_Load", num_retry=1)
        rec(bus.sync_read, "Present_Load", num_retry=5)
        rec(bus.sync_write, "Goal_Velocity", {"base_left_wheel": 10}, num_retry=1)
        rec(bus.sync_write, "Goal_Velocity", {"base_left_wheel": 10}, num_retry=1)
        rec(bus.ping, "arm_gripper")
        rec(bus.ping, "arm_gripper", raise_on_error=True)
        rec(bus.ping, 42, raise_on_error=True)

    parity(scenario, setup=setup, connect=True)


# --- torque ---


def test_torque():
    def scenario(bus, impl, rec, servos):
        rec(bus.disable_torque)
        rec(bus.enable_torque)
        rec(bus.disable_torque, ["arm_shoulder_pan", "arm_gripper"], num_retry=2)
        rec(bus.enable_torque, "arm_gripper", num_retry=1)
        rec(bus.enable_torque, 7)
        rec(bus.disable_torque, [8, "base_right_wheel"])

        def ctx():
            with bus.torque_disabled(["arm_wrist_roll"]):
                bus.write("Homing_Offset", "arm_wrist_roll", -12)

        rec(ctx)

    def setup(servos):
        servos.failures = {
            ("write", 1, 55): [(COMM_TX_FAIL, 0)] * 2,
            ("write", 6, 55): [(COMM_TX_FAIL, 0)] * 4,  # the disable gives up after 3; the enable retries the 4th
            ("write", 7, 40): [(COMM_TX_FAIL, 0)],
        }

    parity(scenario, setup=setup, connect=True)


# --- calibration ---


def test_write_and_read_calibration_and_is_calibrated():
    def scenario(bus, impl, rec, servos):
        rec(lambda: bus.is_calibrated)  # fresh servos: no
        cal = {n: impl.Calibration(**c) for n, c in CALIBRATION.items()}
        rec(bus.write_calibration, cal)
        rec(lambda: bus.calibration is cal)
        rec(bus.read_calibration)
        rec(lambda: bus.is_calibrated)
        servos.set(3, 11, 2, 3151)  # one range limit off
        rec(lambda: bus.is_calibrated)
        rec(bus.write_calibration, {"arm_elbow_flex": cal["arm_elbow_flex"]}, cache=False)
        rec(lambda: bus.is_calibrated)
        servos.set(4, 31, 2, 0x800 | 2046)  # one homing offset off
        rec(lambda: bus.is_calibrated)
        rec(bus.write_calibration, {"arm_wrist_flex": cal["arm_wrist_flex"]}, cache=False)
        bus.calibration = {n: c for n, c in cal.items() if n != "arm_gripper"}  # robot_bridge assigns it
        rec(lambda: bus.is_calibrated)
        rec(bus.write_calibration, {"arm_gripper": impl.Calibration(6, 0, 2048, 0, 4095)})  # magnitude over 11 bits

    parity(scenario, connect=True)


def test_configure_motors():
    def setup(servos):
        servos.set(2, 18, 1, 0x1C)
        servos.set(5, 18, 1, 0x10)
        servos.set(7, 18, 1, 0x0C)

    def scenario(bus, impl, rec, servos):
        rec(bus.configure_motors)
        rec(bus.configure_motors, return_delay_time=5, maximum_acceleration=100, acceleration=50)

    parity(scenario, setup=setup, connect=True)


def test_set_half_turn_homings_and_reset_calibration():
    def scenario(bus, impl, rec, servos):
        for i, id_ in enumerate(range(1, 10)):
            servos.set(id_, 56, 2, [0, 1, 2047, 2048, 4095, 1000, 3000, 2046, 77][i])
        rec(bus.set_half_turn_homings, ["arm_shoulder_pan", "arm_elbow_flex"])
        rec(lambda: bus.calibration)
        rec(bus.set_half_turn_homings)  # 4095 - 2047 = 2048: over 11 bits
        rec(bus.set_half_turn_homings, [6, 7])
        rec(bus.reset_calibration, "arm_gripper")

    parity(scenario, connect=True)


def test_record_ranges_of_motion(monkeypatch, capsys):
    sweep = [[2000, 2100, 1900, 2500, 1200, 2047], [2000, 2000, 2000, 2000, 2000, 2000]]

    def scenario(bus, impl, rec, servos):
        reads = {"n": 0}

        def on_sync_read(s, addr):
            n = reads["n"]
            reads["n"] += 1
            for id_ in (1, 2, 3):
                s.set(id_, 56, 2, sweep[0][n % 6] + 10 * id_)
            s.set(4, 56, 2, 1500)  # never moves

        servos.on_sync_read = on_sync_read
        presses = iter([False, False, False, False, True, False, False, True])
        monkeypatch.setattr(impl.module, "enter_pressed", lambda: next(presses))
        rec(bus.record_ranges_of_motion, ["arm_shoulder_pan", "arm_shoulder_lift", 3])
        rec(bus.record_ranges_of_motion, ["arm_elbow_flex", "arm_wrist_flex"], display_values=False)
        rec(lambda: capsys.readouterr().out)

    parity(scenario, connect=True)


def test_setup_motor():
    def setup(servos):
        servos.mem[1] = servos.mem.pop(9)
        servos.baud[1] = servos.baud.pop(9)
        servos.baud[1] = 57_600

    def scenario(bus, impl, rec, servos):
        rec(bus.setup_motor, "base_right_wheel")  # scans the baud rates, then sets id 9 at 1 Mbps
        rec(lambda: (sorted(servos.mem), servos.baud, bus.get_baudrate()))
        rec(bus.setup_motor, "base_right_wheel", initial_baudrate=1_000_000)
        rec(bus.setup_motor, "base_right_wheel", initial_baudrate=1_000_000, initial_id=9)
        rec(bus.setup_motor, "arm_gripper", initial_baudrate=500_000)  # nobody there
        rec(bus.broadcast_ping)

    parity(scenario, setup=setup, servos_ids=[9])


# --- normalisation, sign-magnitude, tables ---


@pytest.mark.parametrize("motors", [LEKIWI, DEGREES_ARM], ids=["range", "degrees"])
def test_normalisation_grid(motors):
    raws = [-5, 0, 1, 794, 795, 796, 946, 1200, 2047, 2048, 3099, 3150, 3299, 3300, 4095, 4096]
    norms = [-150.0, -100.0, -99.5, -50, -0.001, 0, 0.001, 33.3333, 50, 99.5, 100, 100.0001, 150]

    def scenario(bus, impl, rec, servos):
        ids = [i for _, i, _ in motors]
        for raw in raws:
            rec(bus._normalize, dict.fromkeys(ids, raw))
        for norm in norms:
            rec(bus._unnormalize, dict.fromkeys(ids, norm))
        bus.calibration = {**bus.calibration, motors[0][0]: impl.Calibration(1, 0, 0, 100, 100)}
        rec(bus._normalize, {1: 100})
        rec(bus._unnormalize, {1: 0.0})
        bus.calibration = {}
        rec(bus._normalize, {1: 100})
        rec(bus._unnormalize, {1: 0.0})

    parity(scenario, motors=motors)


def test_sign_magnitude():
    for bit in (10, 11, 15):
        top = (1 << bit) - 1
        for v in (-top, -top + 1, -1, 0, 1, top - 1, top):
            assert encode_sign_magnitude(v, bit) == lr_encode(v, bit)
        for bad in (top + 1, -top - 1, 1 << 16):
            with pytest.raises(ValueError) as ours:
                encode_sign_magnitude(bad, bit)
            with pytest.raises(ValueError) as theirs:
                lr_encode(bad, bit)
            assert str(ours.value) == str(theirs.value)
        assert all(decode_sign_magnitude(r, bit) == lr_decode(r, bit) for r in range(1 << 16))
    assert encode_sign_magnitude(-2047, 11) == 0xFFF and encode_sign_magnitude(2047, 11) == 0x7FF


def test_tables_match_lerobot():
    lr = lr_tables
    assert tables.STS_SMS_SERIES_CONTROL_TABLE == lr.STS_SMS_SERIES_CONTROL_TABLE
    assert tables.STS_SMS_SERIES_ENCODINGS_TABLE == lr.STS_SMS_SERIES_ENCODINGS_TABLE
    assert tables.STS_SMS_SERIES_BAUDRATE_TABLE == lr.STS_SMS_SERIES_BAUDRATE_TABLE
    for ours, theirs in [
        (tables.MODEL_CONTROL_TABLE, lr.MODEL_CONTROL_TABLE),
        (tables.MODEL_RESOLUTION, lr.MODEL_RESOLUTION),
        (tables.MODEL_BAUDRATE_TABLE, lr.MODEL_BAUDRATE_TABLE),
        (tables.MODEL_ENCODING_TABLE, lr.MODEL_ENCODING_TABLE),
        (tables.MODEL_NUMBER_TABLE, lr.MODEL_NUMBER_TABLE),
        (tables.MODEL_PROTOCOL, lr.MODEL_PROTOCOL),
    ]:
        assert {k: theirs[k] for k in ours} == ours  # LeRobot's, less the SCS series
    assert [m.value for m in OperatingMode] == [m.value for m in LrOperatingMode]
    assert [(m.name, m.value) for m in MotorNormMode] == [(m.name, m.value) for m in LrNorm]
    assert [f.name for f in dataclasses.fields(MotorCalibration)] == [f.name for f in dataclasses.fields(LrCalibration)]
    assert [f.name for f in dataclasses.fields(Motor)] == [f.name for f in dataclasses.fields(LrMotor)]
    for attr in ("DEFAULT_BAUDRATE", "DEFAULT_TIMEOUT_MS", "NORMALIZED_DATA", "DEFAULT_PROTOCOL_VERSION"):
        assert getattr(our_bus_module, attr) == getattr(lr_feetech_module, attr)


# --- the calibration files ---


def _lerobot_save(calibration, path):
    LrRobot._save_calibration(SimpleNamespace(calibration=calibration, calibration_fpath=path), path)


def _lerobot_load(path):
    holder = SimpleNamespace(calibration_fpath=path)
    LrRobot._load_calibration(holder, path)
    return holder.calibration


def _existing_calibration_files():
    root = Path(os.getenv("HF_LEROBOT_CALIBRATION", Path.home() / ".cache/huggingface/lerobot/calibration"))
    return sorted(root.glob("*/*/*.json")) if root.is_dir() else []


def test_calibration_json_byte_identical(tmp_path):
    cal = {n: MotorCalibration(**c) for n, c in CALIBRATION.items()}
    ours, theirs = tmp_path / "ours" / "kiwi.json", tmp_path / "theirs.json"
    calibration_store.save_calibration(cal, ours)
    _lerobot_save({n: LrCalibration(**c) for n, c in CALIBRATION.items()}, theirs)
    assert ours.read_bytes() == theirs.read_bytes()
    loaded = calibration_store.load_calibration(theirs)
    assert loaded == cal and list(loaded) == list(cal)
    assert {n: dataclasses.asdict(c) for n, c in _lerobot_load(ours).items()} == CALIBRATION
    # Re-saved, a loaded file is the same bytes.
    calibration_store.save_calibration(loaded, tmp_path / "again.json")
    assert (tmp_path / "again.json").read_bytes() == theirs.read_bytes()


@pytest.mark.parametrize("path", _existing_calibration_files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_existing_calibration_files_round_trip(path, tmp_path):
    """The calibration files on this computer (read only): loaded alike, re-saved to the same bytes."""
    try:
        theirs = _lerobot_load(path)
    except Exception as e:  # noqa: BLE001 - LeRobot can't read it either: then neither must we
        with pytest.raises(Exception):  # noqa: B017
            calibration_store.load_calibration(path)
        pytest.skip(f"LeRobot can't load it: {e}")
    ours = calibration_store.load_calibration(path)
    assert {n: dataclasses.asdict(c) for n, c in ours.items()} == {n: dataclasses.asdict(c) for n, c in theirs.items()}
    _lerobot_save(theirs, tmp_path / "theirs.json")
    assert calibration_store.calibration_json(ours).encode() == (tmp_path / "theirs.json").read_bytes()


@pytest.mark.parametrize(
    "env",
    [
        {"HF_LEROBOT_CALIBRATION": "{tmp}/cal"},
        {"HF_LEROBOT_HOME": "{tmp}/lrhome"},
        {"HF_HOME": "{tmp}/hf"},
        {"XDG_CACHE_HOME": "{tmp}/xdg"},
        {},
    ],
    ids=["calibration", "lerobot-home", "hf-home", "xdg", "default"],
)
def test_calibration_path_matches_lerobot(env, tmp_path, monkeypatch):
    """LeRobot reads its environment at import, so its paths come from a fresh interpreter."""
    for var in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value.format(tmp=tmp_path))
    code = (
        "from lerobot.utils.constants import HF_LEROBOT_CALIBRATION as C, ROBOTS, TELEOPERATORS;"
        "print(C / ROBOTS / 'lekiwi' / 'kiwi_sn_0.json'); print(C / TELEOPERATORS / 'so_leader' / 'l1.json')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert str(calibration_store.calibration_path("lekiwi", "kiwi_sn_0")) == out[0]
    assert str(calibration_store.calibration_path("so_leader", "l1", kind=calibration_store.TELEOPERATORS)) == out[1]


def test_calibration_json_is_draccus_dump():
    """The text matches draccus.dump with LeRobot's settings (as Robot._save_calibration)."""
    import io

    import draccus

    cal = {n: LrCalibration(**c) for n, c in CALIBRATION.items()}
    buf = io.StringIO()
    with draccus.config_type("json"):
        draccus.dump(cal, buf, indent=4)
    ours = calibration_store.calibration_json({n: MotorCalibration(**c) for n, c in CALIBRATION.items()})
    assert ours == buf.getvalue()
    assert json.loads(ours) == CALIBRATION
