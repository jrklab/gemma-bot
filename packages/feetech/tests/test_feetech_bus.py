"""gemma_bot.feetech on its own (no LeRobot): the packets for known values worked out by hand from
the STS3215 register map, the connection checks, a transport-only subclass (as the sim's bus),
the packet-timeout patch, and the calibration files' path and format."""

from __future__ import annotations

import dataclasses
import json

import pytest
from feetech_fakes import FakeServos, make_bus

from gemma_bot.feetech import (
    DeviceAlreadyConnectedError,
    DeviceNotConnectedError,
    FeetechBus,
    FeetechMotorsBus,
    Motor,
    MotorCalibration,
    MotorNormMode,
    calibration_store,
    tables,
)
from gemma_bot.feetech.encoding import decode_sign_magnitude, encode_sign_magnitude

ARM = {
    "pan": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
    "wheel": Motor(7, "sts3215", MotorNormMode.RANGE_M100_100),
}
CAL = {
    "pan": MotorCalibration(1, 0, -5, 1000, 3000),
    "gripper": MotorCalibration(6, 0, 300, 2000, 3000),
    "wheel": MotorCalibration(7, 0, 0, 0, 4095),
}


def connected(calibration=CAL, **kwargs):
    servos = FakeServos([1, 6, 7], **kwargs)
    bus = make_bus(FeetechBus, servos, dict(ARM), calibration)
    bus.connect(handshake=False)
    servos.log.clear()
    return bus, servos


def test_alias_and_tables():
    assert FeetechMotorsBus is FeetechBus
    assert tables.STS_SMS_SERIES_CONTROL_TABLE["Present_Position"] == (56, 2)
    assert tables.STS_SMS_SERIES_CONTROL_TABLE["Homing_Offset"] == (31, 2)
    assert tables.STS_SMS_SERIES_ENCODINGS_TABLE == {
        "Present_Load": 10, "Homing_Offset": 11, "Goal_Position": 15, "Goal_Velocity": 15,
        "Goal_Speed": 15, "Present_Position": 15, "Present_Velocity": 15, "Present_Speed": 15,
    }
    assert tables.MODEL_NUMBER_TABLE["sts3215"] == 777 and tables.MODEL_RESOLUTION["sts3215"] == 4096


def test_sign_magnitude():
    assert encode_sign_magnitude(-2047, 11) == 0x800 | 2047
    assert encode_sign_magnitude(2047, 11) == 2047
    assert decode_sign_magnitude(0x400 | 300, 10) == -300
    assert decode_sign_magnitude(0x8000, 15) == 0  # "minus zero"
    with pytest.raises(ValueError, match="Magnitude 2048 exceeds 2047"):
        encode_sign_magnitude(-2048, 11)
    for v in range(-1023, 1024):
        assert decode_sign_magnitude(encode_sign_magnitude(v, 10), 10) == v


def test_connect_handshake_packets():
    servos = FakeServos([1, 6, 7])
    bus = make_bus(FeetechBus, servos, dict(ARM), CAL)
    bus.connect()
    assert servos.log == [
        ("openPort",),
        ("ping", 1), ("ping", 6), ("ping", 7),
        ("read", 1, 0, 1), ("read", 1, 1, 1), ("read", 6, 0, 1), ("read", 6, 1, 1), ("read", 7, 0, 1), ("read", 7, 1, 1),
        ("setPacketTimeoutMillis", 1000),
    ]
    with pytest.raises(DeviceAlreadyConnectedError):
        bus.connect()


def test_handshake_failures():
    bus = make_bus(FeetechBus, FakeServos([1, 7]), dict(ARM), CAL)
    with pytest.raises(RuntimeError, match=r"Missing motor IDs:\n  - 6 \(expected model: 777\)"):
        bus.connect()
    servos = FakeServos([1, 6, 7])
    servos.set(6, 1, 1, 9)
    with pytest.raises(RuntimeError, match="different firmware versions"):
        make_bus(FeetechBus, servos, dict(ARM), CAL).connect()
    servos = FakeServos([1, 6, 7])
    servos.open_ok = False
    with pytest.raises(ConnectionError, match="Could not connect on port '/dev/fake'"):
        make_bus(FeetechBus, servos, dict(ARM), CAL).connect()


def test_not_connected():
    bus = make_bus(FeetechBus, FakeServos([1, 6, 7]), dict(ARM), CAL)
    for call in (lambda: bus.read("Present_Position", "pan"), lambda: bus.sync_write("Goal_Position", 0), bus.disconnect):
        with pytest.raises(DeviceNotConnectedError, match="FeetechBus is not connected"):
            call()
    assert issubclass(DeviceNotConnectedError, ConnectionError)


def test_reads_decode_and_normalise():
    bus, servos = connected()
    servos.set(1, 56, 2, 0x8000 | 5)
    assert bus.read("Present_Position", "pan", normalize=False) == -5
    assert bus.read("Present_Position", "pan") == -100.0  # clamped to range_min
    servos.set(1, 56, 2, 2500)
    assert bus.read("Present_Position", "pan") == 50.0
    servos.set(6, 56, 2, 2250)
    assert bus.read("Present_Position", "gripper") == 25.0
    servos.set(6, 60, 2, 0x400 | 45)
    assert bus.read("Present_Load", "gripper") == -45
    servos.set(1, 31, 2, 0x800 | 5)
    assert bus.read("Homing_Offset", "pan") == -5  # never normalised
    assert servos.log[0] == ("read", 1, 56, 2)


def test_write_packets():
    bus, servos = connected()
    bus.write("Goal_Position", "pan", 0.0)  # mid-range: 2000 = 0x07D0
    bus.write("Goal_Position", "gripper", 100)  # 3000 = 0x0BB8
    bus.write("Homing_Offset", "pan", -5)  # bit 11: 0x0805
    bus.write("Torque_Limit", "gripper", 500, normalize=False)  # 0x01F4
    bus.write("Operating_Mode", "wheel", 1)
    assert servos.log == [
        ("write", 1, 42, 2, [0xD0, 0x07]),
        ("write", 6, 42, 2, [0xB8, 0x0B]),
        ("write", 1, 31, 2, [0x05, 0x08]),
        ("write", 6, 48, 2, [0xF4, 0x01]),
        ("write", 7, 33, 1, [1]),
    ]


def test_sync_read_and_write_packets():
    bus, servos = connected()
    servos.set(7, 58, 2, 0x8000 | 4500)
    assert bus.sync_read("Present_Velocity", ["wheel"]) == {"wheel": -4500}
    bus.sync_write("Goal_Velocity", {"wheel": -4500})
    bus.sync_write("Goal_Position", {"pan": -100, "gripper": 0})
    assert servos.log == [
        ("sync_read", 58, 2, [7]),
        ("sync_write", 46, 2, [(7, [0x94, 0x91])]),
        ("sync_write", 42, 2, [(1, [0xE8, 0x03]), (6, [0xD0, 0x07])]),
    ]


def test_torque_and_calibration():
    bus, servos = connected(calibration=None)
    assert not bus.is_calibrated
    servos.log.clear()
    bus.disable_torque(["pan"])
    assert servos.log == [("write", 1, 40, 1, [0]), ("write", 1, 55, 1, [0])]
    bus.write_calibration(CAL)
    assert bus.calibration is CAL and bus.read_calibration() == CAL and bus.is_calibrated
    bus.calibration = {**CAL, "pan": MotorCalibration(1, 0, -5, 1000, 3001)}
    assert not bus.is_calibrated


def test_disconnect_without_torque_off():
    bus, servos = connected()
    bus.disconnect(disable_torque=False)
    assert servos.log == [("closePort",)] and not bus.is_connected


class DictBus(FeetechBus):
    """A bus whose transfers answer from a dict, overriding only the transport, as the sim's bus
    (so101_sim/bus.py) does, with the same signatures."""

    def __init__(self, motors, calibration=None):
        super().__init__(port="dict", motors=motors, calibration=calibration)
        self.regs: dict[tuple[int, int], int] = {}
        self._open = False

    @property
    def is_connected(self) -> bool:
        return self._open

    def _connect(self, handshake: bool = True) -> None:
        self._open = True

    def set_timeout(self, *args, **kwargs) -> None:
        pass

    def disconnect(self, disable_torque: bool = True) -> None:
        if disable_torque:
            self.disable_torque()
        self._open = False

    def _read(self, address, length, motor_id, *, num_retry=0, raise_on_error=True, err_msg=""):
        return self.regs.get((motor_id, address), 0), 0, 0

    def _write(self, addr, length, motor_id, value, *, num_retry=0, raise_on_error=True, err_msg=""):
        self.regs[(motor_id, addr)] = int(value)
        return 0, 0

    def _sync_read(self, addr, length, motor_ids, *, num_retry=0, raise_on_error=True, err_msg=""):
        return {id_: self.regs.get((id_, addr), 0) for id_ in motor_ids}, 0

    def _sync_write(self, addr, length, ids_values, num_retry=0, raise_on_error=True, err_msg=""):
        for id_, value in ids_values.items():
            self.regs[(id_, addr)] = int(value)
        return 0


def test_transport_only_subclass():
    bus = DictBus(dict(ARM))
    bus.connect()
    bus.write_calibration(CAL)
    assert bus.regs[(1, 31)] == 0x805 and bus.is_calibrated
    bus.sync_write("Goal_Position", {"pan": 50.0})
    bus.regs[(1, 56)] = bus.regs[(1, 42)]
    assert bus.sync_read("Present_Position", ["pan"]) == {"pan": 50.0}
    bus.disconnect()
    assert bus.regs[(6, 40)] == 0 and not bus.is_connected


def test_packet_timeout_patch():
    """The SDK's setPacketTimeout is replaced (LeRobot's fix for the SDK's timeout bug)."""
    bus = FeetechBus("/dev/none", dict(ARM))  # the real SDK: the port isn't opened until connect
    ph = bus.port_handler
    ph.tx_time_per_byte = 0.01
    ph.setPacketTimeout(10)
    assert ph.packet_timeout == pytest.approx(0.01 * 10 + 0.01 * 3 + 50)


# --- the calibration files ---


def test_calibration_paths(monkeypatch, tmp_path):
    for var in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / ".cache/huggingface/lerobot/calibration"
    assert calibration_store.calibration_path("lekiwi", "kiwi_sn_0") == home / "robots/lekiwi/kiwi_sn_0.json"
    assert (
        calibration_store.calibration_path("so_leader", "l1", kind="teleoperators")
        == home / "teleoperators/so_leader/l1.json"
    )
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert calibration_store.calibration_root() == tmp_path / "hf/lerobot/calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "cal"))
    assert calibration_store.calibration_path("lekiwi", "k") == tmp_path / "cal/robots/lekiwi/k.json"
    assert calibration_store.calibration_path("lekiwi", "k", calibration_dir=tmp_path / "x") == tmp_path / "x/k.json"
    with pytest.raises(ValueError):
        calibration_store.calibration_path("lekiwi", "k", kind="robot")


def test_calibration_file_format(tmp_path):
    path = tmp_path / "robots/lekiwi/k.json"
    calibration_store.save_calibration(CAL, path)
    text = path.read_text()
    assert text.startswith('{\n    "pan": {\n        "id": 1,\n        "drive_mode": 0,\n        "homing_offset": -5,')
    assert text.endswith("    }\n}")  # no newline at the end, as LeRobot's files
    assert calibration_store.load_calibration(path) == CAL
    assert json.loads(text) == {m: dataclasses.asdict(c) for m, c in CAL.items()}
    path.write_text('{"pan": {"id": 1, "drive_mode": 0, "homing_offset": 0, "range_min": 0}}')
    with pytest.raises(TypeError):
        calibration_store.load_calibration(path)
