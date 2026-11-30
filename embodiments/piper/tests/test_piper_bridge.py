"""The PiPER's executor (LeKiwi's server on the PiPER's bridge), on a fake arm: what it describes,
that it holds where the arm is, its zero offsets both ways, its limits, and the depth frame."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from gemma_bot import protocol
from gemma_bot.executor import auto_control, server
from gemma_bot.models import arm_models
from gemma_bot.piper.bridge import PiperBridge
from gemma_bot.piper.io import JOINTS, Frame, Reading
from gemma_bot.piper.server import PIPER


class FakeArm:
    """A PiperIO that goes where it's sent at once."""

    def __init__(self, start=None):
        self.q = dict.fromkeys(JOINTS, 0.0) | dict(start or {})
        self.grip = 30.0
        self.sent: list[tuple[dict, float]] = []
        self.enabled = False

    def enable(self):
        self.enabled = True

    def read(self):
        return Reading(dict(self.q), self.grip, 0.0)

    def send(self, joints_deg, gripper_mm):
        self.sent.append((dict(joints_deg), gripper_mm))
        self.q, self.grip = dict(joints_deg), gripper_mm

    def close(self):
        pass


class FakeCamera:
    def __init__(self):
        depth = np.zeros((480, 848), np.uint16)
        depth[240, 424] = 321
        self.frame = Frame(np.zeros((480, 848, 3), np.uint8), depth, time.time())

    def latest(self):
        return self.frame

    def close(self):
        pass


@pytest.fixture
def piper_arm(monkeypatch):
    """auto_control on the PiPER's model, put back after (it is per process)."""
    for name in ("kin", "IK_ARM_JOINTS", "GRIPPER", "ARM_JOINTS", "JAW_TIP_OFFSET_M", "MAX_JOINT_SPEED"):
        monkeypatch.setattr(auto_control, name, getattr(auto_control, name))
    auto_control.use_arm(arm_models.PIPER)


@pytest.fixture
def client(monkeypatch, piper_arm):
    arm = FakeArm({"j2": 30.0, "j3": -40.0, "j5": 20.0})
    bridge = PiperBridge(arm, {"wrist": FakeCamera()}, {"j5": 2.72})
    bridge.start()
    monkeypatch.setattr(server, "bridge", bridge)
    monkeypatch.setattr(server, "EMBODIMENT", PIPER)
    yield TestClient(server.app), bridge, arm
    bridge.stop()


def test_read_only_it_serves_the_arm_and_camera_but_never_enables_sends_or_takes_commands(monkeypatch, piper_arm):
    arm = FakeArm({"j2": 30.0, "j3": -40.0, "j5": 20.0})
    bridge = PiperBridge(arm, {"wrist": FakeCamera()}, {"j5": 2.72}, read_only=True)
    bridge.start()
    monkeypatch.setattr(server, "bridge", bridge)
    monkeypatch.setattr(server, "EMBODIMENT", PIPER)
    c = TestClient(server.app)
    try:
        assert c.get(protocol.STATUS).json()["joints"]["arm_j5"] == pytest.approx(22.72)
        assert c.get(protocol.frame("wrist")).status_code == 200
        r = c.post(protocol.ENABLE)
        assert r.status_code == 409 and "read-only" in r.json()["reason"]
        r = c.post(protocol.CMD, json={"cmd": "joints", "joints": {"arm_j6": 10.0}})
        assert r.status_code == 409 and "not in auto mode" in r.json()["reason"]
        c.post(protocol.STOP)
        bridge.emergency_stop()
        time.sleep(0.1)  # a few of the loop's ticks
    finally:
        bridge.stop()
    assert not arm.enabled and arm.sent == []


def test_it_describes_the_piper_its_pika_in_mm_and_the_wrist_cameras_depth(client):
    c, _, _ = client
    d = protocol.Description.from_dict(c.get(protocol.DESCRIBE).json())
    assert d.arm_model == "piper" and d.base is None
    assert [j.name for j in d.joints] == [f"arm_j{i}" for i in range(1, 7)]
    assert d.gripper.units == "mm" and d.gripper.max_deg == pytest.approx(78.0)
    assert d.max_joint_speed_dps == pytest.approx(arm_models.PIPER.max_joint_speed_dps)
    assert d.camera("wrist").depth and d.camera("wrist").mount == "arm"
    j6 = next(j for j in d.joints if j.name == "arm_j6")
    assert (j6.min_deg, j6.max_deg) == pytest.approx((-120.0, 120.0))


def test_it_holds_where_the_arm_is_and_reads_j5_with_its_zero_offset(client):
    c, _, arm = client
    st = c.get(protocol.STATUS).json()
    assert st["joints"]["arm_j5"] == pytest.approx(20.0 + 2.72)  # the reading plus the offset
    assert arm.enabled
    sent, _ = arm.sent[-1]
    assert sent["j5"] == pytest.approx(20.0)  # held where it is: the offset taken off again
    assert st["targets"]["arm_j5"] == pytest.approx(22.72)


def test_a_joints_command_moves_it_in_the_arms_own_degrees(client):
    c, _, arm = client
    assert c.post(protocol.ENABLE).json()["ok"]
    target = {"arm_j1": 5.0, "arm_j2": 30.0, "arm_j3": -40.0, "arm_j4": 0.0, "arm_j5": 22.72, "arm_j6": 0.0}
    r = c.post(protocol.CMD, json={"cmd": "joints", "units": "deg", "targets": target, "speed": 10.0, "z_min": -1.0}).json()
    assert r["ok"], r
    deadline = time.time() + 5.0
    while time.time() < deadline and abs(arm.q["j1"] - 5.0) > 0.01:
        c.post(protocol.HEARTBEAT)
        time.sleep(0.05)
    assert arm.q["j1"] == pytest.approx(5.0, abs=0.01)
    assert arm.q["j5"] == pytest.approx(20.0, abs=0.01)


def test_a_command_past_a_joints_limit_is_refused(client):
    c, _, _ = client
    c.post(protocol.ENABLE)
    target = {"arm_j1": 0.0, "arm_j2": 30.0, "arm_j3": -40.0, "arm_j4": 0.0, "arm_j5": 22.72, "arm_j6": 150.0}
    r = c.post(protocol.CMD, json={"cmd": "joints", "units": "deg", "targets": target, "z_min": -1.0})
    assert r.status_code == 409 and "arm_j6" in r.json()["reason"]


def test_the_depth_frame_is_a_16_bit_png_in_mm(client):
    c, _, _ = client
    r = c.get(protocol.frame_depth("wrist"))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    depth = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (480, 848) and depth[240, 424] == 321
    assert c.get(protocol.frame("wrist")).headers["content-type"] == "image/jpeg"


def test_its_zeros_are_its_own(client):
    c, _, _ = client
    c.post(protocol.ENABLE)
    r = c.post(protocol.CALIBRATION, json={"joints": {}, "save": False})
    assert r.status_code == 409


def test_an_emergency_stop_holds_and_never_disables(client):
    _, bridge, arm = client
    bridge.emergency_stop()
    assert arm.enabled
    assert arm.sent[-1][0]["j2"] == pytest.approx(30.0)


def test_an_older_executors_description_reads_with_the_defaults():
    """A description without the gripper's units or a camera's depth (LeKiwi's before Nov 19): degrees, no depth."""
    d = {"protocol": 1, "embodiment": "lekiwi", "joint_units": "deg", "arm_model": "so101_new_calib",
         "joints": [{"name": "arm_shoulder_pan", "min_deg": -110, "max_deg": 110}], "max_joint_speed_dps": 60,
         "heartbeat_timeout_s": 1.5, "gripper": {"name": "arm_gripper", "min_deg": 0, "max_deg": 100},
         "cameras": [{"role": "wrist", "mount": "arm", "controls": True}]}
    out = protocol.Description.from_dict(d)
    assert out.gripper.units == "deg" and not out.camera("wrist").depth
    assert protocol.Description.from_dict(out.to_dict()) == out
