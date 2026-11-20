# ruff: noqa: N802  (the fake keeps piper_sdk's own method names)
"""SdkPiperIO (the real arm through piper_sdk) on a fake piper_sdk with 0.6.2's names and units:
what it reads, what it refuses, and what its sender puts on the bus. No hardware."""

import sys
import time
import types
from types import SimpleNamespace

import pytest

from gemma_bot.piper import io as pio


class FakeInterface:
    """C_PiperInterface_V2's surface SdkPiperIO uses: feedback in 0.001 deg / 0.001 mm with
    python-can receive timestamps (wall clock on SocketCAN), and the commands it was sent."""

    def __init__(self, can_name="can0", *args, **kwargs):
        self.can_name = can_name
        self.q_mdeg = [-650, -1724, 2715, -3348, 16737, 12106]  # the real arm at rest, Nov 20 (read on the Mac)
        self.grip_um = 70000  # the arm's CAN scale: 70 mm there is the Pika's ~78
        self.effort = 0
        self.ctrl_mode, self.status = 0x00, 0x00
        self.stamp = time.time()
        self.enabled_after = 2  # EnablePiper calls until the drivers report enabled
        self.calls = []

    def ConnectPort(self, *a, **k):
        self.calls.append(("ConnectPort",))

    def GetPiperFirmwareVersion(self):
        return "S-V1.7-3"

    def GetArmJointMsgs(self):
        q = self.q_mdeg
        return SimpleNamespace(time_stamp=self.stamp, joint_state=SimpleNamespace(joint_1=q[0], joint_2=q[1], joint_3=q[2],
                                                         joint_4=q[3], joint_5=q[4], joint_6=q[5]))

    def GetArmGripperMsgs(self):
        return SimpleNamespace(time_stamp=self.stamp, gripper_state=SimpleNamespace(grippers_angle=self.grip_um, grippers_effort=self.effort))

    def GetArmStatus(self):
        return SimpleNamespace(time_stamp=self.stamp, arm_status=SimpleNamespace(ctrl_mode=self.ctrl_mode, arm_status=self.status))

    def EnablePiper(self):
        self.calls.append(("EnablePiper",))
        self.enabled_after -= 1
        return self.enabled_after <= 0

    def MotionCtrl_2(self, *a):
        self.calls.append(("MotionCtrl_2", *a))

    def JointCtrl(self, *a):
        self.calls.append(("JointCtrl", *a))

    def GripperCtrl(self, *a):
        self.calls.append(("GripperCtrl", *a))


@pytest.fixture
def sdk(monkeypatch):
    made = []

    def make(*a, **k):
        made.append(FakeInterface(*a, **k))
        return made[-1]

    monkeypatch.setitem(sys.modules, "piper_sdk", types.SimpleNamespace(C_PiperInterface_V2=make))
    return made


def test_it_reads_degrees_and_the_pikas_mm_from_the_arms_units(sdk):
    arm = pio.SdkPiperIO("can0")
    fake = sdk[0]
    fake.effort = 500  # 0.5 N m
    r = arm.read()
    assert r.ok and r.fault is None and arm.firmware == "S-V1.7-3"
    assert r.joints_deg["j1"] == pytest.approx(-0.65) and r.joints_deg["j5"] == pytest.approx(16.737)
    assert r.gripper_mm == pytest.approx(70.0 / 0.9)  # the CAN's 70 mm is the Pika's ~77.8
    assert r.gripper_effort == pytest.approx(0.5)
    assert fake.calls == [("ConnectPort",)]  # reading sends no command


def test_stale_feedback_or_the_arms_own_error_is_a_fault(sdk):
    arm = pio.SdkPiperIO("can0")
    fake = sdk[0]
    fake.stamp = time.time() - 1.0
    r = arm.read()
    assert not r.ok and "stale" in r.fault
    fake.stamp, fake.status = time.time(), 0x02
    r = arm.read()
    assert not r.ok and r.fault == "arm_status 0x02"


def test_an_arm_set_up_as_a_teaching_arm_is_refused(sdk, monkeypatch):
    real = sys.modules["piper_sdk"].C_PiperInterface_V2

    def leader(*a, **k):
        p = real(*a, **k)
        p.ctrl_mode = pio.LEADER_MODE
        return p

    monkeypatch.setattr(sys.modules["piper_sdk"], "C_PiperInterface_V2", leader)
    with pytest.raises(RuntimeError, match="leader"):
        pio.SdkPiperIO("can0")


def test_it_wont_enable_without_fresh_feedback(sdk):
    arm = pio.SdkPiperIO("can0")
    sdk[0].stamp = time.time() - 1.0
    with pytest.raises(RuntimeError, match="not enabling"):
        arm.enable()
    assert ("EnablePiper",) not in sdk[0].calls


def test_enabled_it_holds_where_the_arm_is_in_the_arms_units_and_close_stops_sending(sdk):
    arm = pio.SdkPiperIO("can0", speed_pct=20)
    fake = sdk[0]
    arm.enable()
    try:
        deadline = time.monotonic() + 2.0
        while not any(c[0] == "GripperCtrl" for c in fake.calls) and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        arm.close()
    names = [c[0] for c in fake.calls]
    assert names.count("EnablePiper") == 2  # until the drivers report enabled
    assert names.index("EnablePiper") < names.index("MotionCtrl_2")  # nothing driven before the motors are on
    motion = next(c for c in fake.calls if c[0] == "MotionCtrl_2")
    assert motion[1:] == (0x01, 0x01, 20, 0x00)  # CAN control, joint moves, 20 %, not MIT
    joints = next(c for c in fake.calls if c[0] == "JointCtrl")
    assert list(joints[1:]) == fake.q_mdeg  # held where it is
    grip = next(c for c in fake.calls if c[0] == "GripperCtrl")
    assert grip[1] == pytest.approx(70000, abs=1)  # back on the CAN scale
    n = len(fake.calls)
    time.sleep(0.05)
    assert len(fake.calls) == n  # closed: no more sends


def test_a_target_goes_out_in_millidegrees_and_the_cans_gripper_scale(sdk):
    arm = pio.SdkPiperIO("can0")
    fake = sdk[0]
    arm.enable()
    try:
        arm.send({"j1": 10.0, "j2": 30.5, "j3": -40.0, "j4": 0.0, "j5": 20.0, "j6": -5.25}, 40.0)
        deadline = time.monotonic() + 2.0
        want = (10000, 30500, -40000, 0, 20000, -5250)
        while time.monotonic() < deadline and not any(c[0] == "JointCtrl" and c[1:] == want for c in fake.calls):
            time.sleep(0.01)
    finally:
        arm.close()
    assert any(c[0] == "JointCtrl" and c[1:] == want for c in fake.calls)
    assert any(c[0] == "GripperCtrl" and c[1] == 36000 for c in fake.calls)  # the Pika's 40 mm is the CAN's 36


def test_the_bring_up_check_reads_the_arm_and_sends_no_command(sdk, capsys):
    from gemma_bot.piper import check

    assert check.check_arm("can0")
    out = capsys.readouterr().out
    assert "firmware S-V1.7-3" in out and "-> still" in out and "j5  +16.737" in out
    assert [c[0] for c in sdk[0].calls] == ["ConnectPort"]  # no enable, no motion


def test_the_bring_up_check_puts_the_cameras_own_k_in_the_config_and_keeps_the_rest(tmp_path):
    import json
    from pathlib import Path

    from gemma_bot.piper import check

    src = Path(__file__).resolve().parents[3] / "configs" / "piper" / "calib.json"
    path = tmp_path / "calib.json"
    path.write_text(src.read_text())
    before = json.loads(path.read_text())
    intr = {"K": [[425.1, 0.0, 421.3], [0.0, 424.8, 239.6], [0.0, 0.0, 1.0]], "dist": [0.1, -0.2, 0.0, 0.0, 0.05],
            "size": [848, 480]}
    check.write_calib(path, intr, "230322276102")
    after = json.loads(path.read_text())
    wrist = after["cameras"]["value"]["wrist"]
    assert wrist["K"] == intr["K"] and wrist["dist"] == intr["dist"] and wrist["size"] == [848, 480]
    assert wrist["T_tcp_cam"] == before["cameras"]["value"]["wrist"]["T_tcp_cam"]
    assert after["floor_tcp_z_m"] == before["floor_tcp_z_m"]
    method = after["cameras"]["method"]
    assert "PROVISIONAL" not in method and "230322276102" in method and "ChArUco" in method
