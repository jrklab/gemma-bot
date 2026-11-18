"""The simulated SO-101 behind LeKiwi's executor: its bus answers as STS3215s would, it connects
calibrated (no prompt), and the executor's own joint and gripper commands move it."""

import math
import time

import pytest

mujoco = pytest.importorskip("mujoco")

from fastapi.testclient import TestClient  # noqa: E402
from lerobot.motors import Motor, MotorNormMode  # noqa: E402

from gemma_bot import protocol  # noqa: E402
from gemma_bot.lekiwi import server  # noqa: E402
from gemma_bot.lekiwi.robot_bridge import RobotBridge  # noqa: E402
from gemma_bot.so101_sim import model  # noqa: E402
from gemma_bot.so101_sim.bus import ZERO_TICK, SimBus, ticks  # noqa: E402
from gemma_bot.so101_sim.robot import CAMERA_CALIB, SO101Sim, SO101SimConfig, rest_pose  # noqa: E402
from gemma_bot.so101_sim.server import SO101_SIM  # noqa: E402
from gemma_bot.so101_sim.world import SimWorld  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cached_model():
    try:
        model.fetch()
    except OSError as e:
        pytest.skip(f"the SO-101 model isn't cached and can't be fetched: {e}")


@pytest.fixture
def bus():
    world = SimWorld(CAMERA_CALIB, start={"elbow_flex": 0.5})
    b = SimBus(world, {"arm_elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES)})
    b.connect()
    return b


def test_the_bus_reads_a_joints_angle_less_its_homing_offset_in_ticks(bus):
    assert bus.read("Present_Position", "arm_elbow_flex", normalize=False) == ticks(0.5)
    bus.write("Homing_Offset", "arm_elbow_flex", 100, normalize=False)
    assert bus.read("Present_Position", "arm_elbow_flex", normalize=False) == ticks(0.5) - 100


def test_a_goal_moves_the_joint_only_with_the_torque_on_and_within_its_limits(bus):
    world = bus.world
    bus.write("Max_Position_Limit", "arm_elbow_flex", ZERO_TICK + 400, normalize=False)
    bus.write("Torque_Enable", "arm_elbow_flex", 1, normalize=False)
    bus.write("Goal_Position", "arm_elbow_flex", ZERO_TICK + 1000, normalize=False)  # past the limit
    world.step(1.0)
    assert abs(bus.read("Present_Position", "arm_elbow_flex", normalize=False) - (ZERO_TICK + 400)) <= 3
    bus.write("Torque_Enable", "arm_elbow_flex", 0, normalize=False)
    assert world.m.actuator_gainprm[world.m.actuator("elbow_flex").id, 0] == 0.0  # no force: it hangs


def test_the_position_gain_follows_p_coefficient(bus):
    world = bus.world
    a = world.m.actuator("elbow_flex").id
    bus.write("Torque_Enable", "arm_elbow_flex", 1, normalize=False)
    kp16 = world.m.actuator_gainprm[a, 0]
    bus.write("P_Coefficient", "arm_elbow_flex", 24, normalize=False)
    assert world.m.actuator_gainprm[a, 0] == pytest.approx(kp16 * 24 / 16)


@pytest.fixture
def executor(monkeypatch, tmp_path):
    robot = SO101Sim(SO101SimConfig(calibration_dir=tmp_path))
    bridge = RobotBridge(robot)
    bridge.start()
    monkeypatch.setattr(server, "bridge", bridge)
    monkeypatch.setattr(server, "EMBODIMENT", SO101_SIM)
    yield TestClient(server.app)
    bridge.stop()


def _wait(client, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get(protocol.STATUS).json()
        if st["command"] and st["command"]["state"] != "running":
            return st
        time.sleep(0.1)
    raise AssertionError("the command didn't finish")


def test_the_executor_starts_calibrated_on_the_rest_pose_and_moves_the_arm(executor):
    d = protocol.Description.from_dict(executor.get(protocol.DESCRIBE).json())
    assert d.embodiment == "so101_sim" and d.base is None
    st = executor.get(protocol.STATUS).json()
    for joint, rad in rest_pose().items():
        if joint != "gripper":
            assert st["joints"][f"arm_{joint}"] == pytest.approx(math.degrees(rad), abs=1.5)
    assert executor.post(protocol.ENABLE).json()["mode"] == "auto"
    goal = {**{j: st["joints"][j] for j in st["joints"] if j != "arm_gripper"}, "arm_shoulder_lift": -60.0, "arm_elbow_flex": 60.0}
    executor.post(protocol.CMD, json={"cmd": "joints", "targets": goal, "units": "deg"})
    done = _wait(executor)
    assert done["command"]["state"] == "done", done["command"]
    st = executor.get(protocol.STATUS).json()
    assert st["joints"]["arm_shoulder_lift"] == pytest.approx(-60.0, abs=1.0)
    assert st["joints"]["arm_elbow_flex"] == pytest.approx(60.0, abs=1.0)
    assert executor.get("/v1/frame/wrist").headers["content-type"] == "image/jpeg"
