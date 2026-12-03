"""The simulated LeKiwi (LeKiwiSim): its wheels on the simulated bus move the chassis as LeRobot's
own wheel conversion says, on the owner's bigger wheels (the base goes ~6% further than the
odometry reads, as the robot does), turning about the measured turn centre; and LeKiwi's executor
drives it."""

import math
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from fastapi.testclient import TestClient  # noqa: E402

from gemma_bot import protocol  # noqa: E402
from gemma_bot.executor import server  # noqa: E402
from gemma_bot.executor.robot_bridge import RobotBridge  # noqa: E402
from gemma_bot.sim import lekiwi_chassis, model  # noqa: E402
from gemma_bot.sim.bus import FORMULA_WHEEL_RADIUS_M, TRUE_WHEEL_RADIUS_M  # noqa: E402
from gemma_bot.sim.robot import LEKIWI_CALIB, LeKiwiSim, LeKiwiSimConfig  # noqa: E402
from gemma_bot.sim.server import LEKIWI_SIM  # noqa: E402

SCALE = TRUE_WHEEL_RADIUS_M / FORMULA_WHEEL_RADIUS_M


@pytest.fixture(scope="module", autouse=True)
def cached_models():
    try:
        model.fetch()
        lekiwi_chassis.fetch()
    except OSError as e:
        pytest.skip(f"the models aren't cached and can't be fetched: {e}")


@pytest.fixture
def robot(tmp_path):
    r = LeKiwiSim(LeKiwiSimConfig(calibration_dir=tmp_path, scene=None))
    r.bus.connect()
    return r


def _drive(robot, x, y, theta_dps, seconds):
    """LeRobot's own conversion to the wheels, the world stepped by hand; (true move in the base's
    starting frame, the odometry from the wheels' reported speeds)."""
    p0 = robot.world.base_pose().copy()
    robot.bus.sync_write("Goal_Velocity", robot._body_to_wheel_raw(x, y, theta_dps))
    robot.world.step(seconds)
    speeds = robot.bus.sync_read("Present_Velocity", robot.base_motors)
    odo = robot.wheel_raw_to_body(*(speeds[m] for m in robot.base_motors))
    robot.bus.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0))
    p1 = robot.world.base_pose()
    c, s = math.cos(p0[2]), math.sin(p0[2])
    d = p1[:2] - p0[:2]
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], p1[2] - p0[2]]), odo


def test_the_wheels_drive_the_base_further_than_the_odometry_reads(robot):
    moved, odo = _drive(robot, 0.1, 0.0, 0.0, 2.0)
    assert moved[0] == pytest.approx(0.2 * SCALE, rel=0.02)  # the owner's wheels: ~6% further
    assert abs(moved[1]) < 1e-3 and abs(moved[2]) < 1e-3
    assert odo["x.vel"] == pytest.approx(0.1, rel=0.02)  # what the executor's odometry integrates
    moved, odo = _drive(robot, 0.0, 0.08, 0.0, 1.0)  # sideways
    assert moved[1] == pytest.approx(0.08 * SCALE, rel=0.02) and odo["y.vel"] == pytest.approx(0.08, rel=0.02)


def test_a_turn_turns_about_the_measured_turn_centre(robot):
    m, d = robot.world.m, robot.world.d
    arm_base = m.body("base").id
    centre = np.array(model.base_of(LEKIWI_CALIB)["turn_centre"] + [0.0, 1.0])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = d.xmat[arm_base].reshape(3, 3), d.xpos[arm_base]
    before = (t @ centre)[:2]
    moved, odo = _drive(robot, 0.0, 0.0, 30.0, 2.0)
    assert math.degrees(moved[2]) == pytest.approx(60.0 * SCALE, rel=0.02)
    assert odo["theta.vel"] == pytest.approx(30.0, rel=0.02)
    t[:3, :3], t[:3, 3] = d.xmat[arm_base].reshape(3, 3), d.xpos[arm_base]
    assert np.linalg.norm((t @ centre)[:2] - before) < 1e-3  # the turn centre stayed put


@pytest.fixture
def executor(monkeypatch, tmp_path):
    robot = LeKiwiSim(LeKiwiSimConfig(calibration_dir=tmp_path, scene=None))
    bridge = RobotBridge(robot)
    try:  # a start that fails (a frame too old) must not leave the sim's threads running for later tests
        bridge.start()
        monkeypatch.setattr(server, "bridge", bridge)
        monkeypatch.setattr(server, "EMBODIMENT", LEKIWI_SIM)
        yield TestClient(server.app), robot
    finally:
        bridge.stop()


def test_lekiwis_executor_drives_the_simulated_base_by_its_odometry(executor):
    client, robot = executor
    d = protocol.Description.from_dict(client.get(protocol.DESCRIBE).json())
    assert d.embodiment == "lekiwi_sim" and d.base is not None
    assert sorted(c.role for c in d.cameras) == ["front", "wrist"]
    assert client.post(protocol.ENABLE).json()["mode"] == "auto"
    x0 = robot.world.base_pose()[0]
    client.post(protocol.CMD, json={"cmd": "base", "dx": 0.15, "units": "deg"})
    end = time.time() + 10
    while time.time() < end:
        client.post(protocol.HEARTBEAT)  # as the brain's client does: no heartbeat, no base move
        st = client.get(protocol.STATUS).json()
        if st["command"] and st["command"]["state"] != "running":
            break
        time.sleep(0.1)
    assert st["command"]["state"] == "done", st["command"]
    odo = st["command"]["result"]["moved"][0]
    assert odo == pytest.approx(0.15, abs=0.011)  # ended inside the executor's 1 cm
    assert robot.world.base_pose()[0] - x0 == pytest.approx(odo * SCALE, abs=0.003)  # the base, 6% further
    assert client.get("/v1/frame/front").headers["content-type"] == "image/jpeg"


def test_a_camera_away_leaves_the_motors_read_and_driven(robot):
    # The fixture's cameras aren't connected, as while the watchdog reconnects one: the whole
    # robot isn't "connected", the motor bus is. Dec 1: the wrist camera's USB dropped mid-move and
    # every send_action() raised "LeKiwi is not connected" until it was back.
    assert robot.bus.is_connected and not robot.is_connected
    obs = robot.get_observation()
    assert "arm_shoulder_pan.pos" in obs and "front" not in obs and "wrist" not in obs
    assert set(robot.camera_errors) == {"front", "wrist"}
    goal = robot.bus.read("Goal_Position", "arm_shoulder_pan", normalize=False)
    robot.send_action({**{f"{m}.pos": obs[f"{m}.pos"] for m in robot.arm_motors},
                       "arm_shoulder_pan.pos": obs["arm_shoulder_pan.pos"] + 5.0,
                       "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    assert robot.bus.read("Goal_Position", "arm_shoulder_pan", normalize=False) != goal  # reached the motor


def test_lekiwis_executor_drives_on_through_a_camera_dropout_and_reconnects_it(executor):
    client, robot = executor
    assert client.post(protocol.ENABLE).json()["mode"] == "auto"
    wrist = robot.cameras["wrist"]
    back = wrist.connect
    away = True

    def connect(*a, **k):  # the camera stays away until the move is done
        if away:
            raise ConnectionError("no camera at that USB port")
        return back(*a, **k)

    wrist.connect = connect
    wrist.disconnect()  # its USB gone, as Dec 1
    x0 = robot.world.base_pose()[0]
    client.post(protocol.CMD, json={"cmd": "base", "dx": 0.10, "units": "deg"})
    end = time.time() + 10
    while time.time() < end:
        client.post(protocol.HEARTBEAT)
        st = client.get(protocol.STATUS).json()
        if st["command"] and st["command"]["state"] != "running":
            break
        time.sleep(0.1)
    assert st["command"]["state"] == "done", st["command"]
    assert robot.world.base_pose()[0] - x0 > 0.08  # the wheels were driven all along
    assert not robot.cameras["wrist"].is_connected  # still away the whole time
    # only the camera without frames is reconnected: the front camera kept going
    assert client.get(f"/v1/frame/front?after={time.time():.3f}").status_code == 200
    away = False
    end = time.time() + 15  # the watchdog reconnects it 2 s into the dropout
    while time.time() < end and client.get(f"/v1/frame/wrist?after={time.time():.3f}").status_code != 200:
        client.post(protocol.HEARTBEAT)
        time.sleep(0.2)
    assert client.get(f"/v1/frame/wrist?after={time.time():.3f}").status_code == 200


def test_a_measured_wheel_radius_brings_the_odometry_to_the_true_drive(robot, tmp_path):
    assert (robot.wheel_radius_m, robot.wheel_radius_source) == (0.05, "default")
    robot.set_wheel_radius(TRUE_WHEEL_RADIUS_M, save=True, how="test")
    moved, odo = _drive(robot, 0.1, 0.0, 0.0, 2.0)
    assert moved[0] == pytest.approx(0.2, rel=0.01)  # commanded, driven and measured agree
    assert odo["x.vel"] * 2.0 == pytest.approx(moved[0], rel=0.01)
    again = LeKiwiSim(LeKiwiSimConfig(calibration_dir=tmp_path, scene=None))  # read back at start
    assert (again.wheel_radius_m, again.wheel_radius_source) == (pytest.approx(TRUE_WHEEL_RADIUS_M), "measured")
    with pytest.raises(ValueError, match="outside"):
        robot.set_wheel_radius(53.1, save=False)  # mm, not m


def test_lekiwis_executor_reads_and_writes_the_wheel_radius(executor):
    client, robot = executor
    assert client.get(protocol.CALIBRATION).json()["base"] == {"wheel_radius_m": 0.05, "source": "default"}
    assert client.post(protocol.ENABLE).json()["mode"] == "auto"
    r = client.post(protocol.CALIBRATION, json={"base": {"wheel_radius_m": 0.0531, "how": "test"}, "save": True})
    assert r.status_code == 200 and r.json()["was_m"] == 0.05, r.json()
    assert client.get(protocol.CALIBRATION).json()["base"] == {"wheel_radius_m": 0.0531, "source": "measured"}
    mixed = client.post(protocol.CALIBRATION, json={"base": {"wheel_radius_m": 0.05}, "joints": {"arm_gripper": {}}, "save": True})
    assert mixed.status_code == 409 and robot.wheel_radius_m == 0.0531


def test_disconnect_stops_the_wheels_and_frees_the_motors_with_a_camera_away(tmp_path):
    # Issue #1: with a camera away, disconnect() raised "not connected" before the wheel stop
    # and the torque-off.
    robot = LeKiwiSim(LeKiwiSimConfig(calibration_dir=tmp_path, scene=None))
    robot.connect(calibrate=False)
    try:
        robot.bus.sync_write("Goal_Velocity", robot.body_to_wheel_raw(0.1, 0.0, 0.0))
        robot.cameras["wrist"].disconnect()  # away, as its USB dropped
        assert not robot.is_connected
        stops = []
        robot.stop_base = lambda: stops.append(1) or LeKiwiSim.stop_base(robot)
        robot.disconnect()
        assert stops and not robot.bus.is_connected
        assert not robot.cameras["front"].is_connected  # the other camera closed too
    finally:
        robot.world.stop()
