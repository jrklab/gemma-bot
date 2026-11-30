"""The simulated SO-101 behind LeKiwi's executor: its bus answers as STS3215s would, it connects
calibrated (no prompt), and the executor's own joint and gripper commands move it."""

import math
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from fastapi.testclient import TestClient  # noqa: E402

from gemma_bot import protocol  # noqa: E402
from gemma_bot.executor import server  # noqa: E402
from gemma_bot.executor.robot_bridge import RobotBridge  # noqa: E402
from gemma_bot.feetech import Motor, MotorNormMode  # noqa: E402
from gemma_bot.sim import model  # noqa: E402
from gemma_bot.sim.bus import ZERO_TICK, SimBus, ticks  # noqa: E402
from gemma_bot.sim.robot import CAMERA_CALIB, SO101Sim, SO101SimConfig, rest_pose  # noqa: E402
from gemma_bot.sim.server import SO101_SIM  # noqa: E402
from gemma_bot.sim.world import SimWorld  # noqa: E402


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
    assert bus.read("Goal_Position", "arm_elbow_flex", normalize=False) == ZERO_TICK + 400  # held at the limit
    # There within the fitted servo's give under the arm's weight (world.STIFFNESS; 13 ticks, Nov 17).
    assert abs(bus.read("Present_Position", "arm_elbow_flex", normalize=False) - (ZERO_TICK + 400)) <= 25
    bus.write("Torque_Enable", "arm_elbow_flex", 0, normalize=False)
    assert world.m.actuator_gainprm[world.m.actuator("elbow_flex").id, 0] == 0.0  # no force: it hangs


def test_the_position_gain_follows_p_coefficient(bus):
    world = bus.world
    a = world.m.actuator("elbow_flex").id
    bus.write("Torque_Enable", "arm_elbow_flex", 1, normalize=False)
    kp16 = world.m.actuator_gainprm[a, 0]
    bus.write("P_Coefficient", "arm_elbow_flex", 24, normalize=False)
    assert world.m.actuator_gainprm[a, 0] == pytest.approx(kp16 * 24 / 16)



def test_the_gripper_holds_at_half_torque_and_its_measured_gain():
    """As the robots' grippers: Max_Torque_Limit 500 (LeRobot's SO-101 setup), so Present_Load
    stops at 500; and 46.6 load per range unit of error (152 stalled grips, world.py)."""
    from gemma_bot.sim.bus import GRIPPER_TORQUE_LIMIT
    from gemma_bot.sim.world import GRIPPER_LOAD_PER_UNIT

    world = SimWorld(CAMERA_CALIB)
    b = SimBus(world, {"gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100)})
    b.connect()
    assert b.read("Torque_Limit", "gripper", normalize=False) == GRIPPER_TORQUE_LIMIT == 500
    assert b.read("Max_Torque_Limit", "gripper", normalize=False) == 500
    b.write("Torque_Enable", "gripper", 1, normalize=False)
    a, j = world.m.actuator("gripper").id, world.m.joint("gripper").id
    full = 2 * float(world.m.actuator_forcerange[a][1])  # the half it's limited to, doubled
    lo, hi = world.m.jnt_range[j]
    per_unit = 1000 * world.m.actuator_gainprm[a, 0] * (hi - lo) / 100 / full
    assert per_unit == pytest.approx(GRIPPER_LOAD_PER_UNIT, rel=1e-6)


@pytest.fixture
def executor(monkeypatch, tmp_path):
    robot = SO101Sim(SO101SimConfig(calibration_dir=tmp_path))
    bridge = RobotBridge(robot)
    try:  # a start that fails (a frame too old) must not leave the sim's threads running for later tests
        bridge.start()
        monkeypatch.setattr(server, "bridge", bridge)
        monkeypatch.setattr(server, "EMBODIMENT", SO101_SIM)
        yield TestClient(server.app)
    finally:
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
    # Short of the command under the arm's weight, as the desk's servos are (world.STIFFNESS).
    assert st["joints"]["arm_shoulder_lift"] == pytest.approx(-60.0, abs=3.0)
    assert st["joints"]["arm_elbow_flex"] == pytest.approx(60.0, abs=3.0)
    assert executor.get("/v1/frame/wrist").headers["content-type"] == "image/jpeg"


def test_the_jaws_hold_a_free_brick_where_the_gripper_curve_says():
    """A brick between the open jaws at their tips, closed on by the gripper's servo at the
    executor's closing speed: it stalls on the brick's 15.8 mm (the sim's own curve: 9.9 deg),
    not through it (the jaws' slices and grip contacts, model.py)."""
    from gemma_bot.sim import calibrate
    from gemma_bot.sim.world import STIFFNESS

    m = mujoco.MjModel.from_xml_string(model.world_xml(CAMERA_CALIB, objects=[{"kind": "brick", "name": "brick"}]))
    d = mujoco.MjData(m)
    for a in range(m.nu):
        m.actuator_gainprm[a, 0] *= STIFFNESS
        m.actuator_biasprm[a, 1:3] *= STIFFNESS
    calibrate._pose(m, d)
    grip = m.jnt_qposadr[m.joint("gripper").id]
    lo = m.jnt_range[m.joint("gripper").id][0]
    d.qpos[grip] = lo + math.radians(30)
    mujoco.mj_forward(m, d)
    fixed = calibrate._lowest_vertex(m, d, calibrate._mesh_geom(m, "gripper", "wrist_roll_follower_so101_v1"))
    moving = calibrate._lowest_vertex(m, d, calibrate._mesh_geom(m, "moving_jaw_so101_v1", "moving_jaw_so101_v1"))
    across = moving - fixed
    yaw = math.atan2(across[1], across[0]) + math.pi / 2  # its 15.8 mm across the jaws
    mid = (fixed + moving) / 2
    adr = m.jnt_qposadr[m.joint("brick").id]
    d.qpos[adr:adr + 7] = [mid[0], mid[1], fixed[2] + 0.0088, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"):
        d.ctrl[m.actuator(j).id] = d.qpos[m.jnt_qposadr[m.joint(j).id]]
    m.opt.gravity[:] = 0  # the hold alone
    target = d.qpos[grip]
    for _ in range(2000):  # 4 s at the executor's 39 deg/s close (robot.toml close_speed_dps)
        target = max(lo, target - math.radians(39.0) * m.opt.timestep)
        d.ctrl[m.actuator("gripper").id] = target
        mujoco.mj_step(m, d)
    assert math.degrees(d.qpos[grip] - lo) == pytest.approx(9.9, abs=1.5)


def test_the_sim_routes_place_an_object_and_tell_where_it_is(executor):
    import gemma_bot.sim.server  # noqa: F401  (registers the /v1/sim routes)

    r = executor.post("/v1/sim/place", json={"name": "dark green brick", "x": 0.18, "y": -0.02, "yaw_deg": 30})
    brick = r.json()["objects"]["dark green brick"]
    assert brick["xyz"][:2] == pytest.approx([0.18, -0.02], abs=1e-3) and brick["yaw_deg"] == pytest.approx(30, abs=0.5)
    assert brick["tilt_deg"] == pytest.approx(0, abs=1)  # upright
    jaws = r.json()["jaws"]  # the TCP and the jaw tips, to judge a grasp by
    assert sorted(jaws) == ["fixed_tip", "moving_tip", "tcp"] and all(len(v) == 3 for v in jaws.values())
    wrist = r.json()["cameras"]["wrist"]  # where the camera is, OpenCV's axes: to cast a real frame's pixel
    assert len(wrist["pos"]) == 3 and np.allclose(np.array(wrist["R"]) @ np.array(wrist["R"]).T, np.eye(3), atol=1e-4)
    assert executor.get("/v1/sim/truth").json()["objects"]["grey paper bowl"]["kind"] == "bowl"
    assert executor.post("/v1/sim/place", json={"name": "no such thing", "x": 0, "y": 0}).status_code == 400


def test_the_sensor_white_balances_exposes_and_adds_noise():
    import cv2

    from gemma_bot.sim.camera import Sensor, develop

    rng = np.random.default_rng(0)
    yellow = np.zeros((120, 160, 3), np.uint8)
    yellow[...] = (200, 180, 120)  # a bright, yellowish render
    yellow[:, :40] = (60, 50, 30)
    out = develop(yellow, Sensor(mean_l=40.0, noise_sd=3.0), rng)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(float)
    assert lab[..., 0].mean() * 100 / 255 == pytest.approx(40.0, abs=1.5)  # exposed to the target
    assert abs(out[..., 0].mean() - out[..., 2].mean()) < 3  # grey world: no colour cast left
    assert np.std(out[60:, 100:, 1].astype(float)) == pytest.approx(3.0, abs=0.6)  # the noise


def test_a_trial_can_change_the_rooms_light():
    from gemma_bot.sim.camera import Sensor
    from gemma_bot.sim.robot import LEKIWI_CALIB

    world = SimWorld(LEKIWI_CALIB)
    world.sensors = {"front": Sensor(mean_l=37.8, noise_sd=4.0)}
    before = world.lighting()
    assert len(before["xy"]) == 4  # model.ROOM_LIGHT_GRID
    after = world.set_lighting(xy=[[0.1 * k, -0.2] for k in range(4)], diffuse=0.3, ambient=0.5, mean_l={"front": 33.0})
    assert after["xy"][3] == [0.3, -0.2] and after["diffuse"] == pytest.approx(0.3)
    assert after["ambient"] == pytest.approx(0.5) and after["mean_l"] == {"front": 33.0}
    with pytest.raises(ValueError):
        world.set_lighting(xy=[[0, 0]])
