"""The simulated SO-101: the desk arm's robot class (so101_desk.SO101Desk: LeKiwi's arm, no
base) with its motor bus and wrist camera simulated (bus.py, camera.py) on one MuJoCo world
(world.py), so LeKiwi's executor runs on it unchanged.

Its calibration is ideal, written once to LeRobot's calibration folder (robots/so101_sim/
so101_sim.json): no homing offset, each joint's range its model limits around tick 2047 (the
URDF zero), so degrees read are the model's joint angles. The arm starts lying where the desk
arm lies (configs/so101_desk/robot.toml [rest]), the torque off as after power-up.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from gemma_bot.executor.camera import CameraConfig
from gemma_bot.feetech import MotorCalibration
from gemma_bot.lekiwi.robot import LeKiwi, LeKiwiConfig
from gemma_bot.sim.bus import ADDR, HOMING_SIGN_BIT, RESOLUTION, ZERO_TICK, SimBus, sign_magnitude
from gemma_bot.sim.camera import Sensor, SimCamera, SimCameraConfig
from gemma_bot.sim.world import JOINTS, SimWorld
from gemma_bot.so101_desk.robot import SO101Desk, SO101DeskConfig

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[5]
# The camera model (K, T_tcp_cam) the sim renders with: the desk wrist camera's, measured.
CAMERA_CALIB = REPO / "configs" / "so101_desk" / "calib.json"
REST = REPO / "configs" / "so101_desk" / "robot.toml"


@dataclass
class SO101SimConfig(SO101DeskConfig):
    port: str = "sim"
    id: str = "so101_sim"
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # made by SO101Sim (its world)
    scene: str | None = str(REPO / "configs" / "so101_sim" / "scenes" / "brick_bowl.toml")  # the objects
    # Somebody else's arm, a number: as first plugged in, nothing of it known (NewArm). None: the
    # desk arm, ideally calibrated.
    new_arm: int | None = None
    # The servos' gains as on the desk (SO101DeskConfig): the same configure() writes them.


def rest_pose() -> dict[str, float]:
    """The desk arm's rest (degrees, robot.toml) as joint angles (rad) by the world's joint names;
    the gripper closed."""
    rest = tomllib.loads(REST.read_text())["rest"]
    return {k.removeprefix("arm_"): math.radians(v) for k, v in rest.items()} | {"gripper": 0.0}


# How another SO-101 may differ from the desk's (NewArm), by convention: what its setup must take.
HORN_TICKS = 1500  # a motor's encoder at its joint's zero: anywhere (within the homing register's +/-2047)
REST_DEG = 4.0  # where it's laid down, per joint: within self_calibrate.REST_TOLERANCE_DEG (5)
MOUNT_DEG, MOUNT_M = 3.0, 0.003  # the camera on its mount, about and along each axis
FOCAL_SHARE = 0.01  # another camera of the same make


class NewArm:
    """Another build of the arm, by its number (the same number, the same arm): its motors' horns,
    where it's laid down, its camera's mount and lens."""

    def __init__(self, number: int):
        rng = np.random.default_rng(number)
        self.horns = {f"arm_{j}": int(rng.integers(-HORN_TICKS, HORN_TICKS + 1)) for j in JOINTS}
        self.rest = {k: v + (0.0 if k == "gripper" else math.radians(rng.uniform(-REST_DEG, REST_DEG))) for k, v in rest_pose().items()}
        calib = json.loads(CAMERA_CALIB.read_text())
        cam = calib["cameras"]["value"]["wrist"]
        turn = cv2.Rodrigues(np.radians(rng.uniform(-MOUNT_DEG, MOUNT_DEG, 3)))[0]
        pose = np.array(cam["T_tcp_cam"])
        pose[:3, :3] = pose[:3, :3] @ turn
        pose[:3, 3] += rng.uniform(-MOUNT_M, MOUNT_M, 3)
        k = np.array(cam["K"])
        k[[0, 1], [0, 1]] *= 1 + rng.uniform(-FOCAL_SHARE, FOCAL_SHARE)
        cam["T_tcp_cam"], cam["K"] = pose.tolist(), k.tolist()
        self.camera_calib = Path(tempfile.mkdtemp(prefix="gemma-bot-new-arm-")) / "calib.json"
        self.camera_calib.write_text(json.dumps(calib))


def ideal_calibration(world: SimWorld, motors) -> dict[str, MotorCalibration]:
    """Each motor's range: its joint's limits in ticks around ZERO_TICK, no homing offset."""
    out = {}
    for name, motor in motors.items():
        if name.startswith("base_"):  # a wheel: a full turn, as LeKiwi.calibrate() records them
            out[name] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=0, range_min=0, range_max=RESOLUTION - 1)
            continue
        lo, hi = world.m.jnt_range[world.m.joint(name.removeprefix("arm_")).id]
        span = max(abs(lo), abs(hi)) * RESOLUTION / (2 * math.pi)
        if name == "arm_gripper":  # RANGE_0_100: closed (its lower limit) to open
            rmin, rmax = int(round(ZERO_TICK + lo * RESOLUTION / (2 * math.pi))), int(round(ZERO_TICK + hi * RESOLUTION / (2 * math.pi)))
        else:  # DEGREES: symmetric, so the middle is tick 2047 and degrees are the joint's angle
            rmin, rmax = int(math.floor(ZERO_TICK - span)), int(math.ceil(ZERO_TICK + span))
        out[name] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=0, range_min=rmin, range_max=rmax)
    return out


class Simulated:
    """What makes a LeKiwi robot class (gemma_bot.lekiwi.robot) simulated (mixed in before it): its world, an ideal
    calibration (written once), its bus answered by the world (SimBus), a camera for each of the
    world's (SimCamera), the world's clock running while connected."""

    def _simulate(self, world: SimWorld, new: NewArm | None = None) -> None:
        self.world = world
        if new is None and not self.calibration:
            self.calibration = ideal_calibration(self.world, self.bus.motors)
            self.save_calibration()
            logger.info("%s: an ideal calibration written to %s", self.name, self.calibration_fpath)
        self.bus = SimBus(self.world, self.bus.motors, calibration=self.calibration, horns=new and new.horns)
        # The motors as calibrated (their registers hold it), so connect() asks nothing.
        for name, cal in self.calibration.items():
            regs = self.bus._regs[self.bus.motors[name].id]
            regs[ADDR["Min_Position_Limit"]], regs[ADDR["Max_Position_Limit"]] = cal.range_min, cal.range_max
            regs[ADDR["Homing_Offset"]] = sign_magnitude(cal.homing_offset, HOMING_SIGN_BIT)
        SimCamera.world = self.world  # a camera remade after a stall (robot_bridge) finds it too
        names = [self.world.m.camera(i).name for i in range(self.world.m.ncam)]
        self.cameras = {n: SimCamera(SimCameraConfig(name=n), self.world) for n in names}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """The frames' shapes (the episode recorder's features): from the cameras themselves,
        not config.cameras, which stays empty so the executor matches no real camera's controls."""
        return {name: (cam.height, cam.width, 3) for name, cam in self.cameras.items()}

    def connect(self, calibrate: bool = True) -> None:
        self.world.start()
        super().connect(calibrate=calibrate)

    def disconnect(self) -> None:
        super().disconnect()
        self.world.stop()


def scene_objects(scene: str | None) -> list[dict]:
    return tomllib.loads(Path(scene).read_text()).get("object", []) if scene else []


class SO101Sim(Simulated, SO101Desk):
    config_class = SO101SimConfig
    name = "so101_sim"

    def __init__(self, config: SO101SimConfig, world: SimWorld | None = None):
        super().__init__(config)  # the desk's: a Feetech bus on no port, replaced below
        new = None if config.new_arm is None else NewArm(config.new_arm)
        calib, start = (new.camera_calib, new.rest) if new else (CAMERA_CALIB, rest_pose())
        self._simulate(world or SimWorld(calib, start=start, objects=scene_objects(config.scene)), new)


# --- LeKiwi ---

# LeKiwi's own measurements: its cameras, base turn centre and floor (calib.json), its jaws' colour.
LEKIWI_CALIB = REPO / "configs" / "lekiwi" / "calib.json"
# Where LeKiwi's arm lies folded (arm.py NAMED_POSES "rest", the elbow where it lies:
# REST_HOLD_ELBOW_DEG's 94.4), degrees; the gripper closed.
# LeKiwi's 12 V servos (all at P 16) as a share of the model's gains: fitted to its centring looks'
# shortfall (5.5 / 4.9 mm x / z at the hover, 561 looks over 15 runs, Nov 15-17) by
# tools/sim_servo_fit.py --robot lekiwi, Nov 18: RMS 0.66 mm. The desk's 7.4 V ones: world.STIFFNESS.
LEKIWI_STIFFNESS = 0.025
# LeKiwi's cameras' sensors (camera.Sensor), Nov 18. mean_l: the real frames' median mean L* (414
# front, 309 wrist frames of its runs Nov 14-17; the sim's were 43.0 and 51.6 without one).
# noise_sd: the real frames' noise floor (the flattest tenth of 16 px tiles: 0.66 front, 0.82
# wrist) met after the executor's JPEG (quality 80) by the sim's frames of tools/sim_replay.py's
# run 20261118T102642 redeveloped (sd 4: 0.66; sd 3: 0.82).
LEKIWI_SENSORS = {"front": Sensor(mean_l=37.8, noise_sd=4.0), "wrist": Sensor(mean_l=39.7, noise_sd=3.0)}
LEKIWI_REST_DEG = {"shoulder_pan": -1.23, "shoulder_lift": -99.77, "elbow_flex": 94.4, "wrist_flex": 52.65,
                   "wrist_roll": 88.25}


@dataclass
class LeKiwiSimConfig(LeKiwiConfig):
    port: str = "sim"
    id: str = "lekiwi_sim"
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # made by LeKiwiSim (its world)
    scene: str | None = str(REPO / "configs" / "lekiwi_sim" / "scenes" / "room.toml")  # the objects


class LeKiwiSim(Simulated, LeKiwi):
    """LeKiwi (gemma_bot.lekiwi.robot), its nine motors (the arm's six, the three wheels) and two cameras
    simulated: the arm on its chassis in a room (model.py, lekiwi_chassis.py)."""

    config_class = LeKiwiSimConfig
    name = "lekiwi_sim"

    def __init__(self, config: LeKiwiSimConfig, world: SimWorld | None = None):
        super().__init__(config)  # LeKiwi's: a Feetech bus on no port, replaced below
        start = {k: math.radians(v) for k, v in LEKIWI_REST_DEG.items()} | {"gripper": 0.0}
        self._simulate(world or SimWorld(LEKIWI_CALIB, start=start, objects=scene_objects(config.scene),
                                         stiffness=LEKIWI_STIFFNESS))
        self.world.sensors = dict(LEKIWI_SENSORS)
