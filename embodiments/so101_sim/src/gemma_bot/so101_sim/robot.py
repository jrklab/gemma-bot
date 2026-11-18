"""The simulated SO-101 as LeRobot sees it: the desk arm's robot class (so101_desk.SO101Desk:
LeKiwi's arm, no base) with its motor bus and wrist camera simulated (bus.py, camera.py) on one
MuJoCo world (world.py), so LeKiwi's executor runs on it unchanged.

Its calibration is ideal, written once to LeRobot's calibration folder (robots/so101_sim/
so101_sim.json): no homing offset, each joint's range its model limits around tick 2047 (the
URDF zero), so degrees read are the model's joint angles. The arm starts lying where the desk
arm lies (configs/so101_desk/robot.toml [rest]), the torque off as after power-up.
"""

from __future__ import annotations

import logging
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.cameras import CameraConfig
from lerobot.motors import MotorCalibration
from lerobot.robots.config import RobotConfig

from gemma_bot.so101_desk.robot import SO101Desk, SO101DeskConfig
from gemma_bot.so101_sim.bus import ADDR, RESOLUTION, ZERO_TICK, SimBus
from gemma_bot.so101_sim.camera import SimCamera, SimCameraConfig
from gemma_bot.so101_sim.world import SimWorld

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[5]
# The camera model (K, T_tcp_cam) the sim renders with: the desk wrist camera's, measured.
CAMERA_CALIB = REPO / "configs" / "so101_desk" / "calib.json"
REST = REPO / "configs" / "so101_desk" / "robot.toml"


@RobotConfig.register_subclass("so101_sim")
@dataclass
class SO101SimConfig(SO101DeskConfig):
    port: str = "sim"
    id: str = "so101_sim"
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # made by SO101Sim (its world)
    scene: str | None = str(REPO / "configs" / "so101_sim" / "scenes" / "brick_bowl.toml")  # the objects
    # The servos' gains as on the desk (SO101DeskConfig): the same configure() writes them.


def rest_pose() -> dict[str, float]:
    """The desk arm's rest (degrees, robot.toml) as joint angles (rad) by the world's joint names;
    the gripper closed."""
    rest = tomllib.loads(REST.read_text())["rest"]
    return {k.removeprefix("arm_"): math.radians(v) for k, v in rest.items()} | {"gripper": 0.0}


def ideal_calibration(world: SimWorld, motors) -> dict[str, MotorCalibration]:
    """Each motor's range: its joint's limits in ticks around ZERO_TICK, no homing offset."""
    out = {}
    for name, motor in motors.items():
        lo, hi = world.m.jnt_range[world.m.joint(name.removeprefix("arm_")).id]
        span = max(abs(lo), abs(hi)) * RESOLUTION / (2 * math.pi)
        if name == "arm_gripper":  # RANGE_0_100: closed (its lower limit) to open
            rmin, rmax = int(round(ZERO_TICK + lo * RESOLUTION / (2 * math.pi))), int(round(ZERO_TICK + hi * RESOLUTION / (2 * math.pi)))
        else:  # DEGREES: symmetric, so the middle is tick 2047 and degrees are the joint's angle
            rmin, rmax = int(math.floor(ZERO_TICK - span)), int(math.ceil(ZERO_TICK + span))
        out[name] = MotorCalibration(id=motor.id, drive_mode=0, homing_offset=0, range_min=rmin, range_max=rmax)
    return out


class SO101Sim(SO101Desk):
    config_class = SO101SimConfig
    name = "so101_sim"

    def __init__(self, config: SO101SimConfig, world: SimWorld | None = None):
        super().__init__(config)  # the desk's: a Feetech bus on no port, replaced below
        objects = tomllib.loads(Path(config.scene).read_text()).get("object", []) if config.scene else []
        self.world = world or SimWorld(CAMERA_CALIB, start=rest_pose(), objects=objects)
        if not self.calibration:
            self.calibration = ideal_calibration(self.world, self.bus.motors)
            self._save_calibration()
            logger.info("so101_sim: an ideal calibration written to %s", self.calibration_fpath)
        self.bus = SimBus(self.world, self.bus.motors, calibration=self.calibration)
        # The motors as calibrated (their registers hold it), so connect() asks nothing.
        for name, cal in self.calibration.items():
            regs = self.bus._regs[self.bus.motors[name].id]
            regs[ADDR["Min_Position_Limit"]], regs[ADDR["Max_Position_Limit"]] = cal.range_min, cal.range_max
            regs[ADDR["Homing_Offset"]] = cal.homing_offset
        SimCamera.world = self.world  # a camera remade after a stall (robot_bridge) finds it too
        self.cameras = {"wrist": SimCamera(SimCameraConfig(name="wrist"), self.world)}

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
