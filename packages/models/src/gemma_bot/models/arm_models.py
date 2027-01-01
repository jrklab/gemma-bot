"""The arm models the brain and the executors know, by the name a robot gives as its `arm_model`
(/v1/describe): each arm's kinematic chain, its joints' names on the wire, which joint does what,
and the constants both sides plan and enforce with.

    so101_new_calib   the SO-101 (LeKiwi, the desk arm): 5 joints, the jaw in degrees
    so101_paraflex    the SO-101 with the ParaFlex parallel gripper: the same joints, the servo in degrees
    piper             the AgileX PiPER with the Pika gripper: 6 joints, the jaws in mm

One process drives or plans for one arm: the executor takes its model from its embodiment, the
brain from the robot's config (configs/<robot>/robot.toml [arm] model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from gemma_bot.models import piper_kinematics, so101, so101_kinematics, so101_paraflex
from gemma_bot.models.chain import Chain


@dataclass(frozen=True)
class ArmModel:
    name: str
    kin: Chain
    pan: str  # the joint that swings the arm sideways (the look-around scan)
    roll: str  # the joint that spins the gripper about its approach axis
    max_joint_speed_dps: float  # what the executor allows on any joint
    jaw_tip_offset_m: float  # the jaw tips' reach past the TCP along its approach axis
    gripper_units: str  # "deg" (the SO-101's jaw angle) or "mm" (a parallel gripper's opening)
    ready: dict[str, float]  # an IK seed with the arm out in front (degrees by joint)
    rest: dict[str, float]  # folded, out of the way (degrees by joint)
    gripper: str = "arm_gripper"
    gripper_max: float | None = None  # its widest opening in gripper_units (None: from the motor's calibration)
    # Both jaws move, closing on the TCP (the Pika); False: one jaw is fixed at the TCP and the
    # other closes on it (the SO-101), so an object is held with its edge at the TCP.
    parallel_jaws: bool = False
    # Half the jaws' extent across the approach in the closing plane's normal (the TCP's x): tilted,
    # their tips' far corner sits this times cos(pitch) below the tips' centre line. 0: not counted.
    jaw_half_width_m: float = 0.0
    # On Feetech servos, calibrated in ticks (the motors' calibration file; the brain's Calibration
    # reads it from /v1/calibration): the SO-101 with either gripper. False: the executor speaks degrees.
    feetech: bool = False
    stall_thresholds: dict[str, float] = field(default_factory=dict)

    @property
    def joints(self) -> list[str]:
        """The arm's joints on the wire (/v1), base to tip, without the gripper."""
        return [f"arm_{n}" for n in self.kin.JOINT_NAMES]

    def limits_deg(self) -> dict[str, tuple[float, float]]:
        return {f"arm_{n}": (math.degrees(lo), math.degrees(hi)) for n, (lo, hi) in self.kin.JOINT_LIMITS.items()}


SO101 = ArmModel(
    name="so101_new_calib",
    kin=so101_kinematics.CHAIN,
    pan="arm_shoulder_pan",
    roll="arm_wrist_roll",
    max_joint_speed_dps=so101.MAX_JOINT_SPEED,
    jaw_tip_offset_m=so101.JAW_TIP_OFFSET_M,
    gripper_units="deg",
    ready=dict.fromkeys([f"arm_{n}" for n in so101_kinematics.JOINT_NAMES], 0.0),  # the URDF's zero: straight out
    # The folded stow pose (RobotBridge's ARM_NEUTRAL_POS, the gamepad's reset), as the brain's
    # NAMED_POSES had it (arm.py: its history).
    rest={"arm_shoulder_pan": -1.23, "arm_shoulder_lift": -99.77, "arm_elbow_flex": 81.29, "arm_wrist_flex": 52.65,
          "arm_wrist_roll": 88.25},
    feetech=True,
    stall_thresholds=dict(so101.STALL_LOAD_THRESHOLDS),
)

# The SO-101 with ParaFlex (so101_paraflex): the stock arm's joints, speeds, poses and stall
# thresholds; its TCP between the fins, both jaws moving. The gripper stays the servo's angle on the
# wire (the robot's gripper curve turns it into mm, as the stock jaw's).
SO101_PARAFLEX = ArmModel(
    name="so101_paraflex",
    kin=so101_paraflex.CHAIN,
    pan=SO101.pan,
    roll=SO101.roll,
    max_joint_speed_dps=SO101.max_joint_speed_dps,
    jaw_tip_offset_m=so101_paraflex.JAW_TIP_OFFSET_M,
    gripper_units="deg",
    ready=dict(SO101.ready),
    rest=dict(SO101.rest),
    parallel_jaws=True,
    jaw_half_width_m=so101_paraflex.JAW_HALF_WIDTH_M,
    feetech=True,
    stall_thresholds=dict(SO101.stall_thresholds),
)

PIPER = ArmModel(
    name="piper",
    kin=piper_kinematics.CHAIN,
    pan="arm_j1",
    roll="arm_j6",
    # dual-piper-teleop's per-joint cap on the real arm (configs/llm-real.yaml joint_speed_rad_s 0.3),
    # the speed its grasps ran at; the arm itself goes much faster.
    max_joint_speed_dps=math.degrees(0.3),
    jaw_tip_offset_m=piper_kinematics.TIP_OFFSET_M - piper_kinematics.TCP_OFFSET_M,
    gripper_units="mm",
    # The view pose (dual-piper-teleop's view_pose_cm (25, 0, 18) at 60 deg pitch) by this model's IK:
    # the zero pose is folded, a poor seed for reaching out.
    ready={"arm_j1": 0.0, "arm_j2": 56.6, "arm_j3": -54.5, "arm_j4": 0.0, "arm_j5": 63.0, "arm_j6": 0.0},
    # Every joint at 0: the PiPER's own folded pose (the Pika facing forward, its TCP 23 cm out and
    # 22 cm up), where it powers up resting.
    rest=dict.fromkeys([f"arm_{n}" for n in piper_kinematics.JOINT_NAMES], 0.0),
    # The Pika's opening at the arm's full GripperCtrl range (dual-piper-teleop bench-results 5.3: 70 mm
    # commanded read 77.8 mm on the Pika).
    gripper_max=78.0,
    parallel_jaws=True,
    # convention: the simulated Pika's fingers are 16 mm wide (piper_model); the real ones not measured
    jaw_half_width_m=0.008,
)

MODELS = {m.name: m for m in (SO101, SO101_PARAFLEX, PIPER)}


def get(name: str) -> ArmModel:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"no arm model {name!r} (known: {', '.join(MODELS)})") from None
