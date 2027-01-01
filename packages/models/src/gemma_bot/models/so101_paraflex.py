"""The SO-101 with the ParaFlex gripper (FrederikHasecke/paraflex-gripper, Apache-2.0): the same arm
and joints as so101_kinematics, its stock gripper replaced by a parallel-jaw gripper with Fin Ray
TPU fins, driven by the same STS3215 through a rack and pinion. Both jaws move by the same amount,
closing on the TCP.

The numbers are ParaFlex's simulation model (simulation/so101_paraflex.urdf and .xml at PARAFLEX_COMMIT,
built from TheRobotStudio/SO-ARM100@a758567, the revision so101_kinematics came from), measured in
MuJoCo on Dec 11: the fins' extent around its gripper_frame_link at the closed end.
"""

from __future__ import annotations

from gemma_bot.models import so101_kinematics
from gemma_bot.models.chain import Chain, urdf_transform

PARAFLEX_REPO = "FrederikHasecke/paraflex-gripper"
PARAFLEX_COMMIT = "1f6a93697720b8a239140b998c061faa5455a0cc"  # Dec 7 2026, read Dec 11

# gripper_link (wrist_roll's child frame) to the TCP: the URDF's gripper_frame_link, centred
# between the fins 118.8 mm out along the roll axis (the stock gripper's: 98.1 mm, 7.9 mm aside at
# its fixed jaw). Its y axis is the jaws' closing line, as the stock TCP's.
TCP_ORIGIN = ((1.11022e-16, 4.55365e-18, -0.118775), (-3.14159, 9.44069e-16, -3.09291))

# The fins' tips 9.3 mm past the TCP along its approach axis, the fins 23.4 mm wide across the
# closing plane (the README's 23.5); they reach 55 mm up from their tips (the README's free length,
# the fin meshes 46.1 mm behind the TCP).
JAW_TIP_OFFSET_M = 0.0093
JAW_HALF_WIDTH_M = 0.0117
JAW_DEPTH_M = 0.055

# The rack and pinion: each jaw opens by PINION_RADIUS_M per radian of the servo from the closed end
# of its calibration, from JAW_CLOSED_M (the fin holders squeezing the fins into each other) to
# JAW_OPEN_M (a 50 mm gap between the fin tips, measured by ParaFlex's author). The model's gear:
# 86.2361 rad/m; its servo range 0..SERVO_RANGE_RAD (LeRobot's 1279-2780 ticks on the author's arm).
PINION_RADIUS_M = 1.0 / 86.2361
JAW_CLOSED_M = -0.0017
JAW_OPEN_M = 0.025
SERVO_RANGE_RAD = 2.30251


def opening_mm(servo_rad: float) -> float:
    """The gap between the fin tips (mm) at a servo angle from its closed end: 0 where they meet."""
    return max(0.0, 2.0 * 1000.0 * (JAW_CLOSED_M + PINION_RADIUS_M * servo_rad))


CHAIN = Chain(so101_kinematics.JOINT_NAMES, so101_kinematics._ORIGIN_TRANSFORMS, urdf_transform(*TCP_ORIGIN),
              so101_kinematics.JOINT_LIMITS)
