"""The AgileX PiPER's 6-joint chain, with the Pika gripper's TCP.

The joint origins are the bodies of MuJoCo Menagerie's agilex_piper/piper.xml (commit 71f066ad,
derived from AgileX's Piper_ros URDF), link1 to link6, each joint about its body's +Z at the
body's origin. Its zeros are piper_sdk's: dual-piper-teleop drove the real arm with this model's
IK and the camera fit closed to 0.73 px / 1.9 mm (Oct 23) with only J5 offset in software.

The TCP is the Pika's jaw-pad centre, 0.175 m along link6's +Z from the flange (dual-piper-teleop
configs/llm-real.yaml tcp_offset_m: AgileX's pika_ros URDF and the finger mesh, fingers at
81.5 mm, pads ~94 mm further; the tips 0.190). Its axes are link6's: the Pika's fingers slide
along link6's Y (the Menagerie fingers' slide axes, link7/link8), so +Y is across the jaws, as
chain.py's TCP frame wants, and +Z is the approach.

Limits (radians): the model's ranges, cut to the arm's own stored limits where those are tighter
(Cereb docs/roadmap.md, firmware S-V1.7-3: J4 +/-100 deg) and to dual-piper-teleop's J6 +/-120 deg
(the app's clamp; the arm allows +/-180).
"""

from __future__ import annotations

import math

from gemma_bot.models.chain import Chain, mjcf_transform

JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6"]

# (pos, quat wxyz) of link1..link6 in their parents, piper.xml.
_BODIES = [
    ((0.0, 0.0, 0.123), (0.707105, 0.0, 0.0, -0.707108)),  # link1 (joint1)
    ((0.0, 0.0, 0.0), (0.499998, 0.5, -0.500002, -0.5)),  # link2 (joint2)
    ((0.28358, 0.028726, 0.0), (0.998726, 0.0, 0.0, 0.0504536)),  # link3 (joint3)
    ((-0.24221, 0.068514, 0.0), (0.544767, -0.544769, -0.450809, 0.450808)),  # link4 (joint4)
    ((0.0, 0.0, 0.0), (0.707105, 0.707108, 0.0, 0.0)),  # link5 (joint5)
    ((0.0, 0.091, 0.0014165), (0.0, 0.0, -0.707105, -0.707108)),  # link6 (joint6)
]
TCP_OFFSET_M = 0.175  # flange to the Pika's pad centre, along link6 +Z
TIP_OFFSET_M = 0.190  # flange to the Pika's finger tips

JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "j1": (-2.618, 2.618),
    "j2": (0.0, 3.14),
    "j3": (-2.697, 0.0),
    "j4": (-math.radians(100.0), math.radians(100.0)),
    "j5": (-1.22, 1.22),
    "j6": (-math.radians(120.0), math.radians(120.0)),
}

CHAIN = Chain(JOINT_NAMES, [mjcf_transform(p, q) for p, q in _BODIES], mjcf_transform((0.0, 0.0, TCP_OFFSET_M)),
              JOINT_LIMITS, free_yaw=True)
