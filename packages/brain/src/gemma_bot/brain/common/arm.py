#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Arm planning on the Mac: IK, straight-line end-effector paths, named poses, arm reset.

Plans become joint-space trajectories in degrees (gemma_bot.models.joint_angles: arm joints from
the homing tick, the URDF's zero; the gripper's opening from closed), checked against the same
joint limits as the Pi (the robot's recorded range clipped to the URDF's, from
/auto/calibration), that the Pi only validates and plays back (web_server/auto_control.py).

Frames: the arm base frame of so101_kinematics, metres: +X forward, +Y left, +Z up. The
TCP's local +Z is the gripper's approach direction.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from gemma_bot.brain import params as prm
from gemma_bot.models import arm_models
from gemma_bot.models.joint_angles import JointAngles

logger = logging.getLogger(__name__)
# The executor's refusal of a trajectory whose first segment is too fast from its own targets
# (gemma_bot.lekiwi.auto_control._check_trajectory).
NOT_FROM_HERE = "does the first waypoint start near the current pose"

# This robot's arm (configs/<robot>/robot.toml [arm] model): the SO-101 (LeKiwi, the desk arm) or
# another (arm_models: the PiPER). Its chain stands in for so101_kinematics' module as `kin`.
ARM = arm_models.get(prm.ARM_MODEL)
kin = ARM.kin
JAW_TIP_OFFSET_M = ARM.jaw_tip_offset_m
MAX_JOINT_SPEED = ARM.max_joint_speed_dps
IK_ARM_JOINTS = ARM.joints
GRIPPER = ARM.gripper

# Named poses, degrees. "rest" is the folded stow pose (RobotBridge's ARM_NEUTRAL_POS, what the
# gamepad's reset button uses); "ready" is the URDF's zero pose (every joint 0: the arm straight
# out forward, the TCP 39 cm out and 23 cm above the arm base), as the Pi's cartesian jog's
# CARTESIAN_READY_POSE. Until Nov 4 "ready" was LeRobot's old normalized 0 (the middle of an Oct 28
# calibration's ranges) in degrees, 10 cm higher and tilted up; from either seed the planner
# reaches the same hover and scene poses (within 0.09 deg, Nov 4 check). Until Oct 29 both were
# in normalized units; rest is that physical pose, converted with the Oct 28 calibration.
# Another arm's are its model's (arm_models: "ready" the PiPER's view pose, its zero pose folded).
NAMED_POSES: dict[str, dict[str, float]] = {"rest": dict(ARM.rest), "ready": dict(ARM.ready)}
# The commanded rest holds the elbow this much less folded than where the arm lies when set down
# (LeKiwi, Oct 30: lies at 94.4, held at 81.29), so it doesn't press into what it lies on.
REST_HOLD_ELBOW_DEG = 94.4 - 81.29

# Waypoint spacing along a straight-line move. Joint-space interpolation between waypoints
# 1 cm apart stays within ~2 mm of the line. With an orientation in the target, a 5-joint
# arm never meets the IK tolerance exactly, so each solve runs its whole iteration budget:
# IK_ITERS warm-started from the previous waypoint, IK_RETRY_ITERS only when that wasn't
# enough. ~55 ms for a 27-waypoint path on an M1 Pro.
EE_STEP_M = 0.01
EE_ROT_STEP_DEG = 10.0  # convention: a straight-line move's steps also no larger than this in pitch or roll
IK_ITERS = 10
IK_RETRY_ITERS = 60
IK_POS_TOL_M = 0.005
IK_ROT_TOL_DEG = 6.0
DEFAULT_EE_SPEED = 0.04  # m/s
EE_ACCEL_MPS2 = 0.15  # straight-line moves speed up and slow down at this rate
# Joint-space moves through free space (direct pose changes, reset), deg/s: under the Pi's
# 60 deg/s cap with room for its smoothstep (1.5x peak over average: the Pi caps the average
# at 40). Was 35 units/s (31-53 deg/s).
FREE_JOINT_SPEED = min(35.0, 0.9 * MAX_JOINT_SPEED / 1.5)  # an arm with a lower cap (the PiPER's 17 deg/s): under it
# A body keep-out for the clearance check: arm points past the elbow may not come back over
# the robot (x below BODY_FRONT_X in the arm base frame) lower than BODY_TOP_Z. Observed, not
# derived (Oct 31): consistent with the front camera at the base's front (8.5 cm out, calibrated)
# and with floor touches at 18 cm reaching the floor; it doesn't know a raised part the folded
# gripper rests on (~20 cm out, 2 cm up) or that the wrist-flex probe met (~15 cm, 5 cm up).
BODY_FRONT_X_M = prm.BODY_FRONT_X_M.value  # this robot's (configs/<robot>/robot.toml [body])
BODY_TOP_Z_M = prm.BODY_TOP_Z_M.value
MAX_EE_SPEED = 0.08
# Joint speed budget for planned paths, below the Pi's hard cap so a plan is never refused
# for a rounding-level overshoot.
PLAN_JOINT_SPEED = 0.9 * MAX_JOINT_SPEED
# Within this (degrees, every joint) of a named pose counts as being at it.
AT_POSE_DEG = 3.0
# Height the TCP is lifted to before reset() swings the arm home.
RESET_SAFE_Z_M = 0.10
# Floor height (jaw tips at contact) in the arm base frame: the floor touches' TCP at contact
# (-0.1046 m, Oct 30, calibrate_all.py under the self-calibrated zeros) minus JAW_TIP_OFFSET_M
# (6.3 mm, the URDF's jaws). It was -0.1065 (TCP -0.0968 under the hand calibration, 9.7 mm). The
# brain takes the floor from data/ (brain/geometry.py); this is only the Arm's default.
DEFAULT_FLOOR_Z_M = prm.DEFAULT_FLOOR_Z_M.value  # this robot's (configs/<robot>/robot.toml [body])
# Every point of the arm (joint frames, TCP, jaw tips) stays this far above the floor on a
# free move; only grasp descents (which pass their own z_min) go closer.
FLOOR_CLEARANCE_M = 0.02
# JAW_TIP_OFFSET_M (the jaw tips' reach past the TCP): measured, defined once in
# web_server/auto_control.py, where the Pi's floor guard uses it too.
CLEARANCE_SAMPLES = 40
# A planned joint stays this far (degrees) inside its limits (was 1 unit: 0.9-1.5 deg); the Pi
# accepts up to the limits themselves.
JOINT_LIMIT_MARGIN_DEG = 1.5


class PlanError(ValueError):
    """No safe plan; nothing was sent to the robot."""


class Calibration(JointAngles):
    """This robot's joint calibration (the Pi's /auto/calibration) as gemma_bot.models.joint_angles
    reads it: degrees from the homing tick (the URDF's zero; the recorded range's midpoint, used
    until Oct 27, leaned the model's "straight down" ~26-30 deg), the joint limits, and, for
    data recorded in LeRobot's normalized units (teleop demos), to_deg()."""

    described: dict[str, tuple[float, float]] | None = None  # an arm in degrees already: its limits

    @classmethod
    def from_robot(cls, robot) -> Calibration:
        d = getattr(robot, "description", None)
        if d is not None and d.arm_model != ARM.name:
            raise PlanError(f"the robot's arm is {d.arm_model!r}, this robot's config plans for {ARM.name!r} (robot.toml [arm] model)")
        if ARM is not arm_models.SO101:
            return cls.for_model(d)
        c = robot.calibration()
        return cls(c.get("joints"), c.get("motor_resolution", 4096))

    @classmethod
    def for_model(cls, description=None) -> Calibration:
        """An arm whose executor speaks degrees (the PiPER): its limits as the robot describes
        them, or its model's offline."""
        c = cls(None)
        if description is not None:
            c.described = {j.name: (j.min_deg, j.max_deg) for j in description.joints}
            if description.gripper is not None:
                c.described[description.gripper.name] = (description.gripper.min_deg, description.gripper.max_deg)
        else:
            c.described = {**ARM.limits_deg(), GRIPPER: (0.0, ARM.gripper_max or 0.0)}
        return c

    def to_deg(self, joint: str, units: float) -> float:
        return units if self.described is not None else super().to_deg(joint, units)

    def to_units(self, joint: str, deg: float) -> float:
        return deg if self.described is not None else super().to_units(joint, deg)

    def limits(self, joint: str) -> tuple[float, float]:
        if self.described is not None:
            return self.described.get(joint, (-math.inf, math.inf))
        return super().limits(joint)

    def q(self, joints_deg: dict[str, float]) -> np.ndarray:
        """Joint angles (radians, the arm model's order) from joints in degrees."""
        return np.radians([joints_deg[j] for j in IK_ARM_JOINTS])

    def fk(self, joints_deg: dict[str, float]) -> np.ndarray:
        return kin.forward_kinematics(self.q(joints_deg))

    def from_units(self, joints_units: dict[str, float]) -> dict[str, float]:
        """Joints recorded in normalized units (a LeRobot dataset) in degrees."""
        return {j: self.to_deg(j, v) for j, v in joints_units.items()}


def arm_points(q: np.ndarray) -> np.ndarray:
    """(N, 3) points along the arm for clearance checks: each joint frame's origin, the TCP,
    and the jaw tips, in the arm base frame."""
    t = np.eye(4)
    pts = []
    for origin, qi in zip(kin._ORIGIN_TRANSFORMS, q, strict=True):
        rz = np.eye(4)
        rz[:3, :3] = kin._rotz(qi)
        t = t @ origin @ rz
        pts.append(t[:3, 3].copy())
    tcp = t @ kin._TCP_TRANSFORM
    pts += [tcp[:3, 3], tcp[:3, 3] + JAW_TIP_OFFSET_M * tcp[:3, 2]]
    return np.array(pts)



def held_rest(lying: dict[str, float], floor_z: float) -> dict[str, float]:
    """The planner's rest for an arm that lies on its own floor (the desk arm on its table): the
    elbow REST_HOLD_ELBOW_DEG less folded than where it lies, and further, a degree at a time,
    until every point of the arm clears the executor's floor guard (Nov 15: held 13 deg up, the
    desk arm's jaws were 2.4 cm over the table, under the guard's 2.6)."""
    guard = floor_z + FLOOR_CLEARANCE_M + JAW_TIP_OFFSET_M
    pose = {j: lying[j] for j in IK_ARM_JOINTS}
    pose["arm_elbow_flex"] -= REST_HOLD_ELBOW_DEG
    while arm_points(np.radians([pose[j] for j in IK_ARM_JOINTS]))[:, 2].min() < guard:
        pose["arm_elbow_flex"] -= 1.0
    return pose


if prm.ROBOT_REST and ARM is arm_models.SO101:  # an SO-101 whose arm lies elsewhere (configs/<robot>/robot.toml [rest]: the desk's table)
    NAMED_POSES["rest"] = held_rest(prm.ROBOT_REST, DEFAULT_FLOOR_Z_M)

def lowest_on_segment(calib: Calibration, a: dict[str, float], b: dict[str, float]) -> float:
    """Lowest z of any arm point along the joint-space line from a to b (the geometric path of
    both a "joints" move and a trajectory segment)."""
    lo = math.inf
    for i in range(CLEARANCE_SAMPLES + 1):
        s = i / CLEARANCE_SAMPLES
        q = calib.q({j: a[j] + (b[j] - a[j]) * s for j in IK_ARM_JOINTS})
        lo = min(lo, float(arm_points(q)[:, 2].min()))
    return lo


# The tool's reachable orientations, shared with the gamepad's IK jog (chain.py).
tool_orientation = kin.tool_orientation
tool_pitch_roll = kin.tool_pitch_roll


def plan_ee_line(
    calib: Calibration,
    start: dict[str, float],
    goal_xyz,
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    speed: float = DEFAULT_EE_SPEED,
    z_min: float = -0.05,
) -> tuple[list[dict[str, float]], list[float]]:
    """A straight TCP line from the pose of `start` (joints in degrees) to goal_xyz, as a
    trajectory: (waypoints, durations). Every waypoint is solved by IK and checked (position
    error, joint limits, z_min). With pitch_deg, the orientation is interpolated in pitch and
    roll toward it (each waypoint facing its own azimuth), never by a free rotation blend,
    which a 5-joint arm can't follow; without it the start orientation is held."""
    goal = np.asarray(goal_xyz, dtype=float)
    speed = max(0.005, min(MAX_EE_SPEED, speed))
    if goal[2] < z_min:
        raise PlanError(f"goal z {goal[2]:.3f} m is below z_min {z_min:.3f} m")
    q = calib.q(start)
    pose0 = kin.forward_kinematics(q)
    p0 = pose0[:3, 3]
    if pitch_deg is not None:
        pr0 = np.array(tool_pitch_roll(pose0[:3, :3], p0[0], p0[1]))
        pr1 = np.array([pitch_deg, roll_deg or 0.0])
        pr1[1] = pr0[1] + (pr1[1] - pr0[1] + 180.0) % 360.0 - 180.0  # shortest roll turn
        weight = 0.5
    else:
        weight = 0.05
    n = max(1, math.ceil(float(np.linalg.norm(goal - p0)) / EE_STEP_M))
    if pitch_deg is not None:
        # A turn in place has no length: in one IK step a 126 deg wrist roll stopped 8 deg short
        # ("goal orientation unreachable", Nov 5: a brick at +54 deg); in EE_ROT_STEP_DEG steps
        # each solve starts near its answer.
        n = max(n, math.ceil(float(np.max(np.abs(pr1 - pr0))) / EE_ROT_STEP_DEG))
    prev = {j: start[j] for j in IK_ARM_JOINTS}
    waypoints, spans = [], []
    for i in range(1, n + 1):
        a = i / n
        target = np.eye(4)
        target[:3, 3] = p0 + (goal - p0) * a
        if pitch_deg is not None:
            target[:3, :3] = tool_orientation(target[0, 3], target[1, 3], *(pr0 + (pr1 - pr0) * a))
        else:
            target[:3, :3] = pose0[:3, :3]
        q_prev = q
        q = kin.inverse_kinematics(q_prev, target, orientation_weight=weight, max_iters=IK_ITERS)
        pose = kin.forward_kinematics(q)
        err = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        if err > IK_POS_TOL_M:
            # Along the way the orientation is a soft goal (only the final one is checked):
            # give position priority before giving up.
            q = kin.inverse_kinematics(q_prev, target, orientation_weight=weight / 3, max_iters=IK_RETRY_ITERS)
            pose = kin.forward_kinematics(q)
            err = float(np.linalg.norm(pose[:3, 3] - target[:3, 3]))
        where = f"{100 * a:.0f}% of the way, at {np.round(target[:3, 3], 3).tolist()}"
        if err > IK_POS_TOL_M:
            raise PlanError(f"no IK solution {where} (position error {1000 * err:.1f} mm)")
        if pose[2, 3] < z_min - 0.002:
            raise PlanError(f"path dips to z {pose[2, 3]:.3f} m below z_min {z_min:.3f} m {where}")
        if pitch_deg is not None and i == n:
            rerr = math.degrees(float(np.linalg.norm(kin.matrix_to_rotvec(pose[:3, :3] @ target[:3, :3].T))))
            if rerr > IK_ROT_TOL_DEG:
                raise PlanError(f"goal orientation unreachable (off by {rerr:.1f} deg)")
        wp = {}
        for j, rad in zip(IK_ARM_JOINTS, q, strict=True):
            deg = math.degrees(float(rad))
            lo, hi = calib.limits(j)
            if not lo + JOINT_LIMIT_MARGIN_DEG <= deg <= hi - JOINT_LIMIT_MARGIN_DEG:
                raise PlanError(f"{j} would hit its limit ({deg:.1f} deg, limits {lo:.1f}..{hi:.1f}) {where}")
            wp[j] = deg
        spans.append(max(abs(wp[j] - prev[j]) for j in IK_ARM_JOINTS))
        waypoints.append(wp)
        prev = wp
    # Timing: a trapezoidal speed profile along the line (accelerate at EE_ACCEL_MPS2 up to
    # `speed`, cruise, decelerate), so short moves aren't padded the way stretching the end
    # segments did; each segment also respects the joint speed budget.
    length = float(np.linalg.norm(goal - p0))
    times = [_trapezoid_time(length * i / n, length, speed, EE_ACCEL_MPS2) for i in range(n + 1)]
    durations = [max(times[i + 1] - times[i], spans[i] / PLAN_JOINT_SPEED, 0.01) for i in range(n)]
    return waypoints, durations


def _trapezoid_time(s: float, length: float, v: float, a: float) -> float:
    """Time to cover distance s of a move of `length` that starts and ends at rest, with
    acceleration a and top speed v (triangular when too short to reach v)."""
    if length <= 0:
        return 0.0
    d_acc = v * v / (2 * a)
    if 2 * d_acc > length:  # never reaches v
        d_acc, v = length / 2, math.sqrt(a * length)
    t_acc = v / a
    if s <= d_acc:
        return math.sqrt(2 * s / a)
    if s <= length - d_acc:
        return t_acc + (s - d_acc) / v
    total = 2 * t_acc + (length - 2 * d_acc) / v
    return total - math.sqrt(2 * max(0.0, length - s) / a)


class Arm:
    """The arm skills the brain uses, on top of robot.Robot's primitives."""

    def __init__(self, robot, calib: Calibration | None = None, floor_z: float = DEFAULT_FLOOR_Z_M, body_check: bool = True):
        self.robot = robot
        # The body keep-out assumes the real calibration (named poses where they really are);
        # offline tests on the uncalibrated mapping turn it off.
        self.body_check = body_check
        self.calib = calib or Calibration.from_robot(robot)
        self.floor_z = floor_z
        # The Pi's TCP floor guard for free moves (it checks the TCP only; check_clear()
        # here checks the whole arm, the jaw tips included).
        self.z_min = floor_z + FLOOR_CLEARANCE_M + JAW_TIP_OFFSET_M

    def check_clear(self, a: dict[str, float], b: dict[str, float], what: str) -> None:
        """Refuse a joint-space move from a to b that brings any arm point within
        FLOOR_CLEARANCE_M of the floor, or any point past the elbow low over the robot body."""
        for i in range(CLEARANCE_SAMPLES + 1):
            q = self.calib.q({j: a[j] + (b[j] - a[j]) * i / CLEARANCE_SAMPLES for j in IK_ARM_JOINTS})
            pts = arm_points(q)[2:]
            if self.body_check and np.any((pts[:, 0] < BODY_FRONT_X_M) & (pts[:, 2] < BODY_TOP_Z_M)):
                raise PlanError(f"{what}: the arm would swing low over the robot body")
        lo = lowest_on_segment(self.calib, a, b)
        # A move that never goes lower than where it starts is allowed even from a low pose
        # (after a missed floor touch every move, even straight up, used to be refused).
        start_lo = float(arm_points(self.calib.q(a))[:, 2].min())
        if lo < self.floor_z + FLOOR_CLEARANCE_M and lo < start_lo - 0.002:
            raise PlanError(
                f"{what}: the arm would pass {1000 * (lo - self.floor_z):.0f} mm above the floor "
                f"(needs {1000 * FLOOR_CLEARANCE_M:.0f} mm)"
            )

    def joint_z_min(self) -> float:
        """The Pi-side floor guard for a joint move from where the arm is now: the usual
        z_min, or a little below the arm's lowest point if it already sits lower (e.g. right
        above the brick, or after a touch). check_clear() makes sure such a move never goes
        lower than where it starts."""
        lowest_now = float(arm_points(self.calib.q(self.targets()))[:, 2].min())
        return min(self.z_min, lowest_now - 0.005)

    def targets(self) -> dict[str, float]:
        """Where the arm is commanded to be (the start of the next plan)."""
        st = self.robot.status()
        return st.get("targets") or st["joints"]

    def tcp(self) -> np.ndarray:
        """Measured TCP pose (4x4) in the arm base frame."""
        return self.calib.fk(self.robot.status()["joints"])

    def move_to(
        self,
        xyz,
        pitch_deg: float | None = None,
        roll_deg: float | None = None,
        speed: float = DEFAULT_EE_SPEED,
        z_min: float | None = None,
    ) -> dict:
        z_min = self.z_min if z_min is None else z_min
        start = self.targets()
        wps, durs = plan_ee_line(self.calib, start, xyz, pitch_deg, roll_deg, speed, z_min)
        in_place = float(np.linalg.norm(np.asarray(xyz, float) - self.calib.fk(start)[:3, 3])) < EE_STEP_M / 10
        if len(wps) == 1 or (in_place and not kin.free_yaw):
            # A turn in place (e.g. a wrist roll): one smoothstepped joint move to where the
            # stepped plan ends, rather than linear segments that start and stop at full speed.
            # Not a turn about the vertical (Chain.free_yaw), which moves every joint: blended in
            # one move a 90 deg turn dipped the PiPER's jaws 3.8 mm, under a low move's guard
            # (refused, sim Nov 19); along the plan's EE_ROT_STEP_DEG steps 0.2 mm.
            return self.robot.joints(wps[-1], speed=FREE_JOINT_SPEED, z_min=z_min)
        try:
            return self.robot.trajectory(wps, durs, z_min=z_min)
        except Exception as e:  # the robot client's RobotError (common/robot.py imports this module)
            if NOT_FROM_HERE not in str(e):
                raise
            # The executor's targets weren't the ones this plan started from (the desk arm, Nov
            # 16-17: three runs' first move refused, "needs 63/121 deg/s"; not reproduced). Once
            # more from its targets as they are now, both logged to find the joint.
            again = self.targets()
            logger.warning("trajectory refused as not starting at the arm (%s); planned from %s, the "
                           "executor now has %s: planning again", e, start, again)
            wps, durs = plan_ee_line(self.calib, again, xyz, pitch_deg, roll_deg, speed, z_min)
            return self.robot.trajectory(wps, durs, z_min=z_min)

    def move_direct(self, xyz, pitch_deg: float, roll_deg: float = 0.0, speed: float = FREE_JOINT_SPEED) -> dict:
        """Go to a TCP pose with one joint-space move from wherever the arm is (e.g. straight
        from rest to above the brick), instead of via "ready" and a straight line. The joint
        target is the IK solution of the straight line from "ready"; the whole sweep is
        clearance-checked (floor and body). Falls back to "ready" + straight line if not clear."""
        goal = plan_ee_line(self.calib, dict(NAMED_POSES["ready"]), xyz, pitch_deg, roll_deg, 0.04, self.z_min)[0][-1]
        cur = self.targets()
        try:
            self.check_clear(cur, {**cur, **goal}, "direct move")
        except PlanError:
            self.pose("ready", speed=speed)
            return self.move_to(xyz, pitch_deg=pitch_deg, roll_deg=roll_deg)
        return self.robot.joints(goal, speed=speed, z_min=self.joint_z_min())

    def move_by(self, dxyz, speed: float = DEFAULT_EE_SPEED, z_min: float | None = None) -> dict:
        """Relative straight-line move, holding the current orientation."""
        p = self.calib.fk(self.targets())[:3, 3]
        return self.move_to(p + np.asarray(dxyz, dtype=float), speed=speed, z_min=z_min)

    def pose(self, name: str, speed: float | None = None) -> dict:
        """Joint-space move to a named pose, refused unless the whole arm clears the floor
        all the way there."""
        if name not in NAMED_POSES:
            raise PlanError(f"unknown pose {name!r}; known: {sorted(NAMED_POSES)}")
        cur = self.targets()
        goal = self.named(name)
        self.check_clear(cur, {**cur, **goal}, f"move to {name}")
        return self.robot.joints(goal, speed=speed, z_min=self.joint_z_min())

    def named(self, name: str) -> dict[str, float]:
        """A named pose within the joints' calibrated limits: a zero correction can leave one a
        fraction past (Nov 15: the desk arm's rest shoulder lift at -100.1, its limit -100.0)."""
        lims = {j: self.calib.limits(j) for j in NAMED_POSES[name]}
        return {j: min(max(v, lims[j][0]), lims[j][1]) for j, v in NAMED_POSES[name].items()}

    def at_pose(self, name: str) -> bool:
        """Whether the arm's targets are within AT_POSE_DEG of a named pose on every joint."""
        cur = self.targets()
        return all(abs(cur[j] - v) < AT_POSE_DEG for j, v in self.named(name).items())

    def reset(self, to: str = "rest", speed: float = FREE_JOINT_SPEED) -> None:
        """Back to a known pose from anywhere: lift the TCP straight up first if it's low (so
        the swing home can't drag the gripper across the floor or the block), then "ready",
        then (to="rest") the folded stow pose, every leg checked for floor clearance before
        anything moves. Slow joint speeds: an outstretched arm loads the shoulder, and a fast
        swing through such a pose trips the Pi's tracking-error abort. The gripper is left
        as it is."""
        if to not in ("rest", "ready"):
            raise PlanError("reset: 'to' must be 'rest' or 'ready'")
        cur = self.targets()
        if self.at_pose(to):
            return  # already there: no lift-and-swing (it used to unfold and refold the arm)
        try:
            # Straight there in one joint move when that sweep clears the floor and the body
            # (from above the brick it does: about 6 cm of clearance, Oct 24 check).
            self.check_clear(cur, {**cur, **self.named(to)}, f"direct move to {to}")
            self.robot.joints(self.named(to), speed=speed, z_min=self.joint_z_min())
            return
        except PlanError:
            pass
        p = self.calib.fk(cur)[:3, 3]
        if p[2] < RESET_SAFE_Z_M:
            # Straight up, as high as the arm can go while holding its orientation (the
            # clearance check on the next leg decides whether that was high enough). From the
            # commanded pose, which may be below the floor guard after a contact.
            # Below where the jaw tips are now: the Pi checks the tips, not the TCP.
            z_min = min(self.z_min, p[2] - JAW_TIP_OFFSET_M - 0.01)
            # Pointing straight down far out, the wrist is near its limit and can't hold that
            # orientation while rising: then lift while tilting the gripper up and pulling in.
            lifts = [([p[0], p[1], z], None) for z in (RESET_SAFE_Z_M, 0.08, 0.06) if z > p[2]]
            lifts += [([p[0] - 0.04, p[1], RESET_SAFE_Z_M], 45.0), ([p[0] - 0.02, p[1], 0.06], 60.0)]
            for goal, pitch in lifts:
                try:
                    self.move_to(goal, pitch_deg=pitch, speed=0.03, z_min=z_min)
                    break
                except PlanError:
                    continue
        self.pose("ready", speed=speed)
        if to == "rest":
            self.pose("rest", speed=speed)
