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

"""calibration/self_calibrate.py end to end on a simulated brand-new arm: the motors' factory
offsets unknown, the joints' ends past the URDF's limits and off-centre (as found on this arm,
Oct 29), the rest pose placed a few degrees off by eye. The Pi side is web_server's auto-mode
simulation (test_auto_control.Sim), its units following whatever calibration was last written."""

import pytest
from test_auto_control import Sim

from gemma_bot.brain.arm import IK_ARM_JOINTS
from gemma_bot.brain.calibration import self_calibrate as sc
from gemma_bot.brain.client import RobotError
from gemma_bot.models.joint_angles import GRIPPER, URDF_LIMITS_DEG, JointAngles

RES = 4096
TPD = RES / 360.0
# True angle (the URDF's) of each joint's two ends; the gripper's in degrees open.
ENDS = {
    "arm_shoulder_pan": (-113.0, 115.6),
    "arm_shoulder_lift": (-106.0, 102.2),
    "arm_elbow_flex": (-101.0, 96.4),
    "arm_wrist_flex": (-100.0, 94.4),
    "arm_wrist_roll": (-150.0, 172.6),
    GRIPPER: (0.0, 100.0),
}
# Where the motors' ticks sit at each joint's true zero (a new arm: anywhere on the turn).
ZERO_TICK = {
    "arm_shoulder_pan": 2900,
    "arm_shoulder_lift": 1500,
    "arm_elbow_flex": 2200,
    "arm_wrist_flex": 1800,
    "arm_wrist_roll": 2100,
    GRIPPER: 1300,
}
REST_ERROR = {
    "arm_shoulder_pan": -3.0,
    "arm_shoulder_lift": 2.0,
    "arm_elbow_flex": -4.0,
    "arm_wrist_flex": 2.5,
    "arm_wrist_roll": 4.0,
    GRIPPER: 0.0,
}


class NewArm:
    """robot.Robot's calls used by self_calibrate, on a Sim whose units follow the motors'
    calibration: Feetech's Present = (Actual - Homing_Offset) mod 4096."""

    def __init__(self):
        rest = sc.REST
        self.true = {j: rest[j] + REST_ERROR[j] for j in rest}  # where the arm is placed
        self.calib = {
            j: {"homing_offset": 0, "range_min": 0, "range_max": RES - 1, "drive_mode": 0} for j in self.true
        }
        self.state = "provisional"  # the server's uncalibrated start
        self.saved = None
        self.sim = None
        self._resync()

    def actual(self, joint, true_deg):
        return ZERO_TICK[joint] + true_deg * TPD

    def _units(self, joint, actual):
        c = self.calib[joint]
        present = (actual - c["homing_offset"]) % RES
        span = c["range_max"] - c["range_min"]
        if joint == GRIPPER:
            return (present - c["range_min"]) / span * 100.0
        return (present - c["range_min"]) / span * 200.0 - 100.0

    def _true(self, joint, units):
        """Inverse of _units: the true angle of a reading (the arm's travel never wraps here)."""
        c = self.calib[joint]
        span = c["range_max"] - c["range_min"]
        frac = units / 100.0 if joint == GRIPPER else (units + 100.0) / 200.0
        present = c["range_min"] + frac * span
        actual = (present + c["homing_offset"]) % RES
        return ((actual - ZERO_TICK[joint]) / TPD + 180.0) % 360.0 - 180.0

    def _resync(self):
        if self.sim is not None:
            self.true = {j: self._true(j, u) for j, u in self.sim.pos.items()}
        units = {j: self._units(j, self.actual(j, t)) for j, t in self.true.items()}
        angles = JointAngles(self.calib, RES)
        self.sim = Sim(start=units, angles=angles)
        for j, (lo, hi) in ENDS.items():
            a, b = self._units(j, self.actual(j, lo)), self._units(j, self.actual(j, hi))
            self.sim.walls[j] = (min(a, b), max(a, b))

    def status(self):
        return self.sim.auto.status(dict(self.sim.pos))

    def calibration(self):
        return {
            "motor_resolution": RES,
            "joints": {j: dict(c) for j, c in self.calib.items()},
            "state": self.state,
        }

    def write_calibration(self, joints, save, relax_s=0.0):
        self.true = {j: self._true(j, u) for j, u in self.sim.pos.items()}
        for j, c in joints.items():
            assert abs(c["homing_offset"]) <= 2047 and 0 <= c["range_min"] < c["range_max"] <= RES - 1
            self.calib[j].update(c)
        self.sim = None
        self._resync()
        self.state = "calibrated" if save else "provisional"
        self.saved = self.calibration()["joints"] if save else self.saved
        return {"ok": True}

    def run(self, cmd, timeout=60.0):
        self.sim.submit(cmd)
        st = self.sim.run_until_done()
        if st["state"] != "done":
            raise RobotError(f"{cmd['cmd']} {st['state']}: {st['reason']}", st)
        return st

    def gripper(self, pos, speed=None, squeeze=None):
        return self.run({"cmd": "gripper", "pos": pos, "speed": speed})

    def joints(self, targets, speed=None, z_min=None):
        return self.run({"cmd": "joints", "targets": targets, "speed": speed, "z_min": z_min})


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "STATE", tmp_path / "self_calibration.json")


def test_every_end_has_a_clear_pose_to_probe_from():
    for j in sc.ORDER:
        for d in (-1, 1):
            pose = sc.probe_pose(j, d)
            assert all(URDF_LIMITS_DEG[k][0] <= pose[k] <= URDF_LIMITS_DEG[k][1] for k in IK_ARM_JOINTS)


def test_the_provisional_offsets_read_rest_and_wrap_into_the_register():
    calib = {"arm_elbow_flex": {"homing_offset": 2000, "range_min": 0, "range_max": RES - 1, "drive_mode": 0}}
    # Reads 150 deg: actual = 2047 + 1707 + 2000 = 5754, i.e. 1658 on the turn.
    new = sc.provisional_calibration(calib, {"arm_elbow_flex": 150.0}, {"arm_elbow_flex": 81.29})
    off = new["arm_elbow_flex"]["homing_offset"]
    assert abs(off) <= 2047
    assert (5754 - off) % RES == round(2047 + 81.29 * TPD)



def test_a_kept_joint_keeps_its_zero_and_only_its_range_opens():
    # The pan's zero, measured by drive_test.py: not re-placed from wherever it was left at rest.
    calib = {"arm_shoulder_pan": {"homing_offset": 1795, "range_min": 683, "range_max": 3365, "drive_mode": 0}}
    new = sc.provisional_calibration(calib, {"arm_shoulder_pan": -3.4}, keep=("arm_shoulder_pan",))
    assert new["arm_shoulder_pan"] == {"homing_offset": 1795, "range_min": 0, "range_max": RES - 1}

def test_a_new_arm_calibrates_itself(state):
    robot = NewArm()
    sc.bootstrap(robot)
    rest_read = robot.status()["joints"]
    assert all(abs(rest_read[j] - sc.REST[j]) < 0.2 for j in IK_ARM_JOINTS)
    for j in sc.ORDER:
        ends = sc.probe_joint(robot, j)
        assert ends["-"] < ends["+"]
    sc.write(robot, dry_run=False)
    assert robot.state == "calibrated" and robot.saved
    read = robot.status()["joints"]
    angles = JointAngles(robot.calib, RES)
    for j in IK_ARM_JOINTS:
        lo, hi = ENDS[j]
        # The zero from the ends' midpoint is off by how far the ends aren't centred on the
        # URDF's; pan and roll keep the rest placement's error.
        expect = -(lo + hi) / 2 if j in sc.ZERO_FROM_ENDS else -REST_ERROR[j]
        err = read[j] - robot.true[j]
        assert abs(err - expect) < 0.5, (j, err, expect)
        # The range: the ends (as now read) less the back-off, clipped to the URDF's.
        ulo, uhi = URDF_LIMITS_DEG[j]
        want = (max(ulo, lo + err + sc.PROBE_BACKOFF_DEG), min(uhi, hi + err - sc.PROBE_BACKOFF_DEG))
        assert angles.limits(j) == pytest.approx(want, abs=1.0), j
    assert abs(read[GRIPPER] - robot.true[GRIPPER]) < 0.5  # closed reads 0
    assert angles.limits(GRIPPER)[1] == pytest.approx(100.0 - sc.PROBE_BACKOFF_DEG, abs=0.5)


def test_on_a_desk_the_shoulder_lifts_zero_comes_from_its_back_end(state, monkeypatch, capsys):
    # Nov 15: the SO-101 on a desk, the table at its base: no pose sweeps the shoulder lift to its
    # forward end clear of it. That end isn't probed; its zero puts the back end at the URDF's
    # limit there, its range the URDF's on that side.
    probe_pose = sc.probe_pose
    monkeypatch.setattr(sc, "probe_pose", lambda j, d, floor_z=0.0: probe_pose(j, d, 0.0))
    monkeypatch.setattr(sc, "over_the_table", lambda *a: None)  # a table too high even for that
    robot = NewArm()
    sc.bootstrap(robot)
    for j in sc.ORDER:
        ends = sc.probe_joint(robot, j)
        assert ("+" in ends) == (j != "arm_shoulder_lift"), (j, ends)
    assert "arm_shoulder_lift + end not probed" in capsys.readouterr().out
    sc.write(robot, dry_run=False)
    assert robot.state == "calibrated"
    read, j = robot.status()["joints"], "arm_shoulder_lift"
    ulo, uhi = URDF_LIMITS_DEG[j]
    lo, _ = ENDS[j]
    assert abs((read[j] - robot.true[j]) - (ulo - lo)) < 0.5  # the back end now reads the URDF's limit
    assert JointAngles(robot.calib, RES).limits(j)[1] == pytest.approx(uhi, abs=1.0)
    # Written again (Nov 15: the motor limits clipped to the URDF): the same calibration, the ends
    # read in the provisional one, not the one the first write saved.
    first = {k: dict(v) for k, v in robot.calib.items()}
    sc.write(robot, dry_run=False)
    assert robot.calib == first


def test_on_a_desk_the_shoulder_lifts_forward_end_is_found_with_the_elbow_open(state, monkeypatch):
    # Jan 1 2027, the owner's idea: the elbow opened and the wrist up, the end itself clears the table.
    probe_pose = sc.probe_pose
    monkeypatch.setattr(sc, "probe_pose", lambda j, d, floor_z=0.0: probe_pose(j, d, 0.0))
    monkeypatch.setattr(sc, "DEFAULT_FLOOR_Z_M", 0.0)
    over = sc.over_the_table
    monkeypatch.setattr(sc, "over_the_table", lambda j, d, floor_z, back: over(j, d, 0.0, back))
    robot = NewArm()
    sc.bootstrap(robot)
    for j in sc.ORDER:
        assert set(sc.probe_joint(robot, j)) == {"-", "+"}, j
    sc.write(robot, dry_run=False)
    j = "arm_shoulder_lift"
    err = robot.status()["joints"][j] - robot.true[j]
    assert abs(err + sum(ENDS[j]) / 2) < 0.5  # from both ends' middle


def test_the_forward_sweep_stays_over_the_table():
    pose, end = sc.over_the_table("arm_shoulder_lift", +1, 0.0, -104.6)
    assert end == pytest.approx(-104.6 + sc.LIFT_TRAVEL_DEG) and pose["arm_elbow_flex"] == -95.0
    assert sc.over_the_table("arm_shoulder_lift", +1, 0.015, -104.6) is None  # a table higher than the base
    assert sc.over_the_table("arm_shoulder_lift", +1, 0.0, None) is None
    assert sc.over_the_table("arm_elbow_flex", +1, 0.0, -100.0) is None


def test_a_joint_short_of_the_urdf_is_probed_again_then_kept(state, monkeypatch, capsys):
    monkeypatch.setitem(ENDS, "arm_wrist_roll", (-150.0, 120.0))  # a cable stops it early
    robot = NewArm()
    sc.bootstrap(robot)
    sc.probe_joint(robot, GRIPPER)
    capsys.readouterr()
    ends = sc.probe_joint(robot, "arm_wrist_roll")
    assert "again at torque 0.30" in capsys.readouterr().out
    assert abs(ends["+"] - (120.0 - REST_ERROR["arm_wrist_roll"])) < 1.0  # read from the rest placement


def test_rest_is_clipped_to_the_joints_limits(monkeypatch):
    # Nov 4: the move to rest before a correction's write asked the elbow for 94.4 deg, past its
    # calibrated end (91.8), and the Pi refused it, stopping the run.
    class C:
        def limits(self, j):
            return (-96.8, 91.8) if j == "arm_elbow_flex" else (-180.0, 180.0)

    monkeypatch.setattr(sc.Calibration, "from_robot", staticmethod(lambda robot: C()))
    pose = sc.rest_within_limits(None)
    assert pose["arm_elbow_flex"] == 91.8 and pose["arm_wrist_flex"] == sc.REST["arm_wrist_flex"]


@pytest.fixture
def full_turn_roll(state, monkeypatch):
    """A wrist roll with no stop (upstream LeRobot's SO-101, Jan 2026): no wall to find."""
    monkeypatch.setattr(sc, "FULL_TURN", ("arm_wrist_roll",))
    monkeypatch.delitem(ENDS, "arm_wrist_roll")
    robot = NewArm()
    sc.bootstrap(robot)
    for j in sc.ORDER:
        if j != "arm_wrist_roll":
            sc.probe_joint(robot, j)
    return robot


def test_a_full_turn_joint_is_never_probed(full_turn_roll):
    with pytest.raises(RobotError, match="no stop to probe"):
        sc.probe_joint(full_turn_roll, "arm_wrist_roll")


def test_a_full_turn_joint_is_zeroed_at_rest_with_the_urdfs_range(full_turn_roll):
    robot, j = full_turn_roll, "arm_wrist_roll"
    sc.write(robot, dry_run=False)
    assert robot.state == "calibrated"
    assert JointAngles(robot.calib, RES).limits(j) == pytest.approx(URDF_LIMITS_DEG[j], abs=0.5)


def test_rest_is_a_goal_the_executor_takes():
    for j in IK_ARM_JOINTS:
        lo, hi = URDF_LIMITS_DEG[j]
        assert lo <= sc.REST[j] <= hi


def test_the_gripper_is_probed_where_the_arm_lies(state, monkeypatch):
    """On a table the move to REST can be refused as too low (Jan 1 2027): the gripper needs none."""
    pi = NewArm()
    sc.bootstrap(pi)

    def refused(arm, pose, what):
        raise sc.PlanError(f"{what}: the arm would pass 0 mm above the floor")

    monkeypatch.setattr(sc, "_move", refused)
    assert set(sc.probe_joint(pi, GRIPPER)) == {"-", "+"}


def test_folding_between_probes_falls_back_to_the_rest_held_above_the_table(monkeypatch):
    went = []

    class OnATable:
        def named(self, name):
            return {"arm_elbow_flex": 78.0}

    def move(arm, pose, what):
        if pose is sc.REST:
            raise sc.PlanError("0 mm above the floor")
        went.append(pose)

    monkeypatch.setattr(sc, "_move", move)
    monkeypatch.setattr(sc.prm, "ROBOT_REST", {"arm_elbow_flex": 90.0})
    sc._fold(OnATable(), "back to rest")
    assert went == [{"arm_elbow_flex": 78.0}]
    monkeypatch.setattr(sc.prm, "ROBOT_REST", {})
    with pytest.raises(sc.PlanError):
        sc._fold(OnATable(), "back to rest")
