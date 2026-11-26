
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

"""The goals (brain/goals.py) and servo() converging on them, with the true Jacobian off."""

from pathlib import Path

import numpy as np
import pytest
from helpers import (
    SimServo,
    geom,
    jaw_geom,
)

from gemma_bot.brain import goals, params as prm
from gemma_bot.brain.geometry import front_view_margin
from gemma_bot.brain.goals import Detection
from gemma_bot.brain.primitives import Skills

HERE = Path(__file__).resolve().parent


def test_servo_converges_and_stays_in_view():
    sim = SimServo(jaw_geom(), start_err=[0.15, -0.12])
    r = sim.servo("red block", sim.goal)
    assert r.ok, r
    assert sim.goal.done(sim.goal.error(sim.find("", ""), sim), sim)

def test_servo_converges_with_a_30_percent_wrong_jacobian():
    sim = SimServo(jaw_geom(), start_err=[0.10, 0.08], true_scale=1.3)
    assert sim.servo("red block", sim.goal).ok

def test_servo_converges_at_the_gain_with_the_jacobian_30_percent_off_either_way():
    for scale in (0.7, 1.3):
        sim = SimServo(jaw_geom(), start_err=[0.12, -0.10], true_scale=scale)
        r = sim.servo("red block", sim.goal)
        assert r.ok and r.data["looks"] <= 6, (scale, r)

def test_jaw_goal_needs_the_midpoint_teach():
    import pytest

    from gemma_bot.brain.geometry import MissingCalibrationError

    sim = SimServo.__new__(SimServo)
    sim.geom, sim.roll, sim.h = geom(-0.11), 0.0, 0.03
    with pytest.raises(MissingCalibrationError):
        goals.JawGoal().target(sim, 0.03)

def test_angle_goal_rolls_within_the_range_using_the_brick_symmetry():
    class S:
        roll, roll_range = 0.0, (-144.0, 14.0)

    g = goals.AngleGoal()
    # needs +30 or -150: neither fits -144..14; -150 is nearer its end
    assert g.step(np.array([30.0]), S())["roll"] == -144.0
    assert g.step(np.array([-40.0]), S())["roll"] == -40.0
    assert g.done(np.array([10.0]), S()) and not g.done(np.array([20.0]), S())

def test_front_approach_turns_before_it_drives():
    class S:
        geom = geom(-0.11)

    g = goals.FrontApproachGoal()
    turn = g.step(g.error(Detection(box=[0.6, 0.4, 0.7, 0.5]), S()), S())
    assert "roll" in turn and turn["roll"] < 0  # right of straight ahead: turn right (negative)
    u = _straight_ahead_u(S.geom, 0.5)
    drive = g.step(g.error(Detection(box=[u - 0.05, 0.4, u + 0.05, 0.5]), S()), S())
    assert "delta" in drive and drive["delta"][0] > 0


def _straight_ahead_u(geom, v: float) -> float:
    """The image column where a floor point at row v is straight ahead of the arm."""
    us = np.linspace(0.2, 0.8, 601)
    turns = [abs(geom.front_turn_and_distance(geom.front_point((u, v)))[0]) for u in us]
    return float(us[int(np.argmin(turns))])


def test_front_approach_stops_turning_once_a_turn_carries_the_object_across_the_column():
    class S:
        geom = geom(-0.11)

    g = goals.FrontApproachGoal()
    # Oct 28 trial 4: the brick ~1 cm short of the stop, each 3 deg turn carried it across.
    first = np.array([4.0, 0.01])  # turn 4 deg left, 1 cm to drive
    assert not g.done(first, S()) and "roll" in g.step(first, S())
    crossed = np.array([-3.5, 0.01])
    assert g.done(crossed, S())  # close enough; the line-up takes the rest sideways
    # Not yet in range: drive instead of turning back.
    g2 = goals.FrontApproachGoal()
    g2.step(np.array([4.0, 0.2]), S())
    assert "delta" in g2.step(np.array([-3.5, 0.2]), S())


def test_front_approach_is_done_within_the_line_ups_reach_and_aims_just_short():
    class S:
        geom = geom(-0.11)

    g = goals.FrontApproachGoal()
    u = _straight_ahead_u(S.geom, 0.6)

    def box(bottom):
        return Detection(box=[u - 0.02, bottom - 0.05, u + 0.02, bottom])

    far = g.error(box(0.45), S())
    rem = g.remaining(far, S())
    # From far, it stops the view margin short (Oct 29: a 9 cm overshoot lost the brick)...
    margin = front_view_margin(S.geom)
    assert 0.05 < margin < 0.12  # ~9 cm
    assert not g.done(far, S()) and abs(g.step(far, S())["delta"][0] - (rem - margin)) < 1e-9
    # ...and from within the margin, to just inside the line-up's reach.
    close = g.error(box(0.62), S())
    assert g.remaining(close, S()) - prm.REACH_TOL_M.value / 2 <= margin
    assert abs(g.step(close, S())["delta"][0] - (g.remaining(close, S()) - prm.REACH_TOL_M.value / 2)) < 1e-9
    near = g.error(box(0.69), S())  # under a centimetre to go
    assert g.remaining(near, S()) <= prm.REACH_TOL_M.value and g.done(near, S())
    not_yet = g.error(box(0.64), S())  # ~4 cm to go
    assert not g.done(not_yet, S())


def test_beside_goal_aims_left_of_the_taught_spot():
    g = jaw_geom()
    g.grasp_box, g.grasp_target_height = [0.47, 0.70, 0.55, 0.90], prm.GRASP_LIFT_M.value

    class S:
        geom, roll = g, 0.0

    t = goals.BesideGoal().target(S(), prm.GRASP_LIFT_M.value)
    assert np.isclose(t[0], 0.47 - prm.NEXT_GAP_FRACTION.value * 0.08) and np.isclose(t[1], 0.80)

def test_above_goal_converges_on_a_container(monkeypatch):
    monkeypatch.setattr(prm, "demo_place_view", lambda: ([0.15, 0.05, 0.75, 0.80], 0.106))
    goal = goals.AboveGoal()

    class World:
        geom, roll, h = jaw_geom(), 0.0, 0.106
        centre = np.array([0.62, 0.55])

        def height(self):
            return self.h

        def tcp(self):  # servo() logs the TCP at each look
            return np.zeros(3)

        cmd_tcp = tcp

        def move_measured(self, delta):
            return self.move("arm", delta=delta)

        def find(self, obj, cam, angle=False, fast_ok=True):
            u, v = self.centre
            return Detection(box=[u - 0.3, v - 0.35, u + 0.3, v + 0.35])

        def move(self, part, delta=None, roll=None, **kw):
            # the container's rim is nearer the camera than the floor: it moves 1.5x more
            self.centre = self.centre + 1.5 * (self.geom.jacobian(self.h) @ np.asarray(delta[:2]))
            from gemma_bot.brain.primitives import Result

            return Result(True)

        def ev(self, *a, **k):
            pass

        servo = Skills.servo

    w = World()
    assert w.servo("paper cup", goal).ok

def test_round_centre_ignores_where_the_hidden_near_side_ends():
    # two consecutive looks of the still cup (Oct 27), the near side ending at 0.953 and 0.753
    a = goals.round_centre([0.113, 0.025, 0.776, 0.953])
    b = goals.round_centre([0.116, 0.033, 0.784, 0.753])
    assert np.linalg.norm(a - b) < 0.02
    boxes_centre_v = ((0.025 + 0.953) / 2, (0.033 + 0.753) / 2)
    assert abs(boxes_centre_v[0] - boxes_centre_v[1]) > 0.09  # what the box centre did

def test_placed_beside_measures_the_gap_and_level():
    from gemma_bot.brain.goals import placed_beside

    # Beside: the reference's right edge left of the object by about half its width.
    held = [0.45, 0.5, 0.55, 0.7]
    assert placed_beside(held, [0.30, 0.52, 0.40, 0.72])  # gap 0.05 = intended
    assert not placed_beside(held, [0.40, 0.52, 0.50, 0.72])  # overlapping
    assert not placed_beside(held, [0.10, 0.52, 0.20, 0.72])  # far off
    assert not placed_beside(held, [0.30, 0.80, 0.40, 1.0])  # not level


def test_a_far_approach_drives_at_most_one_pi_command_then_looks_again():
    class S:
        geom = geom(-0.11)

    d = goals.FrontApproachGoal().step(np.array([0.0, 2.3]), S())["delta"][0]
    assert abs(d - (prm.BASE_MOVE_MAX_M.value - prm.BASE_STOP_SHORT_M.value)) < 1e-9


def test_an_angle_goal_can_be_tighter_than_a_picks():
    from gemma_bot.brain.params import Param

    assert goals.AngleGoal().done(np.array([10.0]), None)
    assert not goals.AngleGoal(Param(3.0, "RULE", "")).done(np.array([10.0]), None)


def test_the_line_up_drives_the_base_forward_and_back_only():
    # Nov 15 (run 20261115T195651): on 1-3 cm sideways moves the base turned up to 10 deg unseen by
    # odometry, and the line-up overshot every look. Sideways is left to the arm's centring.
    class S:
        geom = geom(-0.11)
        roll = 0.0

        def height(self):
            return 0.10

    g = goals.ReachGoal(plane_h=0.04)
    j = g._jac(S(), 0.10)
    sideways = j @ np.array([0.0, 0.05])  # the object 5 cm to the side, right at the reach point
    assert g.done(sideways, S())  # nothing for the base: the arm takes it
    both = j @ np.array([0.06, 0.04])  # 6 cm short and 4 cm to the side
    assert not g.done(both, S())
    dx, dy = g.step(both, S())["delta"]
    assert dy == 0.0 and dx > 0.0


def _rod(u0: float, u1: float, v: float = 0.5) -> Detection:
    """A dark rod lying across a wooden floor from u0 to u1 (image fractions; past 1 it goes on
    outside the view), its box as the model gives it."""
    import cv2

    from gemma_bot.brain.cameras import IMAGE_PX

    w, h = int(IMAGE_PX[0]), int(IMAGE_PX[1])
    img = np.full((h, w, 3), (90, 130, 170), np.uint8)
    cv2.line(img, (int(u0 * w), int(v * h)), (int(u1 * w), int(v * h)), (20, 20, 20), 14)
    box = [max(0.0, u0 - 0.01), v - 0.02, min(1.0, u1 + 0.01), v + 0.02]
    return Detection(box=box, jpeg=cv2.imencode(".jpg", img)[1].tobytes())


def test_the_jaws_aim_at_the_nearest_point_of_a_rods_middle():
    # Nov 26: a marker's middle lay nearer than the arm reaches, and its every reach was refused;
    # any point of its middle half holds it, the nearest one to the jaws.
    det = _rod(0.2, 0.8)
    near, _ = goals.axis_point(det, np.array([0.1, 0.5]))
    assert near[0] == pytest.approx(0.35, abs=0.02)  # the middle half's near end, not 0.5
    inside, _ = goals.axis_point(det, np.array([0.6, 0.5]))
    assert inside[0] == pytest.approx(0.6, abs=0.02)  # already on it: no move along it


def test_a_rods_end_cut_off_by_the_view_doesnt_bound_where_the_jaws_aim():
    # Nov 25: cut off, its visible middle moved with the camera and the centring chased it.
    p, _ = goals.axis_point(_rod(0.3, 1.2), np.array([0.95, 0.5]))
    assert p[0] > 0.9
