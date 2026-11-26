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

"""What the skills do on a robot without a base or a camera, as its description says (brain/body.py):
no base command is sent, a look is the one view there is, a missing camera's frame is None."""

import numpy as np
import pytest

from gemma_bot import protocol
from gemma_bot.brain import actions, body
from gemma_bot.brain.goals import Detection
from gemma_bot.brain.primitives import Skills

LEKIWI_BASE = protocol.Base(kind="omni", max_speed_mps=0.15, max_turn_dps=45.0, max_move_m=1.0,
                            max_turn_deg=180.0, pos_tol_m=0.01, turn_tol_deg=2.0)


def described(base=LEKIWI_BASE, cameras=("front", "wrist")) -> protocol.Description:
    return protocol.Description(
        protocol=1, embodiment="test", joint_units="deg", arm_model="so101_new_calib",
        joints=[protocol.Joint("arm_shoulder_pan", -110.0, 110.0)], max_joint_speed_dps=60.0,
        heartbeat_timeout_s=1.5, base=base,
        cameras=[protocol.Camera(c, "arm" if c == "wrist" else "body") for c in cameras],
    )


class Robot:
    """Records what reaches the robot."""

    def __init__(self, description=None):
        self.description, self.sent = description, []

    def base(self, **kw):
        self.sent.append(("base", kw))
        return {"result": {"moved": [kw.get("dx", 0.0), kw.get("dy", 0.0), kw.get("dtheta_deg", 0.0)]}}

    def frame(self, cam, after=0.0):
        self.sent.append(("frame", cam))
        return b"\xff\xd8jpeg", after


def _skills(robot):
    sk = Skills.__new__(Skills)
    sk.robot, sk.log = robot, None
    return sk


def test_without_a_description_the_robot_is_lekiwi():
    assert body.has_base(None) and body.has_camera(None, "front") and body.has_camera(None, "wrist")
    assert not body.has_camera(None, "scene")


def test_a_description_says_what_the_robot_has():
    desk = Robot(described(base=None, cameras=("scene", "wrist")))
    assert not body.has_base(desk) and body.has_camera(desk, "scene") and not body.has_camera(desk, "front")
    assert body.has_base(Robot(described())) and body.base_limits(Robot(described())) == LEKIWI_BASE


def test_no_base_command_reaches_a_robot_without_a_base():
    robot = Robot(described(base=None))
    sk = _skills(robot)
    r = sk.move("base", delta=(0.1, 0.0))
    assert not r.ok and "no base to drive" in r.reason
    r = sk.move("base", roll=30.0)
    assert not r.ok and "no base to turn" in r.reason
    assert robot.sent == []


def test_a_missing_cameras_frame_is_none_and_never_asked_for():
    robot = Robot(described(cameras=("wrist",)))
    sk = _skills(robot)
    sk._settle = lambda: None
    assert sk.frame("front") is None
    assert robot.sent == []


class LookSkills:
    """What look_around reads: the robot, a move, a look; no geometry (nothing turns)."""

    def __init__(self, robot, seen):
        self.robot, self.seen_now, self.moves = robot, seen, []

    def move(self, part, **kw):
        self.moves.append((part, kw))
        return actions.Result(True)

    def find(self, obj, cam, fast_ok=True):
        return Detection(box=[0.4, 0.4, 0.6, 0.6]) if self.seen_now else None


def test_without_a_base_a_look_around_is_the_one_view():
    sk = LookSkills(Robot(described(base=None)), seen=True)
    r = actions.look_around(sk, "tennis ball")
    assert r.ok and r.data["turned"] == 0.0 and sk.moves == []
    sk = LookSkills(Robot(described(base=None)), seen=False)
    r = actions.look_around(sk, "tennis ball")
    assert not r.ok and "no base to turn" in r.reason and sk.moves == []


def test_without_a_base_the_pick_is_found_from_the_hover_and_reached_by_the_arm(monkeypatch):
    from gemma_bot.brain import chains

    calls = []
    for name in ("approach", "hover", "line_up", "reach"):
        monkeypatch.setattr(chains.actions, name, lambda *a, _n=name, **k: (calls.append(_n), actions.Result(False, "stop"))[1])
    sk = _skills(Robot(described(base=None)))
    r = chains.pick(sk, "red brick")
    assert calls == ["hover"] and r.data["failed"] == "hover"
    monkeypatch.setattr(chains.actions, "hover", lambda *a, **k: (calls.append("hover"), actions.Result(True))[1])
    calls.clear()
    chains.pick(sk, "red brick")
    assert calls == ["hover", "reach"]  # no approach, no base line-up


class PanSkills:
    """What look_from_hover reads: a geometry for the view's width, the pan's limits, arm moves
    (refused across more than `max_chord_deg` of heading, as a straight line past the arm's base
    is), a look that sees the object only once the hover has panned `found_at` deg."""

    def __init__(self, found_at, max_chord_deg=40.0):
        from helpers import geom

        self.robot, self.geom, self.found_at, self.at = Robot(described(base=None)), geom(-0.11), found_at, 0.0
        self.max_chord, self.moves, self.looks = max_chord_deg, [], []
        self.arm = type("A", (), {"calib": type("C", (), {"limits": staticmethod(lambda j: (-110.0, 110.0))})()})()

    def object_height(self, obj):
        return 0.0114

    def move(self, part, xy=None, **kw):
        import math

        to = math.degrees(math.atan2(xy[1], xy[0]))
        if abs(to - self.at) > self.max_chord:
            return actions.Result(False, "can't move there")
        self.at = to
        self.moves.append(round(to, 1))
        return actions.Result(True)

    def find(self, obj, cam, **kw):
        self.looks.append(round(self.at, 1))
        return Detection(box=[0.4, 0.4, 0.6, 0.6]) if abs(self.at - self.found_at) < 0.1 else None


def test_from_the_hover_the_arm_pans_nearest_first_until_it_sees_the_object(monkeypatch):
    monkeypatch.setattr(actions, "sighting_in_reach", lambda sk, obj, det, height=None: True)
    sk = PanSkills(found_at=0.0)
    assert actions.look_from_hover(sk, "red brick").ok and sk.moves == []  # in view: no move
    every = PanSkills(found_at=1000.0)
    assert not actions.look_from_hover(every, "red brick").ok
    lefts, rights = [a for a in every.looks if a > 0], [a for a in every.looks if a < 0]
    assert lefts and rights and lefts == sorted(lefts) and all(abs(a) <= 110.0 for a in every.looks)
    # nearest first, either side in turn (Nov 16: searching left first, a false sighting at the
    # table's edge, +80 deg, beat the brick 33 deg right)
    assert [abs(a) for a in every.looks] == sorted(abs(a) for a in every.looks)
    assert every.looks[1] == -every.looks[2]
    # Nov 16: from far left one straight line to the right was refused, and the right was never seen;
    # round the arc it gets there.
    sk = PanSkills(found_at=rights[-1])
    r = actions.look_from_hover(sk, "red brick")
    assert r.ok and r.data["pan_deg"] == pytest.approx(rights[-1], abs=0.1)


def test_a_servo_move_turns_with_the_arm_heading():
    import math

    sk = _skills(Robot(described(base=None)))
    at = {"p": np.array([0.2, 0.2, 0.05])}
    sent = []

    def move(part, delta=None, **kw):
        sent.append(delta)
        at["p"] = at["p"] + np.array(delta)
        return actions.Result(True)

    sk.move, sk.tcp, sk._settle, sk.ev = move, lambda: at["p"], lambda: None, lambda *a, **k: None
    sk.arm = type("A", (), {"calib": type("C", (), {"resolution": 4096})()})()
    sk.move_measured((0.01, 0.0))  # 1 cm "forward" as the camera sees it, the arm turned 45 deg left
    assert sent[0][0] == pytest.approx(0.01 / math.sqrt(2)) and sent[0][1] == pytest.approx(0.01 / math.sqrt(2))


def test_a_sighting_the_arm_cant_hover_over_isnt_taken(monkeypatch):
    # Nov 16: the floor mat past the table's edge, taken for the brick; the search goes on.
    seen = []
    monkeypatch.setattr(actions, "sighting_in_reach", lambda sk, obj, det, height=None: (seen.append(sk.at), sk.at < 0)[1])
    sk = PanSkills(found_at=None)
    sk.find = lambda obj, cam, **kw: Detection(box=[0.4, 0.4, 0.6, 0.6])  # something at every heading
    r = actions.look_from_hover(sk, "light green block")
    assert r.ok and r.data["pan_deg"] < 0 and seen[:2] == [0.0, seen[1]] and seen[1] > 0


def test_the_hover_search_lets_the_reach_check_try_lower_hovers(monkeypatch):
    # Nov 26: the search passed its own hover height, so sighting_in_reach never tried lower ones
    # (hover_over) and a brick 14.5 cm out was out of reach (run 20261126T093927-skills-pick).
    heights = []
    monkeypatch.setattr(actions, "sighting_in_reach", lambda sk, obj, det, height=None: (heights.append(height), True)[1])
    assert actions.look_from_hover(PanSkills(found_at=0.0), "red brick").ok and heights == [None]
    assert actions.look_from_hover(PanSkills(found_at=0.0), "grey paper bowl", height=0.12).ok and heights[-1] == 0.12


def test_without_a_base_the_place_in_goes_by_the_arm_at_the_release_height(monkeypatch):
    from gemma_bot.brain import chains

    calls = []
    for name in ("hover_at", "look_from_hover", "over_container_by_arm", "release", "check_in_by_wrist"):
        monkeypatch.setattr(chains.actions, name, lambda *a, _n=name, **k: (calls.append((_n, k.get("height"))), actions.Result(True))[1])
    monkeypatch.setattr(chains.actions, "place_height", lambda sk, target, which: 0.081 if which == "release" else 0.1)
    sk = _skills(Robot(described(base=None)))
    sk.held, sk.heights = (lambda: True), {}
    r = chains.place_in(sk, "light green block", "paper bowl")
    assert not r.ok and r.data["failed"] == "height" and calls == []  # its height must be known
    sk.heights = {"paper bowl": 0.062}
    assert chains.place_in(sk, "light green block", "paper bowl").ok
    assert [c[0] for c in calls] == ["hover_at", "look_from_hover", "over_container_by_arm", "release", "check_in_by_wrist"]
    assert ("look_from_hover", 0.081) in calls  # searched at the release height, over the rim
