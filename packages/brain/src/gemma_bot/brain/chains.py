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

"""Layer 3, chains: what the planner's verbs expand to, as sequences of actions and
primitives. No numbers here (tests/test_geometry.py); a chain stops at the first step that fails and says
which, so the executor can retry or replan.

    pick "x":  approach -> hover -> line_up -> align -> servo(JawGoal) at the hover height ->
               down to the final look height -> servo(JawGoal) -> land -> grip(close) -> lift
               (no base, the desk arm: hover -> reach, found from the hover and the arm carried
               over it, in place of approach and line_up)
    place "x" in "y":       carry (held at the hover height) -> approach y -> hover at the demo's place height -> over y (base,
               then arm) -> lower to the demo's release height -> release -> back up -> check it's inside
    place "x" next_to "y":  approach y -> hover -> beside y (base, then arm) -> down to the
               final look height -> beside y again -> land -> release -> back up -> check it's beside
"""

from __future__ import annotations

from gemma_bot.brain import actions, body, params as prm
from gemma_bot.brain.common.arm import ARM
from gemma_bot.brain.goals import BesideGoal
from gemma_bot.brain.markers import marker_ids
from gemma_bot.brain.primitives import Result, Skills


def run(steps) -> Result:
    """Run (name, thunk) steps in order; the first failure ends the chain, named."""
    done = []
    for name, step in steps:
        r = step()
        if not r.ok:
            return Result(False, f"{name}: {r.reason}", {"done": done, "failed": name, **r.data})
        done.append(name)
    return Result(True, data={"done": done})


def pick(sk: Skills, obj: str, drive: bool = True, start: str | None = None) -> Result:
    """Pick `obj` from the floor. drive=False: the object is already near the reach point (the
    base stays put for the approach; the line-up still moves it). start: begin at this step (a
    retry resumes at "hover" rather than driving again)."""
    if body.has_base(getattr(sk, "robot", None)):
        steps = [("approach", lambda: actions.approach(sk, obj))] if drive else []
        steps += [("hover", lambda: actions.hover(sk)), ("line_up", lambda: actions.line_up(sk, obj))]
    else:  # the desk arm: found from the hover, reached by the arm (actions.reach)
        steps = [("hover", lambda: actions.hover(sk)), ("reach", lambda: actions.reach(sk, obj))]
        if body.has_depth(getattr(sk, "robot", None), "wrist"):  # its height from depth (the PiPER's D405)
            steps += [("depth", lambda: actions.measure_by_depth(sk, obj))]
    align = [("align", lambda: actions.align(sk, obj))]
    # A tilted arm turning about the vertical (Chain.free_yaw: the PiPER) reaches every turn only
    # low down: +/-60 deg at the 10 cm hover, +/-90 from 6 cm (its IK, Nov 19): it aligns at the
    # last look; the turn keeps the object under the TCP where the camera sees it.
    low = ARM.kin.free_yaw
    steps += [
        ("plan", lambda: actions.plan_grasp(sk, obj)),
        *([] if low else align),
        # coarse at 10 cm (the line-up's tolerance), precise at 3 cm: the 10 cm stage spent 4-5
        # looks on precision the 3 cm stage redoes in 1-2 (Oct 28 speed check)
        ("centre_high", lambda: sk.servo(obj, actions.jaw_goal(sk, obj, tol_m=prm.REACH_TOL_M))),
        ("down", lambda: sk.move("arm", height=sk.final_look_height(obj))),
        *(align if low else []),
        ("centre_low", lambda: sk.servo(obj, actions.jaw_goal(sk, obj))),
        ("open", lambda: actions.open_to_fit(sk, obj)),
        ("land", lambda: actions.land(sk, obj)),
        ("close", lambda: actions.close(sk)),
        ("lift", lambda: actions.lift(sk)),
    ]
    if start is not None:
        steps = steps[[name for name, _ in steps].index(start):]
    return run(steps)


def place_in(sk: Skills, obj: str, container: str, drive: bool = True) -> Result:
    """Put the held `obj` into `container` the way the owner's demo did: from above it, lowered
    to the demo's release height, then opened. A held object that hides the container from the
    wrist camera (actions.held_blocks_view: a tennis ball) is placed by the front camera instead:
    the approach stops short of the container, the arm rises over it, the base drives in."""
    if not body.has_base(getattr(sk, "robot", None)):
        return place_in_by_arm(sk, obj, container)
    if drive and marker_ids(container):
        r = place_in_marked(sk, obj, container)
        if not r.data.get("no_marker"):
            return r
        sk.ev("marker_fallback", obj=container, why=r.reason)
    if actions.held_blocks_view(sk):
        return place_in_large(sk, obj, container, drive)
    steps = [("holding", lambda: Result(sk.held(), "" if sk.held() else f"not holding the {obj}"))]
    steps += [("carry", lambda: actions.carry(sk)),
              ("approach", lambda: actions.approach(sk, container, prm.PLACE_APPROACH_TOL_M, fast_ok=False))] if drive else []
    steps += [
        ("hover", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
        ("over", lambda: actions.over_container(sk, container)),
        ("lower", lambda: actions.lower_to_release(sk, container)),
        ("release", lambda: actions.release(sk)),
        ("up", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
        ("check", lambda: actions.check_in(sk, obj, container)),
    ]
    return run(steps)


def place_in_by_arm(sk: Skills, obj: str, container: str) -> Result:
    """Without a base (the desk arm): held at the release height (the held object's bottom
    PLACE_CLEARANCE_M over the container's rim, its height known), found from there as a pick finds
    its object, the gripper brought over its opening by the arm, let go, checked by the wrist
    camera. All at the release height: the arm reaches no higher pointing down, and searching
    lower would sweep the held object through the rim."""
    up = lambda: actions.place_height(sk, container, "release")  # noqa: E731
    steps = [("holding", lambda: Result(sk.held(), "" if sk.held() else f"not holding the {obj}")),
             ("height", lambda: Result(container in sk.heights, "" if container in sk.heights else f"the {container}'s height isn't known")),
             ("carry", lambda: actions.hover_at(sk, up())),
             ("find", lambda: actions.look_from_hover(sk, container, height=up())),
             ("over", lambda: actions.over_container_by_arm(sk, container)),
             ("release", lambda: actions.release(sk)),
             ("check", lambda: actions.check_in_by_wrist(sk, obj, container))]
    return run(steps)


def place_in_marked(sk: Skills, obj: str, container: str) -> Result:
    """place_in by the container's marker (brain/markers.py), no box model: approach with the
    held object short of the near wall (it may hang below the rim until the arm rises), rise
    over the face's measured top, drive in by the marker again from close, lower, open, check.
    Nov 6: with two boxes in view the main model boxed the wrong one."""
    steps = [("holding", lambda: Result(sk.held(), "" if sk.held() else f"not holding the {obj}")),
             ("carry", lambda: actions.carry(sk)),
             ("approach", lambda: actions.approach_marker(sk, container, 2 * actions.release_inside(sk))),
             ("hover", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
             ("in", lambda: actions.approach_marker(sk, container, 0.0, look=False)),
             ("lower", lambda: actions.lower_to_release(sk, container)),
             ("release", lambda: actions.release(sk)),
             ("up", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
             ("check", lambda: actions.check_in(sk, obj, container))]
    r = run(steps)
    if not r.ok and r.data.get("failed") == "approach" and r.data.get("no_marker"):
        return Result(False, r.reason, {"no_marker": True})
    return r


def place_in_large(sk: Skills, obj: str, container: str, drive: bool = True) -> Result:
    """place_in for a held object the wrist camera can't see past (Nov 5: the tennis ball hid the
    cup, and hanging low it pushed the cup's rim): stop short of the container by the object's
    half width and the clearance, measure the container there, rise over it, drive in by the
    front camera's measure of its middle, lower, open wide, check."""
    steps = [("holding", lambda: Result(sk.held(), "" if sk.held() else f"not holding the {obj}"))]
    steps += [("carry", lambda: actions.carry(sk)),
              ("approach", lambda: actions.approach(sk, container, prm.REACH_TOL_M, actions.place_standoff(sk), fast_ok=False))] if drive else []
    steps += [
        ("hover", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
        ("over", lambda: actions.over_by_front(sk, container)),
        ("lower", lambda: actions.lower_to_release(sk, container)),
        ("release", lambda: actions.release(sk)),
        ("up", lambda: actions.hover_at(sk, actions.place_height(sk, container, "hover"))),
        ("check", lambda: actions.check_in(sk, obj, container)),
    ]
    return run(steps)


def place_next_to(sk: Skills, obj: str, ref: str, drive: bool = True) -> Result:
    """Set the held `obj` down on the floor beside `ref`: lined up from the hover height, checked
    again low, landed like a grasp, then opened."""
    steps = [("holding", lambda: Result(sk.held(), "" if sk.held() else f"not holding the {obj}"))]
    steps += [("carry", lambda: actions.carry(sk)), ("approach", lambda: actions.approach(sk, ref))] if drive else []
    steps += [
        ("hover", lambda: actions.hover_at(sk, prm.HOVER_HEIGHT_M)),
        ("beside_high", lambda: actions.beside(sk, ref)),
        ("down", lambda: sk.move("arm", height=prm.FINAL_LOOK_HEIGHT_M.value)),
        ("beside_low", lambda: sk.servo(ref, BesideGoal())),
        ("land", lambda: actions.land(sk)),
        ("release", lambda: actions.release(sk)),
        ("up", lambda: actions.hover_at(sk, prm.HOVER_HEIGHT_M)),
        ("check", lambda: actions.check_beside(sk, obj, ref)),
    ]
    return run(steps)
