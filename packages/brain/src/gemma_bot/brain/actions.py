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

"""Layer 3, actions: readable names for common uses of the primitives (primitives.py). They hold
no numbers of their own (tests/test_geometry.py, test_brain_code_holds_no_stray_numbers): every value is a
params.py or geometry.py one, so a new action adds a name, not a parameter to calibrate."""

from __future__ import annotations

import time

import cv2
import numpy as np

from gemma_bot.brain import body, params as prm
from gemma_bot.brain.arm import ARM, EE_ROT_STEP_DEG, PlanError, plan_ee_line, tool_orientation
from gemma_bot.brain.geometry import (
    BOTTOM_CENTRE,
    MM_PER_M,
    front_object_height,
    front_object_width,
    front_profile,
    front_view_margin,
    grasp_spot,
    locate_from_one_view,
    look_offsets,
    lowest_view_height,
    near_distance,
    opening_by_near_edge,
    view_half_width,
    wrap_deg,
)
from gemma_bot.brain.goals import (
    AngleGoal,
    BesideGoal,
    FrontApproachGoal,
    JawGoal,
    ReachGoal,
    placed_beside,
    round_centre,
)
from gemma_bot.brain.markers import face_top_z, find_markers, marker_ids
from gemma_bot.brain.params import Param
from gemma_bot.brain.primitives import GRASP_PITCH, VERTICAL, Result, Skills
from gemma_bot.brain.vision import ELONGATED_ASPECT, brick_angle, side_profile, snap_top


def widest_band(profile: list[tuple[float, float]], height: float) -> tuple[float, float] | None:
    """The heights (from, to: m above the floor) where an object's side silhouette is within
    PROFILE_BAND_M of its widest, its rows inside its measured height; None without rows. A
    brick: ~4 to ~10 mm (its rows narrow at the floor's shadow and its receding top face); a
    ball: about its middle."""
    rows = [(h, w) for h, w in profile if 0.0 <= h <= height]
    if not rows:
        return None
    widest = max(w for _, w in rows)
    band = [h for h, w in rows if w >= widest - prm.PROFILE_BAND_M.value]
    return min(band), max(band)


def plan_grasp(sk: Skills, obj: str) -> Result:
    """How to grasp the object, from what the cameras measured, the same for every object:
      roll     to its long side if its outline from above is elongated (ELONGATED_ASPECT), else
               any (a ball); where the wrist depth measured its shape (measure_by_depth), by
               that: the outline behind the PiPER's fingers read a ball 1.49 long (sim run
               20261119T133019-skills-pick); depth judged all 81 since right (45 bricks flat, 36 balls round)
      close    the jaw tips' height when closing: the lowest height where its side silhouette is
               widest (approach), at least GRASP_LIFT_M, and not so low that its top meets the
               gripper's palm (JAW_DEPTH_M); GRASP_LIFT_M without a profile
      outline  the height of the outline the wrist camera sees from above: its top for an
               elongated object (as before), the top of its widest part for a round one
    The opening and the expected width come later, from the last look (open_to_fit)."""
    h = sk.object_height(obj)
    det = sk.seen.get(f"wrist:{obj}")
    if det is not None and det.by != "main" and obj not in sk.rounded:
        # The shape is judged once, and the grasp follows it: from the main model's box. The fast
        # model's boxed a marker pen's capped end, its outline read round (aspect 1.13-1.19) and
        # the jaws closed along it (5 of 6 sim picks, runs 20261125T145827-skills-pick ...).
        det = sk.find(obj, "wrist", fast_ok=False) or det
    m = None if det is None else brick_angle(det.jpeg, det.box, look=sk.looks.get(f"wrist:{obj}"))
    is_round = sk.rounded[obj] if obj in sk.rounded else (m is not None and m["aspect"] < ELONGATED_ASPECT)
    widest = sk.widest.get(obj)
    # A round object closes ROUND_CLOSE_BELOW_M under the middle of its widest part (the jaws
    # hold above their tips; much lower, they squeeze it out upwards), an elongated one at the
    # lowest of it (a brick: ~4 mm, as before).
    lowest = None if widest is None else (sum(widest) / 2 - prm.ROUND_CLOSE_BELOW_M.value if is_round else widest[0])
    close = prm.GRASP_LIFT_M.value if lowest is None else max(prm.GRASP_LIFT_M.value, lowest)
    close = max(close, h - prm.JAW_DEPTH_M.value)
    outline = widest[1] if is_round and widest is not None else h
    # A round object's width from the front camera's side view: the wrist camera looks down at an
    # angle and a sphere off its axis comes out an ellipse (Nov 5: the 67 mm ball read 72-79 mm
    # one way, 46-51 the other; the front camera 64-67).
    width = sk.widths.get(obj) if is_round else None
    sk.grasp_plan = {"obj": obj, "round": is_round, "close_m": close, "outline_m": outline, "width_m": width}
    sk.ev("grasp_plan", obj=obj, round=is_round, aspect=None if m is None else m["aspect"],
          close_m=round(close, 4), outline_m=round(outline, 4), height_m=round(h, 4),
          width_m=None if width is None else round(width, 4))
    return Result(True, data=dict(sk.grasp_plan))


def _plan(sk: Skills, obj: str | None) -> dict | None:
    p = sk.grasp_plan
    return p if p is not None and p.get("obj") == obj else None


def jaw_goal(sk: Skills, obj: str, tol_m=None) -> JawGoal:
    """The jaws' centring on the object: its outline's height for the image's scale, and for a
    round object the taught spot moved to that height (goals._WristPointGoal.outline_h)."""
    p = _plan(sk, obj)
    outline = outline_height(sk, obj)
    return JawGoal(tol_m=tol_m, plane_h=outline, outline_h=outline if p is not None and p["round"] else None)


def outline_height(sk: Skills, obj: str) -> float:
    """The height of the outline the wrist camera sees from above (the servo's and the width's
    plane): the plan's, else the object's measured height."""
    p = _plan(sk, obj)
    return p["outline_m"] if p is not None else sk.object_height(obj)


def measure_by_depth(sk: Skills, obj: str) -> Result:
    """The object's height, and for a rounded one where it is widest and how wide, from the wrist
    camera's depth (a camera that has it: the PiPER's D405), what the front camera's side view
    measures on a robot with one (approach). Its last wrist box's pixels as points in the arm's
    frame (the measured TCP's pose and the camera's); those over the floor and below the jaw tips
    (the fingers are in the frame above them) are the object's:
      top      DEPTH_TOP_PERCENTILE of their heights
      rounded  its outer ring (DEPTH_EDGE_SHARE of its points furthest from its middle, seen from
               above) DEPTH_ROUND_SHARE of its top lower than the top (a ball; a flat top's ring
               is at its top), and its middle (below) over the floor
      width    across it: twice its points' furthest reach from the middle (DEPTH_REACH_PERCENTILE)
      widest   for a rounded one, its top less half that width: a ball's middle. The ring's own
               height is no good for it: the camera, close, sees the silhouette above the middle
               (the 64.5 mm ball's at 47-49 mm, its middle at 32; Nov 19)
    Not measured (too few points), the heights stay as they were: noted, not a failure."""
    det = sk.seen.get(f"wrist:{obj}")
    if det is None or not body.has_depth(getattr(sk, "robot", None), "wrist"):
        return Result(True, "no depth")
    depth, _ = sk.robot.frame_depth("wrist", after=time.time())
    h, w = depth.shape
    x0, y0, x1, y1 = det.box
    us, vs = np.meshgrid(np.arange(int(x0 * w), int(np.ceil(x1 * w))), np.arange(int(y0 * h), int(np.ceil(y1 * h))))
    us, vs = us.ravel().clip(0, w - 1), vs.ravel().clip(0, h - 1)
    z = depth[vs, us].astype(float) / MM_PER_M
    keep = z > 0
    p_cam = sk.geom.cams.wrist.rays_z1(us[keep], vs[keep]) * z[keep][:, None]
    cam = sk.arm.tcp() @ sk.geom.cams.T_tcp_cam
    pts = p_cam @ cam[:3, :3].T + cam[:3, 3]
    above = pts[:, 2] - sk.geom.floor_seen_z  # the cameras' floor, as their object heights are (geom.floor is the TCP's at a touch)
    tips = sk.height()
    on = (above > prm.DEPTH_OVER_FLOOR_M.value) & (above < tips - prm.DEPTH_OVER_FLOOR_M.value)
    if on.sum() < prm.DEPTH_MIN_POINTS.value:
        sk.ev("object_height", obj=obj, by="depth", measured=False, points=int(on.sum()))
        return Result(True, "too few depth points on it")
    pts, above = pts[on], above[on]
    top = float(np.percentile(above, prm.DEPTH_TOP_PERCENTILE.value))
    r = np.hypot(*(pts[:, :2] - np.median(pts[:, :2], axis=0)).T)
    edge = r >= np.quantile(r, 1.0 - prm.DEPTH_EDGE_SHARE.value)
    edge_h, width = float(np.median(above[edge])), 2 * float(np.percentile(r, prm.DEPTH_REACH_PERCENTILE.value))
    # and its middle above the floor: a brick seen tilted shows its sides in the ring too (its ring
    # 0.2 of its top lower, Nov 19), but half its 33 mm width is past its 12 mm top
    rounded = top - edge_h > prm.DEPTH_ROUND_SHARE.value * top and top - width / 2 > prm.DEPTH_OVER_FLOOR_M.value
    sk.heights[obj] = top
    sk.rounded[obj] = bool(rounded)
    sk.ev("object_height", obj=obj, by="depth", height_m=round(top, 4), edge_m=round(edge_h, 4),
          width_m=round(width, 4), rounded=bool(rounded), points=int(on.sum()))
    if rounded:
        middle = top - width / 2
        sk.widest[obj] = (middle, middle)
        sk.widths[obj] = width
    return Result(True, data={"height_m": top, "rounded": bool(rounded)})


def land(sk: Skills, obj: str | None = None) -> Result:
    """Down to GRASP_LIFT_M above the predicted floor without pressing into it (v1's touch
    pushed into the floor and slid 8-10 mm, Oct 27); the contact stop stays as the safety. A
    contact more than half the object's height above the floor may be its edge: refused (its
    measured height, Skills.object_height). From higher up it first goes freely to the last
    look height: the Pi's contact watch learns the arm's
    droop at the start, and over a 10 cm descent the droop changes by more than its 1.5 mm
    threshold (Oct 27: "held up" 83 mm above the floor, runs 20261027T181003 and later -v2-land)."""
    look = sk.final_look_height(obj)
    if sk.height() > look:
        r = sk.move("arm", height=look)
        if not r.ok:
            return r
    if not body.has_base(getattr(sk, "robot", None)) and not ARM.parallel_jaws:  # the desk arm: room at the fixed jaw
        r = room_at_the_fixed_jaw(sk)
        if not r.ok:
            return r
    p = _plan(sk, obj)
    # The jaws as they are, not as commanded, before going down (LeKiwi open issue 16: a ball
    # landing stopping at 5-6 cm, its top quarter, which jaws 81 mm apart shouldn't touch).
    robot = getattr(sk, "robot", None)
    deg = robot.status()["joints"].get("arm_gripper") if hasattr(robot, "status") else None
    sk.ev("land_start", height_m=round(sk.height(), 4), close_m=None if p is None else round(p["close_m"], 4),
          gripper_deg=None if deg is None else round(deg, 1),
          gripper_mm=None if deg is None else round(sk.geom.gripper_mm(deg), 1))
    if p is not None and p["close_m"] - prm.GRASP_LIFT_M.value > prm.LAND_SEARCH_M.value:
        # Closing high on the object (a ball's middle): the floor is out of reach of the search,
        # so any contact on the way down is the object itself, under the jaws: refused. At the
        # free speed: a close under the free-move clearance made it a slow move, and over its 6 s
        # the Pi's contact watch read the arm's drifting droop as "held up" 1.6-1.8 mm, 3 of 4
        # times, 2.6-6.1 cm up (Nov 6, run 20261106T215537; 2 s at the free speed before). At
        # 8 cm/s the watch fired at 5-6 cm on balls the jaws were nowhere near, having learnt the
        # arm's lag while it sped up; it learns it at full speed since Nov 15 (open issue 16).
        r = sk.move("arm", height=p["close_m"], until_contact=True, speed=prm.FREE_SPEED_MPS.value)
        if r.ok and r.data.get("contact"):
            above = r.data["contact_z"] - r.data["floor"]
            sk.frame("wrist", "contact")  # where the jaws are on the object, if they're on it
            sk.ev("land_contact", above_floor_m=round(above, 4), detector=r.data.get("detector"))
            return Result(False, f"met something {above:.3f} m above the floor, over the planned close", r.data)
        return r
    r = sk.move("arm", height=prm.GRASP_LIFT_M.value, until_contact=True)
    if not r.ok or not r.data.get("contact"):
        return r
    above = r.data["contact_z"] - r.data["floor"]
    sk.frame("wrist", "contact")  # what the jaws met, for the record (Oct 27 trial 5: 11 mm up)
    sk.ev("land_contact", above_floor_m=round(above, 4), detector=r.data.get("detector"))
    if above > sk.object_height(obj) / 2:
        return Result(False, f"met something {above:.3f} m above the floor", r.data)
    # The floor, a little higher than predicted: back up to the grasp lift above it.
    return sk.move("arm", delta=(0.0, 0.0, r.data["contact_z"] + prm.GRASP_LIFT_M.value - sk.tcp()[2]))


def room_at_the_fixed_jaw(sk: Skills) -> Result:
    """The gripper stepped GRASP_ROOM_M towards the fixed jaw's side before landing, so the fixed
    jaw (which doesn't move) clears the object: along the jaws' closing direction at the wrist's
    roll (at roll 0 back towards the arm; along the heading, squared jaws' rolls of 60-85 deg sent
    it along the brick, Nov 16), at most half what the opening leaves beside the object. Nothing
    unmeasured.
    Twice that far, then back by the room with move_measured, so the last move before the
    descent goes away from the fixed jaw (at roll 0, outwards): after the last centring step,
    a plain step back towards the arm left the arm sagging in a way that eased during the
    descent from 22 cm out, and the contact watch read "held up" 15-17 mm over the table (1 of 6
    empty-jaw landings clean at 23-24 cm; the pick's own runs 20261117T090939, T091138). Over and
    back: 6 of 6 clean (Nov 17, tools/far_landings.py; a measured step back alone: 1 of 6)."""
    open_mm, width = getattr(sk, "grasp_open_mm", None), getattr(sk, "grasp_width", None)
    if open_mm is None or width is None:
        return Result(True)
    room = min(prm.GRASP_ROOM_M.value, max(0.0, (open_mm / MM_PER_M - width) / 2))
    at = sk.cmd_tcp()[:2]
    d = room * tool_orientation(float(at[0]), float(at[1]), VERTICAL, getattr(sk, "roll", 0.0))[:2, 0]
    sk.ev("room_at_the_fixed_jaw", room_m=round(room, 4), delta=[round(float(v), 4) for v in d])
    if room <= 0:
        return Result(True)
    r = sk.move("arm", delta=(2 * float(d[0]), 2 * float(d[1]), 0.0))
    if not r.ok:
        return r
    # back by the room, in the gripper's heading as move_measured takes it
    c, s_ = np.cos(np.arctan2(at[1], at[0])), np.sin(np.arctan2(at[1], at[0]))
    return sk.move_measured((float(-c * d[0] - s_ * d[1]), float(s_ * d[0] - c * d[1])))


def measure_width(sk: Skills, obj: str) -> dict | None:
    """The object's width from the last wrist look (the final look, the jaws over it): its
    extent along the jaws' closing direction (the image's horizontal, any residual angle
    included), its short side (what squeezing jaws close to) and its long side, all on its
    measured top (m).
    None when the look has no brick-shaped blob."""
    det = sk.seen.get(f"wrist:{obj}")
    m = None if det is None else brick_angle(det.jpeg, det.box, look=sk.looks.get(f"wrist:{obj}"))
    if m is None:
        return None
    h, top = sk.height(), outline_height(sk, obj)
    return {
        "extent_m": sk.geom.wrist_distance(*m["extent_u"], h, top, sk.roll),
        "short_m": sk.geom.wrist_distance(*m["across"], h, top, sk.roll),
        "long_m": sk.geom.wrist_distance(*m["along"], h, top, sk.roll),
    }


def open_to_fit(sk: Skills, obj: str) -> Result:
    """Open the jaws to the object before landing on it (Nov 4; the demo's one opening before):
    its measured extent across the jaws, the taught gap on the fixed jaw's side, and on the
    moving jaw's the servo's tolerance and the width's error, each either way (the owner: room
    to spare, Nov 4). Refused when that is wider than the gripper opens; unmeasured, the jaws
    stay as they are, noted."""
    w = measure_width(sk, obj)
    p = _plan(sk, obj)
    if p is not None and p.get("width_m"):  # a round object: the side view's width (plan_grasp)
        w = {"extent_m": p["width_m"], "short_m": p["width_m"]}
    sk.grasp_width = None if w is None else w["short_m"]
    if w is None:
        sk.ev("grasp_width", obj=obj, measured=False)
        return Result(True, "width not measured: the jaws stay as they are")
    top = sk.object_height(obj)
    # The width's error is the measuring camera's, as the close's miss check has it: the front
    # camera's for a round object, measured side on (Nov 6: 74 mm for the 62 mm ball left ~3.5 mm a
    # side, owner: wider), so up to as wide as the jaws open; the wrist camera's for the rest.
    round_ = p is not None and bool(p.get("width_m"))
    error = prm.FRONT_HEIGHT_ERROR_M.value if round_ else prm.WIDTH_ERROR_M.value
    room = 2 * (prm.SERVO_TOL_M.value + error)
    mm = MM_PER_M * (w["extent_m"] + sk.geom.fixed_jaw_gap(top) + room)
    if round_:
        mm = min(mm, max(sk.geom.gripper_max_mm(), MM_PER_M * w["extent_m"]))
    if not body.has_base(getattr(sk, "robot", None)):
        # The desk arm: the hover's wide opening (the owner, Nov 16: the fixed jaw kept meeting the
        # brick; the fixed jaw stays where it is, the room goes to the moving jaw's side).
        mm = max(mm, prm.OPEN_WIDTH.value)
    sk.ev("grasp_width", obj=obj, measured=True, extent_mm=round(MM_PER_M * w["extent_m"], 1),
          short_mm=round(MM_PER_M * w["short_m"], 1), open_mm=round(mm, 1))
    if mm > sk.geom.gripper_max_mm():
        return Result(False, f"the {obj} needs the jaws {mm:.0f} mm open: wider than they open")
    sk.grasp_open_mm = mm
    return sk.grip("open", width=mm)


def close(sk: Skills, obj: str | None = None) -> Result:
    """Close the jaws on the object, noting how far it reaches below them: the jaw tips' height
    above the floor it stands on (what the release and the carry clear by). Held or not is the
    grip's own: the jaws stalled short of closed-empty, nothing dropped (Skills.grip).
    Until Nov 21 a close well past the width seen from above (open_to_fit) was also a miss: the
    top view is the object's widest, not what the jaws meet, and in the sim's shape trials it
    called 5 real grasps misses (a brick on its side closed to 8.7 mm over its studs' 12.5; a
    marker held below its widest, 15.0 mm against 17.9; runs 20261121T180841-sim-shapes,
    T215313-sim-shapes). Dropped (the owner, Nov 21)."""
    sk.held_below = max(sk.height(), 0.0)
    sk.gripping = obj  # what a compliant gripper's hold is looked for (Skills.held)
    sk.frame("wrist", "pre_close")  # where the object is as the jaws close (Nov 5: a ball missed three times)
    return sk.grip("close")


def hang(sk: Skills) -> float:
    """How far the held object reaches below the jaw tips (Skills.held_below), the grasp's own
    height if no close noted it."""
    return sk.held_below if sk.held_below is not None else prm.GRASP_LIFT_M.value


def carry_height(sk: Skills) -> float:
    """The jaw tips' height for carrying: the held object's bottom PLACE_CLEARANCE_M over the
    tallest object measured so far (the place's target among them), at least the hover height
    (the arm out of the front camera's floor view, carry()). A held object that hides the wrist
    view (held_blocks_view) goes its own height higher: carried at the hover the tennis ball hung
    in the front camera's line of sight to the shoe box's marker, 4-9 cm up, and hid it (Nov 6,
    run 20261106T214853)."""
    tallest = max(sk.heights.values(), default=0.0)
    h = max(prm.HOVER_HEIGHT_M.value, tallest + hang(sk) + prm.PLACE_CLEARANCE_M.value)
    held = getattr(sk, "holding", None)
    if held and held_blocks_view(sk):
        h += sk.heights.get(held, 0.0)
    return h


def lift(sk: Skills) -> Result:
    """Straight up to the carry height (Nov 4: was the demo's fixed lift), or, where the vertical
    gripper can't reach that high (at 27 cm out it goes ~11 cm up; Oct 27 v2 pick), by half as
    much again until it can, but not less than the final look height; then whether the object
    is still held. The planner refuses before anything moves, so a try costs nothing. An arm
    turning about the vertical (Chain.free_yaw) turns back to roll 0 on the way up: the PiPER's
    +/-90 deg turns reach only up to ~6 cm (J5's limit refused a lift at 71 deg, sim Nov 19)."""
    up = carry_height(sk) - sk.height()
    roll = 0.0 if ARM.kin.free_yaw else None  # the turn every height reaches
    r = sk.move("arm", delta=(0.0, 0.0, up), roll=roll)
    while not r.ok and up > prm.FINAL_LOOK_HEIGHT_M.value:
        # the floor itself the last try: halved past it, a lift that reached it was refused (Dec 13,
        # ParaFlex 25 cm out: 4.8 cm out of reach, the 3 cm floor never tried; run 20261213T184516-skills-pick)
        up = max(up / 2, prm.FINAL_LOOK_HEIGHT_M.value)
        r = sk.move("arm", delta=(0.0, 0.0, up), roll=roll)
    if not r.ok:
        return r
    held = sk.held()
    return Result(held, "" if held else "nothing held after the lift", {**r.data, "held": held})


def look_around(sk: Skills, obj: str, fast_ok: bool = True, look=None, from_memory=None) -> Result:
    """Turn the base until the front camera finds `obj`: left, then right (look_offsets), in
    steps of (1 - LOOK_OVERLAP) of the view's width, all the way round; then back up
    LOOK_BACK_M once (it may be too close to see) and turn round again. The base ends facing
    the view it was found in. Oct 27 trial: the brick wasn't in the single forward view.
    fast_ok: as Skills.find. look: what one look is (default the front camera's find), returning
    what it found or None (find_marker)."""
    look = look or (lambda: sk.find(obj, "front", fast_ok=fast_ok))
    held = getattr(sk, "holding", None)

    def base(**k) -> Result:
        # Carrying: the jaws checked before every base move, so a drop on a turn ends the search
        # there, not after more driving blind (sim set B, run 20261119T154757-plan: the ball
        # taken on a turn, the place went on round and backed 0.3 m onto it, 62 N, and timed out).
        if held and not sk.held():
            sk.ev("dropped", obj=held, looking_for=obj)
            return Result(False, f"dropped the {held} while looking for the {obj}", {"dropped": True})
        return sk.move("base", **k)

    if not body.has_base(getattr(sk, "robot", None)):  # nothing to turn: the one view there is
        det = look()
        if det is None:
            return Result(False, f"no {obj} in view, and no base to turn and look further")
        return Result(True, data={"turned": 0.0, "det": det})
    # Seen before (sk.memory: the plan's look, an earlier step): turn straight to it if it's
    # outside the view, before looking (Nov 11: after the ball went in the box the brick was
    # out of view, and the sweep found it a few turns later).
    remembered = getattr(sk, "remembered", None)
    p = None if remembered is None else remembered(obj)
    if p is not None:
        turn = sk.geom.front_turn_and_distance(p)[0]
        if abs(turn) > sk.geom.front_view_deg() / 2:
            sk.ev("turn_to_remembered", obj=obj, turn_deg=round(turn, 1))
            r = base(roll=wrap_deg(turn))
            if not r.ok:
                return r
        # Closer than the nearest floor the front camera sees: back up first, not after a whole
        # turn round (Nov 11: the cup beside the robot after the brick's pick; found only after
        # 11 turns and looks, by the back-up at the end).
        nearest = near_distance(sk.geom.cams, sk.geom.front_point(BOTTOM_CENTRE))
        if near_distance(sk.geom.cams, p) < nearest:
            sk.ev("back_up_to_see", obj=obj)
            r = base(delta=(-prm.LOOK_BACK_M.value, 0.0))
            if not r.ok:
                return r
    det = look()
    if det is None and p is not None and from_memory is not None:
        det = from_memory()  # turned to it by memory and missed: start from where it's remembered
    if det is not None:
        return Result(True, data={"turned": 0.0, "det": det})
    step = (1 - prm.LOOK_OVERLAP.value) * sk.geom.front_view_deg()  # share of the view's width, in deg
    for backed in (False, True):
        if backed:
            r = base(delta=(-prm.LOOK_BACK_M.value, 0.0))
            if not r.ok:
                return r
            det = look()
            if det is not None:
                return Result(True, data={"turned": 0.0, "backed": True, "det": det})
        at = 0.0
        for off in look_offsets(step):
            # The short way round: from 163 deg right to facing backwards is 17 deg, not 343
            # (Oct 28: asked for 343 and refused).
            r = base(roll=wrap_deg(off - at))
            if not r.ok:
                return r
            at = off
            if off == 0.0:  # back at the start between the sides: already looked here
                continue
            det = look()
            if det is not None:
                return Result(True, data={"turned": at, "backed": backed, "det": det})
        r = base(roll=-at)  # face the start again before backing up or giving up
        if not r.ok:
            return r
    return Result(False, f"no {obj} in a full look around, nor after backing up")


def confirmed_look(sk: Skills, obj: str, fast_ok: bool = True, stop_short: float = 0.0):
    """One front look for `obj` for the approach; a sighting that would drive the base further
    than the camera still sees past the stop (front_view_margin: a wrong one can't be told by the
    looks on the way) only with a second look, the main model's, whose box's middle falls
    inside the first's: a real object stays put, a mistaken one goes or moves. Not confirmed:
    None (the look-around goes on), and the place it was taken for forgotten. Nov 11 (run
    20261111T180733): the main model boxed white cloth and sneakers across the room as the white
    paper cup six times; each drove the base 0.2-0.8 m, and the next look had lost it."""
    det = sk.find(obj, "front", fast_ok=fast_ok)
    if det is None:
        return None
    p = sk.geom.front_point(((det.box[0] + det.box[2]) / 2, det.box[3]))
    if p is None or sk.geom.front_turn_and_distance(p)[1] - stop_short <= front_view_margin(sk.geom):
        return det
    again = sk.find(obj, "front", fast_ok=False)
    if again is not None:
        # Its middle, not its bottom: the bottom lies on the first box's edge, and a 1 px jitter
        # down put the real ball "elsewhere" five times running (Nov 11, run 20261111T182141).
        u, v = (again.box[0] + again.box[2]) / 2, (again.box[1] + again.box[3]) / 2
        if det.box[0] <= u <= det.box[2] and det.box[1] <= v <= det.box[3]:
            return again
    sk.ev("unconfirmed", obj=obj, box=det.box, again=None if again is None else again.box)
    memory = getattr(sk, "memory", None)
    if memory is not None:
        memory.pop(obj, None)
    return None


def approach(sk: Skills, obj: str, tol=None, stop_short: float = 0.0, fast_ok: bool = True) -> Result:
    """Base: find the object (looking around if it isn't in the forward view), then turn and
    drive until the front camera sees it at the reach point. The first drive is measured on the
    main model's box, the look that found it, not a second look a second later: from 0.5 m away
    one pixel of the box's bottom is ~1.5 cm, and the fast model's box sat 7 px higher than the
    main model's of the same view, the drive went 9 cm too far and lost the brick (Oct 29,
    run 20261029T071804). fast_ok=False: the main model only, for a container (place_in): the
    fast model's boxes of the black shoe box passed its colour check on other dark things, and
    the place drove to them (Nov 6, run 20261106T205655: the "box" measured 4.7 and 1.5 cm tall).
    A sighting further than the front camera sees past the stop (front_view_margin) counts only
    if a second look from where the base stands boxes it in the same place (confirmed_look)."""
    r = look_around(sk, obj, fast_ok, look=lambda: confirmed_look(sk, obj, fast_ok, stop_short),
                    from_memory=getattr(sk, "start_from_memory", None) and (lambda: sk.start_from_memory(obj)))
    if r.ok:
        first = r.data["det"]
        track = getattr(sk, "track", None)
        if first.by == "memory":
            pass  # tracked from memory already (Skills.start_from_memory)
        else:
            if first.by != "main":
                first = sk.find(obj, "front", fast_ok=False)
            if track is not None and first is not None:
                track(obj, first)  # from here, a sighting further off than its width is another thing
        try:
            r = sk.servo(obj, FrontApproachGoal(tol, stop_short), first=first, fast_ok=fast_ok)
        finally:
            if track is not None:
                sk.untrack(obj)
    det = sk.seen.get(f"front:{obj}")
    if r.ok and det is not None:  # side-on, for placing into it later (front_object_height)
        box, how = snap_top(det.jpeg, det.box)  # the box's top up to a rim it left out (Nov 4)
        sk.heights[obj] = front_object_height(sk.geom, box)
        sk.widths[obj] = front_object_width(sk.geom, box)
        sk.ev("object_height", obj=obj, height_m=round(sk.heights[obj], 4), width_m=round(sk.widths[obj], 4),
              top=how, unsnapped_m=round(front_object_height(sk.geom, det.box), 4))
        widest = widest_band(front_profile(sk.geom, det.box, side_profile(det.jpeg, det.box, sk.looks.get(f"front:{obj}"))),
                             sk.heights[obj])
        if widest is not None:
            sk.widest[obj] = widest
            sk.ev("object_profile", obj=obj, widest_from_m=round(widest[0], 4), widest_to_m=round(widest[1], 4))
    return r


def find_marker(sk: Skills, container: str):
    """The container's marker (brain/markers.py) in a fresh front frame, the nearest if both of
    its sides show; None if neither does. The frame is kept with it (sk.marker_img) for the face's
    top."""
    jpeg = sk.frame("front")
    if jpeg is None:
        return None
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    found = find_markers(img, sk.geom.cams.front, sk.geom.cams.T_base_cam, marker_ids(container))
    if not found:
        sk.ev("marker", obj=container, found=False)
        return None
    m = min(found, key=lambda f: f.distance_m)
    sk.marker_img = img
    remember = getattr(sk, "remember", None)
    if remember is not None:
        remember(container, m.centre)
    sk.ev("marker", obj=container, found=True, id=m.id, centre=[round(float(v), 4) for v in m.centre],
          heading_deg=round(m.heading_deg(), 1), distance_m=round(m.distance_m, 3))
    return m


def release_inside(sk: Skills) -> float:
    """How far past a marked container's near wall the held object is let go: its half width and
    the place clearance, so it clears the wall."""
    return (getattr(sk, "grasp_width", None) or 0.0) / 2 + prm.PLACE_CLEARANCE_M.value


def approach_marker(sk: Skills, container: str, stop_short: float, look: bool = True) -> Result:
    """Base: the release point (release_inside past the marked face, along its facing) straight
    ahead of the arm and stop_short beyond the reach point: turn, then drive, re-measuring the
    marker after each move. look: search for it first (look_around), else it must be in view. On
    first look that sees the face's top (markers.face_top_z) sets the container's height, no box
    model asked (Nov 6: the main model boxed the white box beside the shoe box as it, and the ball
    went there): the farthest, the whole face in view. Close up the top leaves the frame and the
    carried object shows above the marker (Nov 6, run 20261106T222135: 9.55 cm for the 11.5 cm
    box, from 20 cm; and on arrival "not in view"). data["no_marker"]: never seen."""
    inside = release_inside(sk)
    if look:
        r = look_around(sk, container, look=lambda: find_marker(sk, container))
        if not r.ok and r.data.get("dropped"):
            return r
        if not r.ok:
            return Result(False, f"no marker of the {container} in view", {"no_marker": True})
        m = r.data["det"]
    else:
        m = find_marker(sk, container)
    top = None
    for _ in range(int(prm.SERVO_MAX_LOOKS.value)):
        if m is None:
            return Result(False, f"lost the {container}'s marker in the front camera")
        if top is None and container not in getattr(sk, "marked", {}):  # the drive in, close up: kept
            top = face_top_z(sk.marker_img, m, sk.geom.cams.front, sk.geom.cams.T_base_cam)
        p = m.centre - m.normal * inside
        turn, _ = sk.geom.front_turn_and_distance(p)
        drive = near_distance(sk.geom.cams, p) - (prm.REACH_POINT_X_M.value + stop_short)
        sk.ev("marker_approach", obj=container, turn_deg=round(turn, 2), drive_m=round(drive, 4))
        if abs(turn) > prm.MIN_BASE_TURN_DEG.value:
            r = sk.move("base", roll=turn)
        elif abs(drive) > prm.REACH_TOL_M.value:
            r = sk.move("base", delta=(drive, 0.0))
        else:
            if top is not None:
                sk.heights[container] = top - sk.geom.floor_seen_z
            elif container not in getattr(sk, "marked", {}):  # close up the top may be out of view: the far look's stands
                return Result(False, f"the top of the {container}'s marked face isn't in view")
            sk.marked = {**getattr(sk, "marked", {}), container: inside}
            sk.ev("object_height", obj=container, height_m=round(sk.heights[container], 4), by="marker")
            return Result(True)
        if not r.ok:
            return r
        m = find_marker(sk, container)
    return Result(False, f"the {container}'s marker not reached in {int(prm.SERVO_MAX_LOOKS.value)} looks")


def hover(sk: Skills) -> Result:
    """The open, vertical gripper over the reach point at the hover height, roll 0."""
    r = sk.move("arm", xy=(prm.REACH_POINT_X_M.value, 0.0), height=prm.HOVER_HEIGHT_M.value, roll=0.0)
    return sk.grip("open") if r.ok else r


def look_from_hover(sk: Skills, obj: str, height: float | None = None) -> Result:
    """Without a base (the desk arm): the wrist camera's look for `obj` from the hover; if it isn't
    in view, the arm pans the hover round the shoulder, nearest headings first, either side in turn,
    in steps of the view's width less LOOK_OVERLAP, as far as the pan reaches. At the 7 cm hover the
    desk arm's view is ~26 x 20 cm of table (Nov 15, its camera calibration). A sighting the arm
    can't hover over (sighting_in_reach) isn't taken: Nov 16, searching left first, the floor mat's
    green letters past the table's edge at +80 deg were taken for the light green block, the brick
    lying 33 deg right; the reach then asked past the wrist's limit."""
    r_m = prm.REACH_POINT_X_M.value
    hover = prm.HOVER_HEIGHT_M.value if height is None else height  # higher with a held object over a container
    width = 2 * view_half_width(sk.geom, hover, sk.object_height(obj))
    step = np.degrees((1 - prm.LOOK_OVERLAP.value) * width / r_m)
    lo, hi = sk.arm.calib.limits(ARM.pan)
    at = 0.0
    sides = [o for o in look_offsets(step) if 0.0 < o < hi]  # the left half (the list ends facing backwards)
    for a in [0.0] + [h for o in sides for h in (o, -o)]:  # nearest first, either side in turn
        if not lo <= a <= hi:  # past the pan's range
            continue
        # Round the arc, a step at a time: one straight line from far left to the right cuts past
        # the arm's base and is refused (Nov 16: the search never looked right of the start).
        ok = True
        for b in np.linspace(at, a, int(np.ceil(abs(a - at) / step)) + 1)[1:]:
            rad = np.radians(b)
            if not sk.move("arm", xy=(r_m * np.cos(rad), r_m * np.sin(rad)), height=hover).ok:
                ok = False  # out of reach that way: the next heading
                break
            at = float(b)
        if not ok:
            continue
        det = sk.find(obj, "wrist")
        if det is not None and sighting_in_reach(sk, obj, det, height):  # None: from lower down too
            return Result(True, data={"pan_deg": a, "det": det})
    return Result(False, f"no {obj} within reach in the wrist camera's view from the hover, panned round")


def sighting_in_reach(sk: Skills, obj: str, det, height: float | None = None) -> bool:
    """Whether the gripper can hover over a sighting: located on the table from this one look
    (geometry.locate_from_one_view, in the gripper's heading, turned into the arm's frame) and the
    hover there planned, nothing sent. Out of reach (past the table's edge, or the arm's limits):
    noted, not taken."""
    d = locate_from_one_view(sk.geom, det.center, sk.height(), sk.object_height(obj), sk.roll)
    x, y = _in_arm_frame(sk, d)
    hover = prm.HOVER_HEIGHT_M.value if height is None else height
    why = _unreachable(sk, x, y, sk.geom.floor(x, y) + hover)
    if why and height is None and hover_over(sk, obj, x, y) is not None:  # from lower down
        why = ""
    if why:
        sk.ev("sighting_out_of_reach", obj=obj, box=det.box, at=[round(float(x), 3), round(float(y), 3)], why=why)
        return False
    return True


def _in_arm_frame(sk: Skills, d) -> tuple[float, float]:
    """Where an offset in the gripper's own heading (the wrist camera's, as Skills.move_measured
    takes it) from the commanded TCP lands in the arm's frame."""
    p = sk.cmd_tcp()
    c, s_ = np.cos(np.arctan2(p[1], p[0])), np.sin(np.arctan2(p[1], p[0]))
    return p[0] + c * d[0] - s_ * d[1], p[1] + s_ * d[0] + c * d[1]


def _unreachable(sk: Skills, x: float, y: float, z: float) -> str:
    """Why the gripper can't point at its working tilt (straight down, or GRASP_PITCH) at (x, y, z), planned from where it is with
    nothing sent; empty if it can."""
    try:
        plan_ee_line(sk.arm.calib, sk.arm.targets(), [x, y, z], GRASP_PITCH, sk.roll,
                     prm.FREE_SPEED_MPS.value, sk.arm.z_min)
    except PlanError as e:
        return str(e)[:120]
    return ""


def hover_over(sk: Skills, obj: str, x: float, y: float) -> float | None:
    """The highest hover height, from HOVER_HEIGHT_M down in HOVER_STEP_M steps to the last
    look's (Skills.final_look_height), at which the gripper points straight down over (x, y) and
    REACH_TOL_M nearer the arm and farther (the line-up's slack either way); None if at none.
    Lower reaches both nearer and farther (straight down, desk sim, Nov 21: 16-24 cm from 7.8 cm
    up, 13-27 from 6, 12-28 from 5)."""
    r = float(np.hypot(x, y))
    ks = [1.0] if r <= 0 else [1.0, max(0.0, r - prm.REACH_TOL_M.value) / r, (r + prm.REACH_TOL_M.value) / r]
    h, low = prm.HOVER_HEIGHT_M.value, sk.final_look_height(obj)
    while h >= low:
        if not any(_unreachable(sk, k * x, k * y, sk.geom.floor(k * x, k * y) + h) for k in ks):
            return h
        h -= prm.HOVER_STEP_M.value
    return None


def reach(sk: Skills, obj: str) -> Result:
    """Without a base: the line-up by the arm. Found from the hover (look_from_hover), then the
    gripper carried over it by the wrist servo to the line-up's tolerance; the arm then hovers
    over the object wherever it lies, not over the reach point.
    An object too near or too far for the hover (straight down, the wrist flex runs out nearer
    than ~16 cm and past ~24 cm at 7.8 cm up) is reached from lower down (hover_over), lowered
    where the arm is: before the line-up, over where the first look puts it, and again whenever
    a line-up move is refused, over where that move was going (one look at a marker cut off by the
    view's edge put it 2 cm farther than it lay, and the line-up, aiming at its axis, went 3.5 cm
    nearer still; sim, runs 20261121T225206-skills-pick, T230513). Until Nov 21 those picks
    stopped at the wrist flex's limit (9 of 25 sim picks of five shapes, objects 15-17 cm out,
    run 20261121T180841-sim-shapes; a marker 22 cm out walked past 23.5 cm, run
    20261121T223536-sim-shapes)."""
    r = look_from_hover(sk, obj)
    if not r.ok:
        return r
    det = r.data["det"]
    d = locate_from_one_view(sk.geom, det.center, sk.height(), sk.object_height(obj), sk.roll)
    lowered = _lower_hover_for(sk, obj, *_in_arm_frame(sk, d))
    while True:
        if lowered is not None and not lowered.ok:
            return lowered
        r = sk.servo(obj, JawGoal(tol_m=prm.REACH_TOL_M), first=None if lowered is not None else det)
        if r.ok or not r.data.get("refused") or not r.data.get("goal"):
            return r
        lowered = _lower_hover_for(sk, obj, *r.data["goal"][:2])
        if lowered is None:
            return r


def _lower_hover_for(sk: Skills, obj: str, x: float, y: float) -> Result | None:
    """Lower the hover where the arm is to the height it reaches (x, y) from (hover_over); None
    when that isn't lower than the jaws are, or there's no such height."""
    h = hover_over(sk, obj, x, y)
    if h is None or h > sk.height() - prm.HOVER_STEP_M.value / 2:
        return None
    sk.ev("hover_lowered", obj=obj, at=[round(float(x), 3), round(float(y), 3)], height_m=round(h, 4))
    return sk.move("arm", height=h)


def over_container_by_arm(sk: Skills, container: str) -> Result:
    """Without a base (the desk arm): the gripper over a container's opening by the arm, at the
    height it is held at (the release's): its opening's centre (round_centre) brought to the spot
    under the gripper, the image Jacobian taken at its rim's height, within the line-up's
    REACH_TOL_M (an opening many times the held brick). The main model only (Oct 28: the fast one
    boxed a held brick as the cup).

    With the far edge cut off by the frame, the centre comes from the near edge
    (geometry.opening_by_near_edge), and a centre the arm can't reach at this height ends it
    before anything moves (Nov 17, run 20261117T090017: the arm walked out in 1.6 cm steps until
    the wrist flex's limit refused it at 21.9 cm, the bowl's centre ~23 cm out, and folded with
    the brick held)."""
    rim = sk.heights.get(container)
    if rim is None:
        return Result(False, f"the {container}'s height isn't known")
    for k in range(int(prm.SERVO_MAX_LOOKS.value)):
        det = sk.find(container, "wrist", fast_ok=False, rim=True)
        if det is None:
            return Result(False, f"lost the {container} in the wrist camera", {"looks": k})
        h = sk.height()
        far_cut = opening_by_near_edge(sk.geom, det.box, h, rim, sk.roll)
        if far_cut is not None:
            d = far_cut - locate_from_one_view(sk.geom, grasp_spot(sk.geom), h, rim, sk.roll)
        else:
            d = np.linalg.solve(sk.geom.jacobian(h, sk.roll, plane_h=rim), grasp_spot(sk.geom) - round_centre(det.box))
        sk.ev("over_container", obj=container, k=k, off_m=[round(float(v), 4) for v in d], box=det.box,
              by="near edge" if far_cut is not None else "far edge")
        # A box the frame cuts at its top or a side leaves the centre a guess: never over it then
        # (Nov 17, run 20261117T092409: the grey bowl cut off at the top and left read 1.4 cm off,
        # and the brick was let go beside it; every release in the bowl had its far edge in view).
        cut = det.box[0] <= 0 or det.box[1] <= 0 or det.box[2] >= 1
        if np.linalg.norm(d) <= prm.REACH_TOL_M.value and not cut:
            return Result(True, data={"looks": k + 1, "off_m": d.tolist()})
        x, y = _in_arm_frame(sk, d)
        why = _unreachable(sk, x, y, sk.cmd_tcp()[2])
        if why:
            sk.ev("container_out_of_reach", obj=container, k=k, at=[round(float(x), 3), round(float(y), 3)], why=why)
            return Result(False, f"the {container}'s centre is out of reach at "
                                 f"{float(np.hypot(x, y)):.3f} m: {why}", {"looks": k + 1, "out_of_reach": True})
        r = sk.move_measured(tuple(prm.SERVO_GAIN.value * d))
        if not r.ok:
            return r
    return Result(False, f"couldn't get over the {container} in {int(prm.SERVO_MAX_LOOKS.value)} looks")


def check_in_by_wrist(sk: Skills, obj: str, container: str) -> Result:
    """Without a front camera: from where it was let go, the wrist camera's look, the object's box
    mostly inside the container's (ON_CONTAINER_SHARE)."""
    det = sk.find(obj, "wrist", fast_ok=False)
    if det is None:
        return Result(False, f"no {obj} in the wrist camera after the release")
    inside = on_container(sk, det, container)
    return Result(inside, "" if inside else f"the {obj} isn't inside the {container}", {"box": det.box})


def line_up(sk: Skills, obj: str) -> Result:
    """Base, with the gripper hovering: the object within the arm's reach of the grasp spot. The
    image Jacobian at the height of the outline the wrist camera sees: the top of the widest band
    from the side (the approach measured it; a ball's middle), else the object's height. At the
    taught brick's 11.4 mm, a ball's outline ~4 cm up moved 20% more per base move than the
    servo expected, part of a line-up that overshot every look and never settled (Nov 15, runs
    20261115T165038, T184248: 3 of 10 picks)."""
    widest = getattr(sk, "widest", {}).get(obj)
    plane = widest[1] if widest is not None else sk.object_height(obj)
    return sk.servo(obj, ReachGoal(plane_h=plane))


def align(sk: Skills, obj: str) -> Result:
    """Wrist roll: the object's long side across the jaws; a round one (plan_grasp) needs none."""
    p = _plan(sk, obj)
    if p is not None and p["round"]:
        return Result(True, "round: any roll")
    return sk.servo(obj, AngleGoal())


def carry(sk: Skills) -> Result:
    """Hold the object over the reach point at the hover height before the base drives: held low
    after the pick's lift (~6 cm at 27 cm out) the brick caught a cup's rim and pushed the cup
    ahead of the robot (owner, Oct 28). Folding instead cost ~10 s a task (fold, then unfold for
    the place); at the hover the arm is out of the front camera's floor view, its jaw tips just
    in the frame's top above the horizon (Oct 28 check), where find() takes no box. Higher if
    a taller object was measured (carry_height)."""
    return hover_at(sk, carry_height(sk))


def hover_at(sk: Skills, height: Param | float) -> Result:
    """The gripper over the reach point at `height`, roll 0 (jaws as they are): pointing straight
    down, or, where the arm can't reach that high so (the planner refuses: nothing sent), tilted
    by EE_ROT_STEP_DEG more each try down to MIN_HOVER_PITCH_DEG (Nov 6: the shoe box's 17.6 cm
    hover, straight down 16 cm at most); the tilt used is kept in sk.hover_pitch for the
    descent after it. Where the arm settles more than HEIGHT_TOL_M below it (sagging under a held
    load: measured), raised by the difference once."""
    h = height.value if isinstance(height, Param) else float(height)
    r = _hover_tilted(sk, h, GRASP_PITCH)
    measure = getattr(sk, "height", None)
    if not r.ok or measure is None:
        return r
    sag = h - measure()
    if sag <= prm.HEIGHT_TOL_M.value:
        return r
    sk.ev("sag", planned_m=round(h, 4), sag_m=round(sag, 4))
    # The raise may need more tilt again (Nov 6: 16.9 cm straight down, then 1.75 cm of sag
    # under the ball asked 18.6 cm, refused).
    return _hover_tilted(sk, h + sag, sk.hover_pitch)


def _hover_tilted(sk: Skills, h: float, pitch: float) -> Result:
    """hover_at's move: at `pitch`, else tilted EE_ROT_STEP_DEG more each refused plan."""
    while True:
        r = sk.move("arm", xy=(prm.REACH_POINT_X_M.value, 0.0), height=h, roll=0.0, pitch=pitch)
        tilted = pitch - EE_ROT_STEP_DEG
        if r.ok or not r.data.get("refused") or tilted < prm.MIN_HOVER_PITCH_DEG.value:
            break
        pitch = tilted
    if r.ok:
        sk.hover_pitch = pitch
        if pitch != GRASP_PITCH:
            sk.ev("hover_tilt", height_m=round(h, 4), pitch_deg=pitch)
    return r


def held_blocks_view(sk: Skills) -> bool:
    """Whether the held object hides what is under it from the wrist camera: wider than half its
    view at the jaws (54.6 mm: the 63 mm tennis ball did, Nov 5; a 16 mm brick doesn't)."""
    w = getattr(sk, "grasp_width", None)
    h = prm.HOVER_HEIGHT_M.value
    return w is not None and w > view_half_width(sk.geom, h, h)


def place_standoff(sk: Skills) -> float:
    """How far short of the container the approach stops while a large object is held: its half
    width and the place clearance, so it hangs clear of the rim until the arm rises."""
    return (getattr(sk, "grasp_width", None) or 0.0) / 2 + prm.PLACE_CLEARANCE_M.value


def over_by_front(sk: Skills, container: str) -> Result:
    """The base driven so the container's middle is under the gripper, from the front camera's
    last look at it (the approach's): its near edge on the floor plus half its measured width,
    away from the camera. For a held object that hides the container from the wrist camera
    (held_blocks_view): the cup's 95 mm leaves ~16 mm around the 63 mm ball."""
    det = sk.seen.get(f"front:{container}")
    width = sk.widths.get(container, 0.0)
    if det is None or width <= 0.0:
        return Result(False, f"no front-camera measure of the {container} to place by")
    near = sk.geom.front_point(((det.box[0] + det.box[2]) / 2, det.box[3]))
    if near is None:
        return Result(False, f"the {container}'s near edge isn't on the floor in the front camera")
    away = near[:2] - sk.geom.cams.T_base_cam[:2, 3]
    middle = near[:2] + away / np.linalg.norm(away) * width / 2
    delta = middle - np.asarray(sk.cmd_tcp()[:2], float)
    sk.ev("over_by_front", obj=container, delta=[round(float(v), 4) for v in delta], width_m=round(width, 4))
    return sk.move("base", delta=(float(delta[0]), float(delta[1])))


def place_height(sk: Skills, target: str, which: str) -> float:
    """The jaw tips' height for the place's "release" or "hover" over `target`, from what was
    measured (Nov 4; the demo's offsets before):
      release  the target's top (the approach's front camera) + how far the held object reaches
               below the jaws (the close) + PLACE_CLEARANCE_M: its bottom just over the top
      hover    the lowest height the target's whole width fits in the wrist view (the approach's
               front camera), at least LOOK_CLEARANCE_M over the release; just that clearance
               while the held object hides the target from the wrist camera (held_blocks_view:
               placed by the front camera, the view is of no use; Nov 6: the 27 cm shoe box's
               view asked a 26 cm hover the arm can't reach)
    The demo's heights for the same target are logged beside them, to compare. Without a
    measured height, the demo's absolute heights (made for its one container), noted."""
    h = sk.heights.get(target)
    if h is None or h <= 0.0:
        absolute = prm.RELEASE_ABOVE_FLOOR_M if which == "release" else prm.PLACE_HOVER_M
        sk.ev("place_height_absolute", target=target, which=which, height_m=absolute.value,
              why="the target's height wasn't measured")
        return absolute.value
    out = h + hang(sk) + prm.PLACE_CLEARANCE_M.value
    if which == "hover":
        out += prm.LOOK_CLEARANCE_M.value
        width = sk.widths.get(target, 0.0)
        if width > 0.0 and not held_blocks_view(sk) and target not in getattr(sk, "marked", {}):
            out = lowest_view_height(sk.geom, width, h, out)
    offsets = prm.demo_place_offsets()
    sk.ev("place_height", target=target, which=which, height_m=round(out, 4),
          demo_m=None if not offsets else round(h + offsets[which], 4))
    return out


def bring_into_view(sk: Skills, container: str) -> Result:
    """Base moves until the whole container is inside the wrist frame, aiming its visible box's
    centre at the spot under the gripper (where the taught brick's middle was). Coarse: the
    floor's Jacobian and SERVO_GAIN; the two-height location after it is the precise part. The
    main model only (Oct 28: with the cup out of view the fast one boxed the held brick as the
    cup). Stops if a move leaves the box further out of the frame than before. The approach
    parks a container by its near edge, so a cup 8 cm across sat ~4 cm past the reach point
    and ran off the frame at the place hover (Oct 28)."""
    worst = None
    for _ in range(int(prm.SERVO_MAX_LOOKS.value)):
        # One more look before giving up: the main model sometimes returns no box for a cup
        # close up that is plainly there (Oct 28, first full task: failed the step).
        det = sk.find(container, "wrist", fast_ok=False, rim=True) or sk.find(container, "wrist", fast_ok=False, rim=True)
        if det is None:
            return Result(False, f"no {container} in the wrist camera")
        x0, y0, x1, y1 = det.box
        out = max(-x0, 0) + max(-y0, 0) + max(x1 - 1, 0) + (x0 <= 0) + (y0 <= 0) + (x1 >= 1)
        if not out:  # the near side is hidden under the gripper anyway
            return Result(True, data={"det": det})
        if worst is not None and out > worst:
            return Result(False, f"the {container} went further out of view", {"box": det.box})
        worst = out
        j = sk.geom.jacobian(sk.height(), sk.roll)
        # Moving the TCP by d moves a floor point's image by j @ d: bring the centre to the spot.
        d = prm.SERVO_GAIN.value * np.linalg.solve(j, grasp_spot(sk.geom) - np.array(det.center))
        # The base, not the arm: a container ~4 cm past the reach point is past the vertical
        # gripper's reach at the place hover (Oct 28: refused at x 0.28). It shares the arm's
        # x (forward) and y (left) axes, so the same move vector drives it.
        r = sk.move("base", delta=(float(d[0]), float(d[1])))
        if not r.ok:
            return r
    return Result(False, f"the {container} stays partly out of the wrist frame")


def over_container(sk: Skills, container: str) -> Result:
    """Put the gripper over a stationary container (owner, Oct 27: it won't move): bring it
    wholly into the wrist view with the base, locate its opening's centre from one look with
    its rim height as the front camera measured it during the approach, and move over it once
    without looking again. Two looks 2.5 cm apart gave rim heights from -1.5 to 5.2 cm for the
    same cup (box widths vary by a few % between looks); the front camera gave 4.4 cm +/-0.25
    in 18 views (Oct 28)."""
    rim = sk.heights.get(container)
    if rim is None:
        return Result(False, f"no side-on measurement of the {container}'s height (the approach makes it)")
    for _ in range(int(prm.SERVO_MAX_LOOKS.value)):
        r = bring_into_view(sk, container)
        if not r.ok:
            return r
        # Its look, not another: a second look a second later got no box for a cup filling the
        # view, twice in one task (Oct 28, run 20261028T234620).
        det = r.data["det"]
        h = sk.height()
        delta = locate_from_one_view(sk.geom, round_centre(det.box), h, rim, sk.roll)
        sk.ev("located", obj=container, delta=[round(float(v), 4) for v in delta], rim_height=round(rim, 4))
        if np.linalg.norm(delta) > view_half_width(sk.geom, h, rim):
            # Not a container in view: the box wasn't of it (Oct 28: the held brick boxed as the cup).
            return Result(False, f"the {container} measures {np.linalg.norm(delta):.3f} m off, outside the view",
                          {"delta": delta.tolist()})
        if np.linalg.norm(delta) <= prm.REACH_TOL_M.value:
            r = sk.move("arm", delta=(float(delta[0]), float(delta[1]), 0.0))
            return Result(r.ok, r.reason, {**r.data, "rim_height": rim, "moved": delta.tolist()})
        # Further than the arm should reach vertically from here: the base takes it, look again.
        r = sk.move("base", delta=(float(delta[0]), float(delta[1])))
        if not r.ok:
            return r
    return Result(False, f"couldn't get over the {container} in {int(prm.SERVO_MAX_LOOKS.value)} looks")


def beside(sk: Skills, ref: str) -> Result:
    """Base, then arm: the reference object just beside where the held one will land."""
    r = sk.servo(ref, BesideGoal(tol_m=prm.REACH_TOL_M), part="base")
    return sk.servo(ref, BesideGoal(tol_m=prm.REACH_TOL_M)) if r.ok else r  # coarse here; precise at 3 cm


def lower_to_release(sk: Skills, target: str | None = None) -> Result:
    """Straight down to the release height over `target` (place_height); stops early if the held
    object meets something (the container's bottom)."""
    h = place_height(sk, target, "release") if target else prm.RELEASE_ABOVE_FLOOR_M.value
    # At the hover's tilt: the held object's lowest point is where the straight-down close
    # measured it (hang) for a ball, which is round; a long object tilted hangs lower.
    return sk.move("arm", height=h, until_contact=True, pitch=getattr(sk, "hover_pitch", GRASP_PITCH))


def release(sk: Skills) -> Result:
    """Open the jaws, at least as wide as for the grasp, and check they hold nothing any more:
    the demo's 44.4 mm left the 63 mm tennis ball held over the cup (Nov 5). First, that they
    still hold it (the Pi's hold watch: Skills.held): a ball lost on the way was "released" over
    the box and the check after, not seeing it on the floor, counted it in (the sim, Nov 18: 3 of
    5 ball trials; the Pi had logged each drop). Not held: no release, so not counted as placed,
    and the planner picks it again."""
    if not sk.held():
        sk.ev("dropped_before_release")
        return Result(False, "dropped it before the release (the jaws closed on nothing)", {"dropped": True})
    wider = getattr(sk, "grasp_open_mm", None)
    r = sk.grip("open", width=max(prm.OPEN_WIDTH.value, wider) if wider else None)
    if not r.ok:
        return r
    held = sk.held()
    return Result(not held, "still holding after opening" if held else "", {**r.data, "held": held})


def check_in(sk: Skills, obj: str, container: str) -> Result:
    """After the release: is the object on the floor in the front camera? Then it missed the
    container. The front camera looks across the floor from ~4 cm up, so an object inside a
    container taller than that is hidden by its wall, and a miss lands around the reach point,
    which it sees; the arm at the place height is out of its floor view (Oct 28 carry check).
    A miss hidden behind the container passes. The same find() as the approach, nothing else
    (owner, Oct 29: the wrist pixel counts had grown too hand-crafted)."""
    det = sk.find(obj, "front", fast_ok=False)
    marked = getattr(sk, "marked", {}).get(container)
    if det is not None and marked is not None:
        # Placed by its marker: a miss off the near rim lands in front of the face, the release
        # point `inside` behind it; a ball further off is another one (Nov 6: three on the floor).
        p = sk.geom.front_point(((det.box[0] + det.box[2]) / 2, det.box[3]))
        off = np.inf if p is None else float(np.hypot(p[0] - prm.REACH_POINT_X_M.value, p[1]))
        if off > prm.MARKED_MISS_SPAN.value * marked:
            sk.ev("place_check", obj=obj, target=container, on_floor=False, box=det.box,
                  far_m=None if p is None else round(off, 3), why="seen too far from the release to be it")
            return Result(True)
    if det is not None and marked is None and sk.widths.get(container, 0.0) > 0.0:
        # A miss lands by the container: one let go just over its rim falls within its width of
        # where it was let go (the reach point). Further off it's something else (Nov 4: a
        # basketball 2 m away boxed as the red block, and the retry drove for it).
        p = sk.geom.front_point(((det.box[0] + det.box[2]) / 2, det.box[3]))
        off = np.inf if p is None else float(np.hypot(p[0] - prm.REACH_POINT_X_M.value, p[1]))
        if off > sk.widths[container]:
            sk.ev("place_check", obj=obj, target=container, on_floor=False, box=det.box,
                  far_m=None if p is None else round(off, 3), why="seen too far from the release to be it")
            return Result(True)
    if det is not None and on_container(sk, det, container):
        return Result(True)
    sk.ev("place_check", obj=obj, target=container, on_floor=det is not None, box=None if det is None else det.box)
    if det is not None:
        return Result(False, f"the {obj} is on the floor, not in the {container}", {"box": det.box})
    return Result(True)


def on_container(sk: Skills, det, container: str) -> bool:
    """Whether the object's box in the check's frame is the container's own face: mostly inside
    the container's box (ON_CONTAINER_SHARE) and not reaching below its bottom, where an object
    fallen in front of it would (nearer the camera, lower in the image). The container asked of
    the main model in the same frame (Nov 4: the cup's green band boxed as the light green
    block)."""
    main = getattr(sk, "main", None)
    if main is None or not det.jpeg:
        return False
    c = main.box(det.jpeg, f"the {container} on the floor").value
    if c is None:
        return False
    x0, y0, x1, y1 = det.box
    area = (x1 - x0) * (y1 - y0)
    if area <= 0.0:
        return False
    share = max(0.0, min(x1, c[2]) - max(x0, c[0])) * max(0.0, min(y1, c[3]) - max(y0, c[1])) / area
    ok = share >= prm.ON_CONTAINER_SHARE.value and y1 <= c[3]
    if ok:
        sk.ev("place_check", obj=container, target=container, on_floor=False, box=det.box, container_box=c,
              share=round(share, 2), why="the box is on the container's face")
    return ok


def check_beside(sk: Skills, obj: str, ref: str) -> Result:
    """After the release, from the hover: the object beside the reference with about the
    intended gap (goals.placed_beside). Can't see both: passes, unchecked."""
    a, b = sk.find(obj, "wrist", fast_ok=False), sk.find(ref, "wrist", fast_ok=False)
    if a is None or b is None:
        sk.ev("place_check", obj=obj, target=ref, checked=False)
        return Result(True, f"couldn't see both the {obj} and the {ref} to check", {"checked": False})
    ok = placed_beside(a.box, b.box)
    sk.ev("place_check", obj=obj, target=ref, checked=True, ok=ok, box=a.box, ref_box=b.box)
    return Result(ok, "" if ok else f"the {obj} is not beside the {ref}", {"checked": True})


def put_down(sk: Skills, roll: float | None = None) -> Result:
    """Set the held object back on the floor over the reach point: hover there, down until its
    bottom is PLACE_CLEARANCE_M above the floor (hang: how far it reaches below the jaw tips),
    release, back up to the hover height. Not land(): that is for empty jaws, and a ball held
    2.6 cm below the tips met the floor first and was refused as "something" (Nov 15, run
    20261115T135116). A contact on the way is the held object on the floor: it lets go there.
    With `roll` (deg), the wrist turns to it at the hover first, so the object lies at that
    angle (repeated picks from different angles: run-skills trials --put-rolls); else roll 0."""
    let_go = hang(sk) + prm.PLACE_CLEARANCE_M.value
    turn = [] if roll is None else [lambda: sk.move("arm", roll=roll)]
    free = [] if body.has_base(getattr(sk, "robot", None)) else [  # the desk arm (PUT_DOWN_FREE_M)
        lambda: sk.move("arm", height=let_go + prm.PUT_DOWN_FREE_M.value)]
    for step in (lambda: hover_at(sk, prm.HOVER_HEIGHT_M), *turn, *free,
                 lambda: sk.move("arm", height=let_go, until_contact=True),
                 lambda: release(sk), lambda: hover_at(sk, prm.HOVER_HEIGHT_M)):
        r = step()
        if not r.ok:
            return r
    return Result(True)
