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

"""Layer 1, the primitives: the only code that drives motors and cameras (design doc
"v2 skills: three layers"). Every value comes from geometry.py (CALIB) or params.py (DEMO,
SPEC, RULE); the actions and chains above only compose these.

    move(part, ...)   arm: vertical straight-line move to a height over x, y, or by a delta,
                      optionally stopping at contact; base: a plain turn or a plain drive
    grip(open|close)  returns whether something is held
    find(obj, cam)    the object's box in a fresh frame, checked by colour; the fast model while
                      tracking an object already found, the main model otherwise or as backup
    servo(obj, cam, goal, part)  find -> goal.error -> goal.step -> move, until goal.done

Arm moves keep the gripper vertical (pitch 90 in the arm model with the homing-tick joint
zero). The Arm planner refuses joint targets outside the recorded range and paths below the
floor clearance before anything moves, and the Pi enforces z_min on every tick.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from gemma_bot.brain import body, params as prm
from gemma_bot.brain.arm import (
    ARM,
    FLOOR_CLEARANCE_M,
    GRIPPER,
    JAW_TIP_OFFSET_M,
    JOINT_LIMIT_MARGIN_DEG,
    NAMED_POSES,
    Arm,
    PlanError,
    plan_ee_line,
)
from gemma_bot.brain.cameras import on_plane, to_image
from gemma_bot.brain.client import RobotError
from gemma_bot.brain.geometry import Geometry, from_room, front_object_width, to_room, wrap_deg
from gemma_bot.brain.goals import Detection
from gemma_bot.brain.vision import (
    JawOutline,
    Look,
    look_matches,
    measured_angle_of,
    sample_look,
    snap_box,
)

VERTICAL = 90.0  # convention: the arm model's pitch for a gripper pointing straight down
# The gripper's working tilt (this robot's: straight down unless it says, robot.toml grasp_pitch_deg).
GRASP_PITCH = prm.GRASP_PITCH_DEG.value


def tilt_drop(pitch: float) -> float:
    """How far the jaws' lowest point is below where it is straight down, for the same TCP height:
    tilted, the tips' far corner (ARM.jaw_half_width_m * cos) less the tips' own rise
    (JAW_TIP_OFFSET_M * (1 - sin)). 0 straight down; 1.6 mm for the PiPER's Pika at 75 deg, whose
    corners rubbed the table at the 4 mm land and stalled the close beside the brick (Nov 19, runs
    20261119T094628, T094245). Every height here is the jaws' lowest point over the floor."""
    p = math.radians(pitch)
    return ARM.jaw_half_width_m * math.cos(p) - JAW_TIP_OFFSET_M * (1.0 - math.sin(p))


@dataclass
class Result:
    ok: bool
    reason: str = ""
    data: dict = field(default_factory=dict)


def pi_refused(e: RobotError) -> bool:
    """The Pi turned the command down in its checks (HTTP 409: a joint limit, the floor guard):
    the same command from the same pose is refused again. Not when it was busy or left auto
    mode, which are 409s too."""
    msg = str(e)
    return "HTTP 409" in msg and "busy" not in msg and "not in auto mode" not in msg


class Skills:
    _last_moved: str | None = None  # "arm" or "base": what moved last, for the settle before a frame

    def __init__(self, robot, arm: Arm, geom: Geometry, log=None, main=None, fast=None):
        self.robot, self.arm, self.geom, self.log = robot, arm, geom, log
        self.main, self.fast = main, fast  # box models: the main one (26B) and the fast one (E2B)
        self.roll = 0.0
        self.gripping: str | None = None  # the object the jaws last closed on (actions.close), until they open
        self.hover_pitch = GRASP_PITCH  # the gripper's tilt at the last hover_at (actions.hover_at)
        self.seen: dict[str, Detection] = {}  # the last detection of each object, per camera
        self.jaws = JawOutline(prm.JAW_COLOUR)  # the jaws as the wrist frames since the last grip show them
        # Each object's last wrist sighting as a point in the arm's frame (its box centre on the
        # plane at half its height): where the arm's moves since should show it (find). Dropped
        # when the base moves or the gripper closes (a held object moves with the camera). With it
        # its box's size times the camera's distance to it then: its size in view from elsewhere.
        self.wrist_at: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Where each object was last seen on the floor, in the room (geometry.to_room: the base's
        # wheel odometry), so a later step turns straight towards it (actions.look_around).
        self.memory: dict[str, np.ndarray] = {}
        # The task's objects not seen yet (task_loop.locate), looked for in the front frames the
        # task takes anyway, once per new view (_spot): their headings in the room, checked.
        self.pending: list[str] = []
        self._spotted_from: list[float] = []
        self.heights: dict[str, float] = {}  # object heights measured side-on by the front camera
        self.widths: dict[str, float] = {}  # and their widths across its view (geometry.front_object_width)
        # How far the held object reaches below the jaw tips: their height above the floor when
        # they closed on it (actions.close); None until a grasp.
        self.held_below: float | None = None
        # The object's width across the jaws, as measured before the grasp (actions.open_to_fit);
        # None when it wasn't.
        self.grasp_width: float | None = None
        self.grasp_open_mm: float | None = None  # how wide the jaws opened for the grasp (open_to_fit)
        # Each object's side profile, measured at the end of its approach (front camera): the
        # heights where it is widest (actions.approach); and the grasp plan (actions.plan_grasp).
        self.widest: dict[str, tuple[float, float]] = {}
        self.rounded: dict[str, bool] = {}  # an object's shape from the wrist depth (actions.measure_by_depth)
        self.grasp_plan: dict | None = None
        self._height_fallbacks: set[str] = set()  # objects whose height wasn't measured (logged once)
        # Each object's colour per camera, sampled from the main model's boxes (vision.Look):
        # the fast model's boxes must match it.
        self.looks: dict[str, Look | None] = {}
        self._roll_range = None
        self._roll_ranges: dict[tuple, tuple[float, float]] = {}  # free-yaw arms: per spot (roll_range)
        # The Arm's whole-arm floor clearance from the measured floor, where the arm works (the
        # reach point): the plane's height at x 0 is off by its tilt there (a few mm), and with the
        # jaw tips 9.7 mm past the TCP (Oct 30) the final look's descent ends just above the
        # clearance, a free move under that guard.
        self.arm.floor_z = geom.floor(prm.REACH_POINT_X_M.value, 0.0) - JAW_TIP_OFFSET_M
        self.arm.z_min = self.arm.floor_z + FLOOR_CLEARANCE_M + JAW_TIP_OFFSET_M

    def ev(self, name: str, **kw) -> None:
        if self.log is not None:
            self.log.ev(name, **kw)

    def odom(self) -> np.ndarray | None:
        """The base's pose from its wheel odometry (x, y in metres, theta in radians), or None."""
        o = self.robot.status().get("odom")
        return None if o is None else np.array([o["x"], o["y"], math.radians(o["theta_deg"])])

    def remember(self, obj: str, p, width: float = 0.0, range_error: float | None = None) -> None:
        """Note where `obj` is: arm-frame floor point p, kept in the room, and its width across
        the front camera's view and the sighting's distance error along its line of sight
        (geometry.front_range_error) when measured (for tracking it from memory: start_from_memory)."""
        o = self.odom()
        if o is None:
            return
        self.memory[obj] = to_room(self.geom.cams, p, o)
        if width > 0.0:
            self.__dict__.setdefault("memory_width", {})[obj] = width
        if range_error is not None:
            self.__dict__.setdefault("memory_range_error", {})[obj] = range_error
        pending = getattr(self, "pending", [])
        if obj in pending:
            pending.remove(obj)
        self.ev("remember", obj=obj, room=[round(float(v), 3) for v in self.memory[obj]])

    def _spot(self, jpeg: bytes, looking_for: str) -> None:
        """The task's objects not seen yet, looked for in this front frame (the main model, one
        call each), if the base faces a view not checked for them yet: a new heading half the
        view's width or more from the ones checked. Nov 11: the cup, missed in the starting view,
        was looked for with 11 turns and looks of its own after the brick's pick."""
        todo = [o for o in getattr(self, "pending", []) if o != looking_for and o != getattr(self, "holding", None)]
        if not todo or self.main is None:
            return
        odom = self.odom()
        if odom is None:
            return
        half = self.geom.front_view_deg() / 2
        checked = self.__dict__.setdefault("_spotted_from", [])
        if any(abs(wrap_deg(math.degrees(odom[2] - h))) < half for h in checked):
            return
        checked.append(float(odom[2]))
        for o in todo:
            a = self.main.box(jpeg, f"the {o} on the floor")
            if a.value is None or a.value[3] < self.geom.front_horizon_v():
                continue
            p = self.geom.front_point(((a.value[0] + a.value[2]) / 2, a.value[3]))
            if p is not None:
                self.ev("spotted", obj=o, box=[round(float(v), 4) for v in a.value])
                self.remember(o, p)

    def track(self, obj: str, det: Detection) -> None:
        """From this front sighting on (an approach), `obj` is where it was seen, give or take its
        own width (geometry.front_object_width) across the line of sight and that plus the
        sighting's distance error along it (geometry.front_range_error): a sighting further off
        is another thing (find)."""
        uv = ((det.box[0] + det.box[2]) / 2, det.box[3])
        p = self.geom.front_point(uv)
        width = front_object_width(self.geom, det.box)
        o = self.odom()
        if p is not None and width > 0.0 and o is not None:
            self.__dict__.setdefault("_tracks", {})[obj] = (to_room(self.geom.cams, p, o), width, self.geom.front_range_error(uv))

    def start_from_memory(self, obj: str) -> Detection | None:
        """A sighting of `obj` at its remembered place (the stand-in an approach steers on), with
        it tracked from there, if it's remembered with its width and the place is in the frame;
        else None. For a look that misses an object just turned to by memory (Nov 11, run
        20261111T192651: the bowl 30 cm ahead, sharp, missed by name; a full look round found it
        where it was remembered, ~25 s). The track allows the remembered sighting's distance error
        along the line of sight, as track() allows a fresh one's: with none, a ball remembered from
        far was seen 11-12 cm further along it and thrown out as a jump for 8 looks (run
        20261117T194802-plan; open item 1)."""
        w = self.memory.get(obj)
        width = self.__dict__.get("memory_width", {}).get(obj)
        if w is None or not width:
            return None
        range_error = self.__dict__.get("memory_range_error", {}).get(obj, 0.0)
        self.__dict__.setdefault("_tracks", {})[obj] = (np.asarray(w, float), width, range_error)
        det = self._stand_in(obj, b"")
        if det is None:
            self.untrack(obj)
        else:
            self.ev("start_from_memory", obj=obj)
        return det

    def untrack(self, obj: str) -> None:
        self.__dict__.get("_tracks", {}).pop(obj, None)

    def forget(self, obj: str) -> None:
        """`obj`'s remembered place and track dropped: it wasn't there (servo, MEMORY_ARRIVED_LOOKS)."""
        self.memory.pop(obj, None)
        self.__dict__.get("memory_width", {}).pop(obj, None)
        self.__dict__.get("memory_range_error", {}).pop(obj, None)
        self.untrack(obj)

    def _tracked(self, obj: str, p, jpeg: bytes, uv=None) -> Detection | None:
        """None if `obj`'s front sighting at floor point p is where it's tracked (and the track
        follows it); else, a jump to another thing: a sighting at the tracked place, from the
        odometry, for the approach to steer on (not kept: by "memory"), or nothing if that's out
        of the frame. Nov 11 (run 20261111T182658): a second white thing 0.5-1 m past the cup was
        boxed as the cup mid-approach five times; the base turned to it, lost both, and looked
        all round each time (270 s for the place). Across the line of sight within the object's
        width; along it, also within the track's own distance error: a far sighting's distance is
        the front camera's weak point (Nov 15, run 20261115T134415: a ball tracked from 0.60 m was
        seen 67 mm further along its line of sight from 0.33 m, 6 mm across, and every look was
        thrown out as a jump; the approach never finished)."""
        tr = self.__dict__.get("_tracks", {}).get(obj)
        o = None if tr is None or p is None else self.odom()
        if o is None:
            return None
        w = to_room(self.geom.cams, p, o)
        jump = float(np.linalg.norm(w - tr[0]))
        q = from_room(self.geom.cams, tr[0], o)  # the tracked place, from where the base is now
        sight = np.asarray(p[:2], float) - self.geom.cams.T_base_cam[:2, 3]
        sight /= np.linalg.norm(sight)  # the object is never at the camera
        d = np.asarray(p[:2], float) - np.asarray(q[:2], float)
        along, across = float(d @ sight), float(abs(d[0] * sight[1] - d[1] * sight[0]))
        range_error = tr[2] if len(tr) > 2 else 0.0
        if across <= tr[1] and abs(along) <= tr[1] + range_error:
            self._tracks[obj] = (w, tr[1], min(range_error, self.geom.front_range_error(uv)) if uv else range_error)
            return None
        self.ev("jumped", obj=obj, jump_m=round(jump, 3), width_m=round(tr[1], 3), along_m=round(along, 3),
                across_m=round(across, 3), range_error_m=round(range_error, 3) if range_error != float("inf") else None)
        return self._stand_in(obj, jpeg, o) or Detection(box=[], jpeg=jpeg, by="none")

    def _stand_in(self, obj: str, jpeg: bytes, odom=None) -> Detection | None:
        """A sighting of a tracked `obj` at its tracked place (from the odometry), for an approach
        to steer on when a look jumped to another thing or missed it; None if it isn't tracked or
        the place is out of the frame. Not kept, not remembered (by "memory")."""
        tr = self.__dict__.get("_tracks", {}).get(obj)
        o = odom if odom is not None else (None if tr is None else self.odom())
        if o is None:
            return None
        q = from_room(self.geom.cams, tr[0], o)
        uv = to_image(self.geom.cams.front, self.geom.cams.T_base_cam, [q[0], q[1], self.geom.floor_seen_z])
        if uv is None or not (0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0):
            return None
        u, v = float(uv[0]), float(uv[1])
        return Detection(box=[u, v, u, v], jpeg=jpeg, by="memory")

    def remembered(self, obj: str) -> np.ndarray | None:
        """Where `obj` was last seen, in the arm frame from where the base is now; None if never."""
        w = self.memory.get(obj)
        o = None if w is None else self.odom()
        return None if o is None else from_room(self.geom.cams, w, o)

    def tcp(self) -> np.ndarray:
        """The measured TCP (forward kinematics of the measured joints)."""
        return self.arm.tcp()[:3, 3]

    def cmd_tcp(self) -> np.ndarray:
        """The commanded TCP: where moves start from. The measured one hangs ~1 cm off it at
        reach (Oct 27: a land planned from it moved 9 mm sideways and tripped the contact stop)."""
        return self.arm.calib.fk(self.arm.targets())[:3, 3]

    def object_height(self, obj: str | None) -> float:
        """An object's height above the floor: as the front camera measured it on the approach
        (actions.approach), else the taught object's (logged once per object). Oct 31: the
        light green and light blue blocks measure ~22 mm, twice the brick the values were set
        for; the measurement scatters ~2 mm."""
        h = self.heights.get(obj) if obj else None
        if h is not None and h > 0.0:
            return h
        if obj and obj not in self._height_fallbacks:
            self._height_fallbacks.add(obj)
            self.ev("object_height_fallback", obj=obj, height_m=prm.TAUGHT_OBJECT_HEIGHT_M.value)
        return prm.TAUGHT_OBJECT_HEIGHT_M.value

    def final_look_height(self, obj: str | None) -> float:
        """Jaw tips this high above the floor for the last look at `obj`: clear of its top."""
        return self.object_height(obj) + prm.LOOK_CLEARANCE_M.value

    def height(self) -> float:
        """The jaws' lowest point above the floor under the gripper (straight down: the TCP above
        the floor TCP; tilted, less tilt_drop)."""
        p = self.tcp()
        return float(p[2] - self.geom.floor(p[0], p[1]) - tilt_drop(GRASP_PITCH))

    # --- move ---

    def move(self, part: str = "arm", *, xy=None, height: float | None = None, delta=None,
             roll: float | None = None, until_contact: bool = False, speed: float | None = None,
             pitch: float = GRASP_PITCH) -> Result:
        """One plain move.

        arm: to `height` (jaw tips above the floor) over TCP `xy` (default: where it is), or by
        `delta` (dx, dy, dz in metres); `roll` turns the wrist; `pitch` tilts the gripper (the arm
        model's, down from horizontal: VERTICAL points it straight down); until_contact: the Pi stops the
        move where the TCP meets something (data["contact_z"]), searching at most
        LAND_SEARCH_M past the goal. Refused, with nothing sent, out of reach or too low.
        base: `delta` = (dx, dy) in metres or `roll` = a turn in degrees, never both: a
        combined turn and strafe left the body unturned (Oct 27).
        """
        if part == "base":
            return self._move_base(delta, roll)
        p = self.cmd_tcp()
        roll = self.roll if roll is None else roll
        if delta is not None:
            goal = p + np.asarray(delta, float)
        else:
            x, y = (p[0], p[1]) if xy is None else xy
            tcp_h = p[2] - self.geom.floor(p[0], p[1]) if height is None else height + tilt_drop(pitch)
            goal = np.array([x, y, self.geom.floor(x, y) + tcp_h])
        floor = self.geom.floor(goal[0], goal[1])
        # The Pi's floor guard applies to the jaw tips, JAW_TIP_OFFSET_M below the TCP: a move whose
        # tips start or end within the free-move clearance gets its own guard just under it (a lift
        # from the floor was refused by the default one, which sits above its start: Oct 27 teach).
        clear = FLOOR_CLEARANCE_M + JAW_TIP_OFFSET_M
        drop = tilt_drop(pitch)
        h_from, h_to = p[2] - self.geom.floor(p[0], p[1]) - drop, goal[2] - floor - drop
        # On the line counts as low: the split below ends a move there, and the free-move guard
        # sits above the jaw tips at the line (Oct 28: all 5 descents refused by the Pi).
        low = min(h_from, h_to) < clear or bool(np.isclose(min(h_from, h_to), clear))
        if low and not until_contact and speed is None and max(h_from, h_to) > clear:
            # Only the part below the clearance at the near speed: a 13 cm lift from the floor
            # took 13 s, a 10 -> 3 cm descent 7 s, all at 1 cm/s (Oct 28 trials).
            mid = p + (goal - p) * (clear - h_from) / (h_to - h_from)
            down = h_to < h_from
            r = self.move("arm", delta=tuple(mid - p), roll=roll, pitch=pitch,
                          speed=prm.FREE_SPEED_MPS.value if down else prm.NEAR_SPEED_MPS.value)
            if not r.ok:
                return r
            return self.move("arm", delta=tuple(goal - self.cmd_tcp()), roll=roll, pitch=pitch,
                             speed=prm.NEAR_SPEED_MPS.value if down else prm.FREE_SPEED_MPS.value)
        speed = speed or (prm.NEAR_SPEED_MPS.value if low else prm.FREE_SPEED_MPS.value)
        search = prm.LAND_SEARCH_M.value if until_contact else 0.0
        # Low and contact-stop moves get a guard just under them; the Pi checks the jaw tips, so
        # their offset too. A contact-stop move without one got the Pi's built-in default, which
        # predates the joint-zero fix (-0.050, the floor is ~-0.126): refused (Oct 27 place-in).
        z_min = min(goal[2], p[2]) - search - JAW_TIP_OFFSET_M - prm.LOW_MOVE_GUARD_M.value
        if not (low or until_contact):
            # A free move keeps the free-move guard, but never above its own lowest jaw tips (a
            # straight line's lowest point is an end the skill chose): the final look's descent
            # ends with the tips 0.3 mm over the free-move clearance (tips 9.7 mm past the TCP,
            # Oct 30), as Arm.joint_z_min does for joint moves.
            z_min = min(self.arm.z_min, z_min)
        try:
            if until_contact:
                wps, durs = plan_ee_line(self.arm.calib, self.arm.targets(), goal.tolist(), pitch, roll, speed,
                                         z_min=goal[2] - search)
                res = self.robot.trajectory(wps, durs, z_min=z_min, contact_stop=True).get("result", {})
            else:
                self.arm.move_to(goal.tolist(), pitch_deg=pitch, roll_deg=roll, speed=speed, z_min=z_min)
                res = {}
        except PlanError as e:
            return Result(False, f"can't move there: {e}", {"goal": goal.round(4).tolist(), "refused": True})
        except RobotError as e:  # refused or stopped on the Pi: a failed step, not a crash
            return Result(False, f"the robot refused or stopped the move: {e}",
                          {"goal": goal.round(4).tolist(), "refused": pi_refused(e)})
        self.roll = roll
        self._last_moved = "arm"
        data = {"goal": goal.round(4).tolist(), "floor": round(floor, 4), "contact": False}
        if res.get("contact"):
            data.update(contact=True, contact_z=float(res["z_meas"]), detector=res.get("how"))
            # The Pi's own numbers, for judging a contact afterwards (LeKiwi open issue 16): the
            # sag it learnt at the start, the commanded height when it fired, how far in.
            data.update(free_gap_mm=res.get("free_gap_mm"), contact_z_cmd=res.get("z_cmd"), contact_t=res.get("t"))
        if res.get("gap_trace") is not None:  # the Pi's watch record of a contact-stop move (open issue 16)
            data.update(moving_since=res.get("moving_since"), free_gap_mm=res.get("free_gap_mm"), gap_trace=res["gap_trace"])
        self.ev("move", part="arm", **data)
        return Result(True, data=data)

    def _move_base(self, delta, turn) -> Result:
        if (delta is None) == (turn is None):
            return Result(False, "base: give a drive (dx, dy) or a turn, one at a time")
        if not body.has_base(self.robot):
            return Result(False, f"this robot has no base to {'turn' if turn is not None else 'drive'}")
        self.wrist_at.clear()  # the arm's frame moves with the base
        # The Pi ends a base move once within its tolerance of the goal, so a move asks for that
        # much more, in the same direction, to end where it was meant to.
        lim = body.base_limits(self.robot)
        if turn is not None:
            turn = float(turn)
            short = lim.turn_tol_deg
            if abs(turn) + short > lim.max_turn_deg:
                # Over the Pi's one-command limit with the stop-short added: two halves (Oct 28:
                # a look-around's turn back from facing backwards was refused).
                first = self._move_base(None, turn / 2)
                return self._move_base(None, turn / 2) if first.ok else first
            res = self.robot.base(dtheta_deg=turn + math.copysign(short, turn), theta_speed=prm.BASE_TURN_DPS.value)
        else:
            d = np.asarray(delta, float)
            n = float(np.linalg.norm(d))
            d = d * (n + lim.pos_tol_m) / n if n > 0 else d
            if np.max(np.abs(d)) > lim.max_move_m:
                # Over the Pi's one-command limit with the stop-short added: two halves.
                half = (float(delta[0]) / 2, float(delta[1]) / 2)
                first = self._move_base(half, None)
                return self._move_base(half, None) if first.ok else first
            res = self.robot.base(dx=float(d[0]), dy=float(d[1]), speed=prm.BASE_SPEED_MPS.value)
        self._last_moved = "base"
        moved = res.get("result", {}).get("moved")
        self.ev("move", part="base", delta=None if delta is None else list(delta), turn=turn, moved=moved)
        return Result(True, data={"moved": moved})

    def move_measured(self, delta) -> Result:
        """A sideways arm move of `delta` (dx, dy) as the encoders measure it: after the move, the
        shortfall is commanded again until the measured TCP is within the servo tolerance of
        where it should be, or a correction doesn't move it (the motors ignore ~1-2 mm commands:
        8 corrections left 1.2 and 2.2 mm, Oct 28 run 20261028T221138). The arm has play in its
        reach: after the 3 cm descent it sat ~12 mm short of its command, a forward step then
        went ~3.5 mm too far, a 2 mm reversal didn't move it at all; the camera saw the same as
        the encoders (Oct 28 trials, 20261028T215239)."""
        # The wrist camera's offsets are in the gripper's own heading (Geometry: as if over the
        # reach point, straight ahead): turned by the arm's heading into the arm's frame. LeKiwi's
        # base faces its objects (under 5 deg off); the desk arm reaches to the side (Nov 15).
        at = self.tcp()[:2]
        c, s = math.cos(math.atan2(at[1], at[0])), math.sin(math.atan2(at[1], at[0]))
        delta = (c * delta[0] - s * delta[1], s * delta[0] + c * delta[1])
        want = at + np.asarray(delta, float)
        r = self.move("arm", delta=(float(delta[0]), float(delta[1]), 0.0))
        tick = 2 * math.pi / self.arm.calib.resolution  # one encoder step, rad
        n = 0
        for n in range(int(prm.SERVO_MAX_LOOKS.value)):
            if not r.ok:
                return r
            self._settle()
            now = self.tcp()[:2]
            miss = want - now
            if np.linalg.norm(miss) <= prm.SERVO_TOL_M.value:
                break
            if n > 0 and np.linalg.norm(now - at) <= tick * np.linalg.norm(self.tcp()):  # the last correction didn't move it
                break
            at = now
            r = self.move("arm", delta=(float(miss[0]), float(miss[1]), 0.0))
        self.ev("move_measured", delta=[round(float(v), 4) for v in delta], corrections=n,
                miss=[round(float(v), 4) for v in want - self.tcp()[:2]])
        return r

    @property
    def roll_range(self) -> tuple[float, float]:
        """(min, max) wrist roll keeping the roll joint within ROLL_FROM_REST_DEG of its rest
        angle and inside its limits (owner's rule, Oct 27), wherever the gripper may be after
        the line-up: within REACH_TOL_M of the reach point (Oct 29 trial 2: computed over the
        reach point only, the range's end was refused 1.4 cm further out, where the same roll
        needs a slightly different joint angle: \"arm_wrist_roll would hit its limit\")."""
        x0, tol = prm.REACH_POINT_X_M.value, prm.REACH_TOL_M.value
        if ARM.kin.free_yaw:
            # A turn about the vertical (Chain.free_yaw) reaches differently across the table and
            # with height (the PiPER tilted 75 deg: +/-60 deg at 10 cm up, +/-90 from 6 cm down;
            # J5's limit 1-5 deg sooner at y -0.08 than at y 0: refused, sim Nov 19): around where
            # the gripper is, at its height, once per spot (a look recomputing it took 6 s).
            x, y, z = self.cmd_tcp()
            h = float(z - self.geom.floor(x, y))
            key = tuple(round(float(v) / tol) for v in (x, y, h))
            if key not in self._roll_ranges:
                spots = [(x, y), (x - tol, y), (x + tol, y), (x, y - tol), (x, y + tol)]
                ranges = [self._roll_range_at(sx, sy, *self._roll_joint_span(), h) for sx, sy in spots]
                self._roll_ranges[key] = (max(r[0] for r in ranges), min(r[1] for r in ranges))
            return self._roll_ranges[key]
        if self._roll_range is None:
            # Along x: the roll is set relative to the gripper's azimuth, so sideways moves leave
            # the joint as it is; reaching in or out changes it (the trial 2 refusal was outward).
            spots = [(x0 - tol, 0.0), (x0, 0.0), (x0 + tol, 0.0)]
            jmin, jmax = self._roll_joint_span()
            ranges = [self._roll_range_at(x, y, jmin, jmax) for x, y in spots]
            self._roll_range = (max(r[0] for r in ranges), min(r[1] for r in ranges))
        return self._roll_range

    def _roll_joint_span(self) -> tuple[float, float]:
        """The roll joint's allowed angles (deg): ROLL_FROM_REST_DEG either side of its rest, inside its limits."""
        joint = ARM.roll
        lo, hi = self.arm.calib.limits(joint)
        rest, span = NAMED_POSES["rest"][joint], prm.ROLL_FROM_REST_DEG.value
        return max(rest - span, lo + JOINT_LIMIT_MARGIN_DEG), min(rest + span, hi - JOINT_LIMIT_MARGIN_DEG)

    def _roll_range_at(self, x: float, y: float, jmin: float, jmax: float,
                       h: float | None = None) -> tuple[float, float]:
        """The rolls whose wrist-roll joint angle (deg) stays within jmin..jmax with the vertical
        gripper over (x, y) at the hover height (or the TCP h above the floor TCP): each roll
        planned as align does it, a turn in place from the pose at roll 0 (one IK step, not a
        line from "ready")."""
        cal, joint = self.arm.calib, ARM.roll
        at = [x, y, self.geom.floor(x, y) + (prm.HOVER_HEIGHT_M.value if h is None else h)]
        hover0 = plan_ee_line(cal, dict(NAMED_POSES["ready"]), at, GRASP_PITCH, 0.0, prm.FREE_SPEED_MPS.value, -1.0)[0][-1]

        def joint_at(roll):
            wps, _ = plan_ee_line(cal, hover0, at, GRASP_PITCH, roll, prm.FREE_SPEED_MPS.value, -1.0)
            return wps[-1][joint]

        j0 = joint_at(0.0)
        try:
            toward_less = joint_at(-90.0) < j0  # convention: a quarter turn shows which way the joint goes
        except PlanError:  # past what the arm reaches (the PiPER tilted 75 deg turns +/-73 at most, Nov 19)
            toward_less = joint_at(-30.0) < j0  # convention: a smaller turn shows it too

        def roll_for(target):
            """The roll whose joint angle is `target`, found by halving along the planner's own
            IK: the joint isn't linear in the roll (a two-point slope put a -160 deg roll at
            98.5 joint units, the planner at 100.5: refused, Oct 28 full task). It returns the
            inner side, a roll the planner accepts."""
            inner, outer = 0.0, -180.0 if (target < j0) == toward_less else 180.0  # convention: half a turn either way
            for _ in range(10):  # convention: halvings: 180 deg / 2^10, under 0.2 deg
                mid = (inner + outer) / 2
                try:
                    reached = (joint_at(mid) - target) * (target - j0) >= 0
                except PlanError:  # past the joint's limit
                    reached = True
                inner, outer = (inner, mid) if reached else (mid, outer)
            return inner

        return tuple(sorted((roll_for(jmin), roll_for(jmax))))

    def _settle(self) -> None:
        """Wait before a frame until the arm has stopped, at most LOOK_SETTLE_S: stopped when the
        measured TCP moved less than one encoder tick's worth between two reads a control tick
        apart (reads closer together returned the same sample and called a moving arm still:
        Oct 28, every wait 0.03 s). After a base move the full wait: nothing measures the
        body's coasting."""
        end = time.monotonic() + prm.LOOK_SETTLE_S.value
        t0, waited = time.monotonic(), "full"
        if self._last_moved == "arm":
            tick = 2 * math.pi / self.arm.calib.resolution  # one encoder step, rad
            prev = self.tcp()
            while time.monotonic() < end:
                time.sleep(prm.CONTROL_PERIOD_S.value)
                cur = self.tcp()
                if np.linalg.norm(cur - prev) <= tick * np.linalg.norm(cur):  # the tick's TCP motion at this reach
                    waited = "still"
                    break
                prev = cur
        if waited == "full":
            time.sleep(max(end - time.monotonic(), 0.0))
        self.ev("settle", after=self._last_moved, how=waited, s=round(time.monotonic() - t0, 3))

    # --- find ---

    def frame(self, cam: str, tag: str = "look") -> bytes | None:
        """A frame captured after this call, or None. A failed request re-measures the Mac-Pi
        clock offset and tries once more: the Pi has no time source and its clock jumped ~36 s
        mid-run (Oct 27 trials), so "a frame after now" asked for one from its future (HTTP 504)."""
        if not body.has_camera(self.robot, cam):
            self.ev("frame_failed", cam=cam, error=f"this robot has no {cam} camera")
            return None
        self._settle()
        try:
            jpeg, _ = self.robot.frame(cam, after=time.time())
        except RobotError as e:
            self.ev("frame_retry", cam=cam, error=str(e))
            self.robot._clock_offset = None  # the next request measures it again
            try:
                jpeg, _ = self.robot.frame(cam, after=time.time())
            except RobotError as e2:
                self.ev("frame_failed", cam=cam, error=str(e2))
                return None
        if self.log is not None:
            self.log.frame(f"{cam}_{tag}", jpeg)
        return jpeg

    def find(self, obj: str, cam: str = "wrist", angle: bool = False, fast_ok: bool = True,
             rim: bool = False) -> Detection | None:
        """The object's box in a fresh `cam` frame, or None. The main model (26B) chooses: on
        first sight, and on the front camera within CLOSE_CHOICE_M, where it compares the
        objects in view (a light green block among a green and a red one); each of its boxes
        samples the object's colour in this camera (vision.Look). Tracking an object already
        seen, the fast model answers first; its box must match that sample (E2B boxes
        something even when nothing is there), else the main model is asked. No colour words
        are read here: the models judge them. The wrist box is snapped to the object's colour
        blob. angle: also its long-side angle."""
        jpeg = self.frame(cam)
        if jpeg is None:
            return None
        # rim: a container seen from above, close: "the rim of the paper cup" found it in 55 of 55
        # saved wrist frames, "the paper cup on the floor" in 49, none of the 6 where its middle was
        # under the held brick and the jaws (Oct 28 replay); the boxes differ only below the rim,
        # which round_centre and the in-view test don't use, and the place check wants the
        # opening the rim encloses.
        if cam == "front":
            self._spot(jpeg, obj)
        prompt = f"the rim of the {obj}" if rim else f"the {obj} on the floor"
        key = f"{cam}:{obj}"
        tracked = self.seen.get(key)
        close = cam == "front" and tracked is not None and self._front_distance(tracked) <= prm.CLOSE_CHOICE_M.value
        cam_pose = self.arm.tcp() @ self.geom.cams.T_tcp_cam if cam == "wrist" else None
        a, by = None, ""
        if cam == "wrist":
            self.jaws.see(jpeg)
        jaw = self.jaws if cam == "wrist" else None  # the jaws show in the wrist view only
        if tracked is not None and self.fast is not None and fast_ok and not close:
            a = self.fast.box(jpeg, prompt)
            by = "fast"
            if a.value is not None and cam == "wrist":
                # Onto the object's colour blob before it's judged: a box a brick's width off it,
                # on the arm's shadow, failed the colour check and the main model then missed the
                # brick in plain view (5 of 6 sim picks, run 20261125T150025-skills-pick).
                a.value = snap_box(jpeg, a.value, look=self.looks.get(key), jaw_colour=self.jaws)[0]
            if a.value is None or not look_matches(jpeg, a.value, self.looks.get(key), jaw_colour=jaw)[0]:
                self.ev("fast_miss", obj=obj, cam=cam, box=a.value)
                a = None
            elif cam_pose is not None and not self._where_tracked(key, a.value, cam_pose):
                self.ev("fast_miss", obj=obj, cam=cam, box=a.value, why="not where the arm's moves put it")
                a = None
        if a is None:
            if self.main is None:
                return None
            a, by = self.main.box(jpeg, prompt), "main"
        if a.value is None:
            self.ev("find", obj=obj, cam=cam, found=False, box=a.value, by=by)
            # Tracked (an approach on): a miss steers on its tracked place, not ends the approach
            # (Nov 11, run 20261111T184111: the cup in plain view 25 cm ahead, missed by name twice
            # after a small move; each time the approach gave up and looked all round).
            return self._stand_in(obj, jpeg) if cam == "front" else None
        if cam == "front" and a.value[3] < self.geom.front_horizon_v():
            # Nothing on the floor ends above the horizon: the held object's tips show there
            # when carried at the hover (Oct 28 check).
            self.ev("find", obj=obj, cam=cam, found=False, box=a.value, by=by, why="above the horizon")
            return None
        if by == "main":
            self.looks[key] = sample_look(jpeg, a.value, jaw_colour=jaw)
        look = self.looks.get(key)
        box = snap_box(jpeg, a.value, look=look, jaw_colour=self.jaws)[0] if cam == "wrist" else list(a.value)
        if cam == "front":
            uv = ((box[0] + box[2]) / 2, box[3])
            stand_in = self._tracked(obj, self.geom.front_point(uv), jpeg, uv)
            if stand_in is not None:
                return stand_in if stand_in.box else None
        det = Detection(box=[round(float(v), 4) for v in box], jpeg=jpeg, by=by, look=look, jaws=jaw)
        if cam_pose is not None:
            p = on_plane(self.geom.cams.wrist, cam_pose, det.center, self.geom.floor_seen_z + self.object_height(obj) / 2)
            if p is not None:
                size = np.array([det.box[2] - det.box[0], det.box[3] - det.box[1]])
                self.wrist_at[key] = (p, size * float(np.linalg.norm(p - cam_pose[:3, 3])))
        if angle:
            det.angle_deg, det.angle_how = measured_angle_of(jpeg, box, look, jaw_colour=jaw or prm.JAW_COLOUR)
        self.seen[f"{cam}:{obj}"] = det
        if cam == "front":
            uv = ((box[0] + box[2]) / 2, box[3])
            p = self.geom.front_point(uv)  # its near edge on the floor
            if p is not None:
                self.remember(obj, p, front_object_width(self.geom, box), self.geom.front_range_error(uv))
        self.ev("find", obj=obj, cam=cam, found=True, box=det.box, by=by, angle=det.angle_deg)
        return det

    def _where_tracked(self, key: str, box, cam_pose: np.ndarray) -> bool:
        """Is where the object's last wrist sighting is now in view inside a box of the object's
        size around `box`'s centre, grown by TRACK_BOX_MARGIN of that size each way? The object's
        size: the sighting's, carried to the camera's distance now. Until Nov 26 `box`'s own size,
        and a box round the red jaw, twice the brick's size, held the red brick's place 2.1 brick
        heights from its centre; the arm turned to the jaw's angle (sim, run
        20261126T114653-skills-pick). With no sighting to go by, it may."""
        seen = self.wrist_at.get(key)
        if seen is None:
            return True
        p, size_at = seen
        uv = to_image(self.geom.cams.wrist, cam_pose, p)
        if uv is None:
            return False
        w, h = size_at / max(float(np.linalg.norm(p - cam_pose[:3, 3])), 1e-6)  # convention: no divide by 0
        reach = 0.5 + prm.TRACK_BOX_MARGIN.value  # convention: half the size to the box's edge
        return abs((box[0] + box[2]) / 2 - uv[0]) <= reach * w and abs((box[1] + box[3]) / 2 - uv[1]) <= reach * h

    def _front_distance(self, det: Detection) -> float:
        """How far the object of a front-camera box is from the camera along the floor (m);
        infinite above the horizon."""
        p = self.geom.front_point(((det.box[0] + det.box[2]) / 2, det.box[3]))
        if p is None:
            return float("inf")
        return float(np.hypot(*(p[:2] - self.geom.cams.T_base_cam[:2, 3])))

    # --- servo ---


    def servo(self, obj: str, goal, part: str | None = None, first: Detection | None = None,
              fast_ok: bool = True) -> Result:
        """Move `part` (default the goal's) until `goal` is met for `obj` in the goal's camera:
        find, measure the goal's error, stop when it's within tolerance, else one capped move.
        first: a detection just made, for the first step instead of looking again. fast_ok:
        False, the main model only (find)."""
        part = part or goal.part
        angle = goal.__class__.__name__ == "AngleGoal"
        err = None
        at_memory = 0  # looks in a row there by the odometry only (a stand-in from memory), not seen
        for k in range(int(prm.SERVO_MAX_LOOKS.value)):
            det = first if (k == 0 and first is not None) else self.find(obj, goal.cam, angle=angle, fast_ok=fast_ok)
            if det is None:
                return Result(False, f"lost the {obj} in the {goal.cam} camera", {"looks": k})
            if angle and det.angle_deg is None and det.by != "main":
                # The fast model's box can be partial (Nov 17: the brick in a lamp's glare, its top
                # quarter boxed, no outline to measure): the main model's once before giving up.
                det = self.find(obj, goal.cam, angle=angle, fast_ok=False) or det
            if angle and det.angle_deg is None:
                return Result(False, f"the {obj}'s angle couldn't be measured", {"looks": k + 1, "box": det.box})
            err = goal.error(det, self)
            done = goal.done(err, self)
            # Commanded and measured TCP at the look: at 3 cm the first move overshot ~3 mm and the
            # reversal after it barely moved (Oct 28), hysteresis the encoders may or may not see.
            self.ev("servo", obj=obj, goal=goal.__class__.__name__, k=k, err=[round(float(e), 4) for e in err], done=done,
                    tcp_cmd=[round(float(v), 4) for v in self.cmd_tcp()], tcp_meas=[round(float(v), 4) for v in self.tcp()])
            if done and det.by == "memory":  # there by the odometry: done only once a look sees it
                at_memory += 1
                if at_memory >= prm.MEMORY_ARRIVED_LOOKS.value:
                    # Looking again from the same place rarely helps (MEMORY_ARRIVED_LOOKS): forget the
                    # place, so the next try looks round from a fresh view instead of starting from it.
                    self.forget(obj)
                    self.ev("not_where_remembered", obj=obj, looks=at_memory)
                    return Result(False, f"no {obj} where it was remembered ({at_memory} looks there)", {"looks": k + 1})
                continue
            at_memory = 0
            if done:
                return Result(True, data={"looks": k + 1, "err": err.tolist()})
            step = goal.step(err, self)
            if part == "roll" or ("roll" in step and part == "arm"):
                r = self.move("arm", delta=(0.0, 0.0, 0.0), roll=step["roll"])
            elif part == "base":
                r = self.move("base", delta=step.get("delta"), roll=step.get("roll"))
            else:
                r = self.move_measured(step["delta"])
            if not r.ok:
                return Result(False, f"servo move refused: {r.reason}", {**r.data, "looks": k + 1})
        return Result(False, f"{goal.__class__.__name__} not met after {int(prm.SERVO_MAX_LOOKS.value)} looks",
                      {"err": None if err is None else err.tolist()})

    # --- grip ---

    def grip(self, how: str, width: float | None = None) -> Result:
        """open: to `width` mm (default the demo's OPEN_WIDTH). close: until the jaws stall;
        data["held"]: they stopped short of closed-empty and the Pi's hold watch saw no drop.
        The Pi works in degrees; the jaw opening in mm comes from calibrate_gripper.py."""
        self.jaws.reset()  # the moving jaw moves
        if how == "open":
            self.gripping = None
            mm = prm.OPEN_WIDTH.value if width is None else width
            res = self.robot.gripper(self.geom.gripper_deg(mm)).get("result", {})
            return Result(True, data={**res, "mm": round(mm, 1)})
        if how != "close":
            return Result(False, f"grip: 'open' or 'close', not {how!r}")
        self.wrist_at.clear()  # what it holds moves with the camera
        res = self.robot.gripper(0, speed=prm.CLOSE_SPEED.value, squeeze=prm.GRIP_SQUEEZE_DEG.value).get("result", {})
        mm = None if res.get("pos") is None else round(self.geom.gripper_mm(res["pos"]), 1)
        held = self.held()
        self.ev("grip", how="close", held=held, mm=mm, **res)
        if not held:
            return Result(False, f"closed to {mm} mm without holding anything", {**res, "mm": mm, "held": False})
        return Result(True, data={**res, "mm": mm, "held": True})

    def _seen_in_jaws(self, obj: str) -> bool:
        """The wrist camera finds `obj` over the gap between the jaws (geometry.jaw_gap_uv)."""
        det = self.find(obj, "wrist")
        gap = self.geom.jaw_gap_uv()
        seen = bool(det is not None and gap is not None and det.box[0] <= gap[0] <= det.box[2] and det.box[1] <= gap[1] <= det.box[3])
        self.ev("held_seen", obj=obj, seen=seen, box=None if det is None else [round(float(v), 3) for v in det.box],
                gap=None if gap is None else [round(float(v), 3) for v in gap])
        return seen

    def held(self) -> bool:
        """The Pi's hold watch has the jaws closed on something (state "holding"; it clears when
        they open and says "dropped" when they close further), and they stopped short of
        closed-empty. The motor reading alone isn't enough: open jaws read high too (Oct 27
        place-in said "still holding" after opening, with the brick in the cup)."""
        st = self.robot.status()
        if self.geom.held_load is not None:
            # A compliant gripper (calib.json gripper_held_load): its fins wrap what they close on and
            # the servo closes nearly as far as on nothing, so the Pi's stall never fires on a narrow
            # object; the servo pushing on something is what tells. Open or closed empty it isn't.
            if float((st.get("loads") or {}).get(GRIPPER, 0.0)) >= self.geom.held_load:
                return True
            # Thin, the fins press on each other past it and the load reads as empty (Dec 13, a 7.5 mm
            # pencil held at loads 84 then 64, empty 60): held if the wrist camera sees it between them.
            obj = getattr(self, "gripping", None)
            return obj is not None and self._seen_in_jaws(obj)
        hold = st.get("gripper_hold") or {}
        deg = st["joints"]["arm_gripper"]
        if hold.get("state") != "holding":
            return False
        # Closed on past where they stopped on it, by the Pi's own drop rule: the Pi watches for
        # that only in auto mode, so an object taken out of the jaws under the gamepad still read
        # "holding" (Nov 11: the brick taken out, the jaws at 6 deg, 7.2 mm, over the 5 mm line).
        if hold.get("squeeze") and deg < hold["pos"] - prm.HOLD_DROP_SHARE.value * hold["squeeze"]:
            return False
        return self.geom.gripper_mm(deg) >= prm.GRIPPER_EMPTY_MAX.value
