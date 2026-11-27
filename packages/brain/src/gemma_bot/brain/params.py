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

"""Every number the skills use, with where it comes from. The owner's rule (Oct 27): few
hand-set values; each one is measured, taken from a demo, a spec, or set by a stated rule.

Source tags: CALIB = measured by a script into calib.json (see geometry.py); DEMO = the owner's
demo or teach; SPEC = part datasheet / object; RULE = generic control value set by a stated
rule, the same for any object; ROBOT = this robot's, from its config (configs/<robot>/robot.toml, the
robot named by GEMMA_BOT_ROBOT). Nothing here is tuned per pick.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass

from gemma_bot.brain import paths

# Committed (configs/lekiwi/demos/): the raw recording under demos/ is not, and without this file a
# fresh checkout silently fell back to the defaults below (a 9 cm lift, no place view).
DEMO_EXTRACT = paths.DATA / "demos" / "pick_cup" / "extract-ep0.json"
CALIB_FILE = paths.DATA / "calib.json"
ROBOT = paths.ROBOT
ROBOT_FILE = paths.DATA / "robot.toml"


@dataclass(frozen=True)
class Param:
    value: float
    source: str  # CALIB | DEMO | SPEC | RULE | ROBOT
    why: str


_ROBOT_CONFIG = tomllib.loads(ROBOT_FILE.read_text())


def _robot_section(name: str) -> dict[str, float]:
    """An optional section of this robot's config, its numbers ({} when it has none)."""
    return {k: float(v) for k, v in _ROBOT_CONFIG.get(name, {}).items()}


# Where this robot's arm lies when set down, placed by hand ([rest]: the self-calibration's
# reference, measured in its calibration); {} for the built-in SO-101 rest (LeKiwi's).
ROBOT_REST = _robot_section("rest")
# This robot's arm (gemma_bot.models.arm_models): its kinematics, joints and constants ([arm] model;
# the SO-101's when not given). The robot's /v1/describe must say the same (common/arm.Calibration).
ARM_MODEL = str(_ROBOT_CONFIG.get("arm", {}).get("model", "so101_new_calib"))
JAW_COLOUR = str(_ROBOT_CONFIG.get("gripper", {}).get("jaw_colour", "blue"))  # vision.JAW_HUES
# How this robot's cameras are calibrated, if not as LeKiwi ([calibration]: the floor board's place,
# the views' heights and shapes, an upright board or not; calibration/capture_cameras.py).
ROBOT_CALIBRATION = dict(_ROBOT_CONFIG.get("calibration", {}))
# Joints that turn all the way round, no mechanical stop ([calibration] full_turn, e.g. an SO-100's
# ["arm_wrist_roll"]): the self-calibration doesn't probe them (the first thing a probe would meet
# is the cable); their zero is the rest placement's, their range the URDF's (the owner, Nov 21). Both SO-101s here have roll stops (probed: LeKiwi -154..163, the desk arm -141..150 deg);
# upstream LeRobot calls every SO-101's roll full-turn since Jan 2026 (#2763).
FULL_TURN_JOINTS = tuple(str(j) for j in ROBOT_CALIBRATION.get("full_turn", ()))


def _robot(key: str) -> float:
    """This robot's value at "section.name" in its config: no fallback, a missing one stops here."""
    section, name = key.split(".")
    try:
        return float(_ROBOT_CONFIG[section][name])
    except KeyError:
        raise KeyError(f"{ROBOT_FILE} has no {key}") from None


def _demo(key: str, fallback: float) -> float:
    try:
        return float(json.loads(DEMO_EXTRACT.read_text())[key])
    except (OSError, KeyError, ValueError):
        return fallback


def _floor_accuracy(fallback: float) -> float:
    """How well the floor under the reach is known: the last calibrate_all.py run's check band (m)
    when its touches and the cameras agreed within it, else the fallback."""
    try:
        ck = json.loads(CALIB_FILE.read_text())["floor_tcp_z_m"]["check"]
        return ck["band_mm"] / 1000.0 if ck.get("made") and ck.get("pass") else fallback
    except (OSError, KeyError, ValueError, TypeError):
        return fallback


def demo_place_offsets() -> dict[str, float] | None:
    """The demo's release and hover heights above its place target's top (demo_extract.py
    --add-place-offsets: the target measured in the demo's own front frames), or None."""
    try:
        d = json.loads(DEMO_EXTRACT.read_text())
        return {"release": float(d["release_above_target_m"]), "hover": float(d["hover_above_target_m"])}
    except (OSError, KeyError, ValueError, TypeError):
        return None


def demo_place_view() -> tuple[list[float], float] | None:
    """The container's box in the wrist image at the demo's pause above it, and that height
    (jaw tips above the floor): where the owner held the brick before lowering it in."""
    try:
        d = json.loads(DEMO_EXTRACT.read_text())
        return list(d["pre_release"]["box"]), float(d["above_target_z_above_floor_m"])
    except (OSError, KeyError, ValueError, TypeError):
        return None


# --- DEMO (the owner's Oct 27 pick_cup demo; re-extract after the joint-zero fix for heights) ---
OPEN_WIDTH = Param(_demo("open_width_mm", 44.5), "DEMO", "jaw opening before a grasp, mm (demo: 44.5, opened to 32.1 deg / 24.6 normalized units; geometry.gripper_mm)")
GRIP_SQUEEZE_DEG = Param(_demo("squeeze_deg", 5.0), "DEMO", "how far past where the jaws stop on the object the gripper is held (deg): the demo's leader commanded this past the follower's stall while holding (5.1 on the brick, 473 frames); the Pi's own default 5 without a demo")
RELEASE_ABOVE_FLOOR_M = Param(_demo("release_z_above_floor_m", 0.06), "DEMO",
                              "TCP height above the floor at release inside a cup (demo: 5.9 cm); only for a target whose height wasn't measured (actions.place_height)")
PLACE_HOVER_M = Param(_demo("above_target_z_above_floor_m", 0.10), "DEMO",
                      "height above a container before lowering into it (demo: 10.6 cm); only for a target whose height wasn't measured (actions.place_height)")
# The grasp target in the wrist image (where the brick's box sits just before closing for a
# middle grip) comes from the owner's midpoint teach: geometry.grasp_target(); not here yet.

# --- SPEC ---
TAUGHT_OBJECT_HEIGHT_M = Param(0.0114, "SPEC", "the grasp teach's object, a red 2x4 brick (11.4 mm body): the taught grasp target was seen on its top face; any object's height until the front camera measures it (Skills.object_height)")
BASE_STOP_SHORT_M = Param(0.01, "SPEC", "without a robot description (offline): the Pi ends a base drive within this of its goal (gemma_bot.models.lekiwi_base.BASE_POS_TOL_M): drives under it didn't move, longer ones stopped ~1 cm short (Oct 27 trials)")
BASE_MOVE_MAX_M = Param(1.0, "SPEC", "without a robot description (offline): the Pi refuses a base drive over this per axis in one command (auto_control: 1 m per axis, 180 deg; Nov 4: a 2.3 m approach drive was refused)")
BASE_TURN_MAX_DEG = Param(180.0, "SPEC", "without a robot description (offline): the Pi refuses a base turn over this in one command (auto_control: 1 m per axis, 180 deg)")
BASE_TURN_STOP_SHORT_DEG = Param(2.0, "SPEC", "without a robot description (offline): the Pi ends a base turn within this of its goal (gemma_bot.models.lekiwi_base.BASE_THETA_TOL_DEG): turns stopped ~2 deg short")
CONTROL_PERIOD_S = Param(1 / 30, "SPEC", "the Pi reads the joints once per control tick (web_server/robot_bridge.py FPS 30): status reads closer together can return the same sample")
HOLD_DROP_SHARE = Param(0.5, "SPEC", "the jaws closed past where they stopped on the object by this share of the squeeze: dropped (the Pi's own rule, auto_control.HOLD_DROP_FRACTION; it watches only in auto mode)")
GRIPPER_EMPTY_MAX = Param(_robot("gripper.empty_max_mm"), "ROBOT", "mm: a close that stops wider holds something: closed on nothing the jaws meet (0 mm, 1.2-1.6 deg), the brick's narrowest side is 15.8 mm (calibrate_gripper.py, Oct 29; was 4.6 deg, 3.5 normalized units)")

# --- RULE ---
TAUGHT_OBJECT_WIDTH_M = Param(0.0158, "SPEC", "the grasp teach's 2x4 brick across the jaws (its short side, calibrate_gripper.py)")
TAUGHT_OBJECT_LENGTH_M = Param(0.0318, "SPEC", "the grasp teach's 2x4 brick along the jaws (its long side, calibrate_gripper.py)")
GRASP_LIFT_M = Param(0.004, "RULE", "jaw tips above the floor when closing: inside the brick's lower half")
GRASP_ROOM_M = Param(0.005, "RULE", "the desk arm's step towards the fixed jaw's side before landing (actions.room_at_the_fixed_jaw): the pre-close frames' scatter across the jaws, about +/-4 mm (Nov 16, run 20261116T224611). Without it 5 of 19 landings put the fixed jaw on the brick's edge (Nov 16 verification, run 20261116T234243); with it none in 6 (ablation baseline); centred in the wide opening instead (14.5 mm a side) the owner saw the fixed jaw land too far from the brick")
PUT_DOWN_FREE_M = Param(0.03, "RULE", "the desk arm's put-down goes freely down to this far above where it lets go, then on with the contact watch: from the hover straight to it, the watch read the arm rising towards its command as 'held up' 48-52 mm over the table, 7.4 V, P 24, and the dropped brick landed on its side (Nov 17, run 20261117T062935); this way 40 of 40 placements set it down (runs 20261116T234243, T235512)")
SERVO_GAIN = Param(0.8, "RULE", "fraction of the measured error corrected per look: 0.5 until Oct 28; with a measured image Jacobian (the fitted one until Oct 30, the camera model's since, within 3 px of each other on logged moves) less damping is needed, and the simulated servo converges at 0.8 with the Jacobian 30% off either way")
STEP_IN_VIEW_FRACTION = Param(0.25, "RULE", "one move may shift the target by at most this share of the image, so it stays in view")
REACH_POINT_X_M = Param(_robot("arm.reach_point_x_m"), "ROBOT", "where the base parks the object (arm x): vertical reach at 10 cm is 0.14-0.28 m; owner: 0.22 sat too close to the base")
GRASP_PITCH_DEG = Param(_robot("arm.grasp_pitch_deg"), "ROBOT", "the gripper's tilt down from horizontal for its looks, servo and grasps (90: straight down): the SO-101s straight down; the PiPER's long Pika at 75, where straight down its J5 stops the tips 8.2 cm over the table, under a tennis ball's final look (8.4 cm), and at 75 every joint stays 8.6 deg inside its limits from 10 cm up to the table (piper_sim/robot.toml)")
HOVER_HEIGHT_M = Param(_robot("arm.hover_height_m"), "ROBOT", "line-up and first servo height (LeKiwi's 10 cm; the desk arm reaches no higher than 8.9 cm straight down): the object fills a small part of the view, with room to line up (the fitted image Jacobian was measured at 9.4 cm; the camera model holds at any height)")
ROUND_CLOSE_BELOW_M = Param(0.0075, "RULE", "a round object's close this far below the middle of its widest part: the jaws hold it above their tips, and closed at the middle the tennis ball was held above its middle (owner, Nov 6: 5-10 mm lower)")
JAW_DEPTH_M = Param(_robot("gripper.jaw_depth_m"), "ROBOT", "how far up an object the jaws reach from their tips (to the gripper's palm): a close lower than the object's height less this would press its top into the palm. SO-101 jaws, 6.3 cm by the owner's ruler (Nov 4; the URDF has the jaws as meshes only, no such length)")
PROFILE_BAND_M = Param(0.003, "RULE", "the side silhouette's rows within this of its widest count as widest (the grasp plan closes at the lowest of them): the brick's rows scatter 1-2 mm about their plateau (Nov 4 front frames)")
MARKED_MISS_SPAN = Param(3.0, "RULE", "after a place by a container's marker, an object seen on the floor further from the release than this many times how far inside the near wall it was let go (actions.release_inside, ~4.3 cm for the tennis ball) is another one, not a miss off the rim (Nov 6: three balls on the floor)")
MIN_HOVER_PITCH_DEG = Param(45.0, "RULE", "the shallowest tilt a hover takes when the gripper can't reach its height pointing straight down (actions.hover_at): at the reach point straight down reaches 16 cm, 75 deg 22 cm, 45 deg 30 cm (computed, Nov 6), under the 11.5 cm shoe box's hover of 17.6 cm")
HEIGHT_TOL_M = Param(0.005, "RULE", "a carry or hover settling more than this below its goal (the arm's measured height: it sags under a load, ~2 cm stretched out, more holding the 60 g tennis ball, which then pushed the cup, Nov 5) is raised by the difference, once")
DEPTH_OVER_FLOOR_M = Param(0.004, "RULE", "a depth point this far over the floor plane is on the object, not the table: twice the D405's noise at the hover's ~0.2 m (sd ~0.8 mm, bench-results.md's 8 mm spread at 467 mm scaled by distance squared) and the floor fit's flatness (3.3 mm over 12 cm, Oct 27)")
DEPTH_TOP_PERCENTILE = Param(95.0, "RULE", "an object's top from depth: this percentile of its points' heights (the highest few are noise; the D405's own spread)")
DEPTH_EDGE_SHARE = Param(0.15, "RULE", "an object's outer ring from depth: its points this share furthest from its middle, seen from above")
DEPTH_ROUND_SHARE = Param(0.15, "RULE", "a top this much higher than its outer ring (as a share of the top) is rounded: the 64.5 mm ball's ring 0.23-0.27 of its top lower in the sim (Nov 19; at 0.25 one of two read flat), a flat top's ~0")
DEPTH_REACH_PERCENTILE = Param(98.0, "RULE", "an object's half width from depth: this percentile of its points' distances from its middle (the furthest few are noise)")
DEPTH_MIN_POINTS = Param(30, "RULE", "fewer depth points on the object than this: not measured (the D405 gives none on plain, dark or close surfaces)")
LOOK_CLEARANCE_M = Param(0.02, "RULE", "jaw tips above the object's measured top at the last look (Skills.final_look_height): more than the front camera's height error (~2 mm over 149 approaches) and the servo's jitter; the fixed 3 cm before Oct 31 left 1.9 cm over the 11.4 mm brick, 7 mm over the 23 mm light green block")
FINAL_LOOK_HEIGHT_M = Param(TAUGHT_OBJECT_HEIGHT_M.value + LOOK_CLEARANCE_M.value, "RULE", "the last look height for the taught object, where no object's height applies (the lift's least rise, setting down beside another object)")
ON_CONTAINER_SHARE = Param(0.8, "RULE", "the place check: an object box with this share of its area inside the container's box, and not reaching below it, is the container's own print, not the object fallen beside it (Nov 4: the cup's green band boxed as the light green block, which was in the cup)")
PLACE_APPROACH_TOL_M = Param(0.05, "RULE", "the approach to a container is done this close (its near edge is a rough mark; the wrist step after it centres it): at the brick's 1.5 cm a cup approach ran out of looks (Oct 28)")
PLACE_TOL_M = Param(0.002, "RULE", "how centred over a container before lowering: as tight as the grasp servo (SERVO_TOL_M); at 1 cm, measured at the floor, the brick landed in the cup near the rim (the rim is nearer the camera: ~1.5x the error; Oct 27)")
NEXT_GAP_FRACTION = Param(0.5, "RULE", "gap left beside the reference object, as a share of the held brick's width in the image")
LOOK_OVERLAP = Param(0.5, "RULE", "look-around: consecutive front views overlap by this share of the view (turn step = the rest of the view's width, from the front camera's calibration)")
FRONT_TILT_ERROR_DEG = Param(1.0, "RULE", "how far off the front camera's line of sight to the floor can be (its tilt to the floor where the robot stands, the box's bottom row): 4 cm up, it reads distance from a grazing angle, so a far sighting's distance is off by up to this much tilt, its direction hardly (Nov 15, run 20261115T134415: a ball seen at 0.60 m was 0.665 m away, +67 mm along the line of sight, 6 mm across, 0.45 deg; the fast model's box bottoms 3-17 rows above the main model's, up to 0.85 deg)")
CLOSE_CHOICE_M = Param(0.5, "RULE", "front-camera looks this close to the object go to the main model (26B), whatever is tracked: on Oct 30 it chose the named block among several in all 15 asks at 0.4-0.5 m (red, pink, blue, light blue, green, light green), but 4 of 7 at ~1 m (15-30 px blocks: a wrong block, a miss, a false find)")
LOOK_BACK_M = Param(0.3, "RULE", "look-around: back up this far once if a full turn didn't find it (it may be too close to the front camera)")
LAND_SEARCH_M = Param(
    _floor_accuracy(0.008),
    "CALIB",
    "how far past its goal a contact-stop move may go: the floor's verified accuracy, the band within which "
    "calibrate_all.py's touches and cameras agreed (3 mm; Oct 30: 1.2 mm worst); 8.4 mm, an old floor fit's "
    "worst error, if no check passed",
)
FRONT_HEIGHT_ERROR_M = Param(0.007, "RULE", "how far off the front camera's side-on object height can be: ~2 mm over 149 brick approaches, but a box short of a cup's rim read 6.5 cm as 5.0-5.7 (Nov 4); with the top snapped to the rim (vision.snap_top) 64.4-64.8 mm, the rest for a snap that finds no edge; the owner's 10 mm with LAND_SEARCH_M (Nov 4)")
PLACE_CLEARANCE_M = Param(
    LAND_SEARCH_M.value + FRONT_HEIGHT_ERROR_M.value,
    "RULE",
    "how far the held object's bottom stays above what it is lowered onto or carried over: the floor's "
    "verified accuracy (the arm's own height) plus the front camera's height error (the target's top); "
    "the release's contact stop guards the rest (Nov 4; the demo's brick released ~2.4 mm above the cup's rim)",
)
WIDTH_ERROR_M = Param(0.001, "RULE", "how far off, either way, the wrist camera reads an object's width across (vision.brick_angle with its sampled colour, as find() has it): the red brick's 15.8 mm short side read 14.8-16.7 mm over 27 looks in four runs, 0.1-0.7 mm narrow at the final looks (Nov 4; without the colour the blob took in its edge shading, 18-19 mm)")
SERVO_TOL_M = Param(0.002, "RULE", "servo position tolerance at the object: under the last descent's landing scatter (2.5 mm), so the servo isn't what limits a grasp")
AXIS_GRASP_SHARE = Param(0.5, "RULE", "of an elongated object, the middle share of its length the jaws may close on, the point of it nearest them (goals.axis_point; any point along a pencil holds it, and its ends stay outside the jaws; an end cut off by the wrist view's edge doesn't bound it, Nov 21, 26)")
HOVER_STEP_M = Param(0.01, "RULE", "the desk arm's hover lowered in these steps over an object too near or far for it (straight down, the wrist flex runs out: from 7.8 cm up nearer than 16 cm or past 24, from 6 cm 13 and 27, from 5 cm 12 and 28; desk sim, Nov 21): a step changes the view's size by an eighth")
REACH_TOL_M = Param(0.015, "RULE", "line-up: close enough for the arm to take the rest, with room: vertical reach at the hover goes 3 cm past the reach point, half of it (at 3 cm the arm then needed 4.4 cm after a large roll and was refused, Oct 27; v1's ARM_REACH_M was 1.5 cm)")
ANGLE_TOL_DEG = Param(12.0, "RULE", "roll tolerance: squeezing jaws square up a brick that far off (v1, Oct 23)")
ROLL_FROM_REST_DEG = Param(_robot("arm.roll_from_rest_deg"), "ROBOT", "the wrist-roll joint stays within this of its rest angle (owner, Oct 27)")
TRACK_BOX_MARGIN = Param(1.0, "RULE", "a fast-model wrist box is the tracked object only if where the arm's moves put the object's last sighting (Skills.wrist_at) falls inside a box of the object's size (its last sighting's, carried to the camera's distance now) around the box's centre, grown by this many of that size on each side; else the main model is asked. Until Nov 26 the box's own size: a box round the red jaw held the red brick's place (sim, run 20261126T114653-skills-pick); on the final code's runs that day a correct fast box's centre was at most 0.84 of the main model's box size from the main's at the same pose, the jaw's 2.07. The PiPER sim's fast model boxed the parked tennis ball as the dark green brick after a 7.8 cm reach (the colour check passed: both greens far from the table), and the pick took the ball (run 20261119T124053-skills-pick): about five box heights from the brick's place")
SERVO_MAX_LOOKS = Param(8, "RULE", "looks per servo before giving up")
MEMORY_ARRIVED_LOOKS = Param(
    2,
    "RULE",
    "an approach at the object's remembered place by the odometry, these looks in a row not seeing it: the memory is "
    "dropped and the approach fails, for a fresh look round. Of 11 approaches LeKiwi started from memory (Nov 5-17), "
    "the object was seen again in 1, on the first look; 10 never in that approach, each spending its 8 looks on one "
    "view, three approaches running (run 20261115T124250-plan: the paper cup in view 25 cm ahead, the remembered "
    "place at the reach point, 24 misses by name; the place failed). The sim: 1 of 72, on the third look",
)
MIN_BASE_TURN_DEG = Param(_robot("base.min_turn_deg"), "ROBOT", "smallest base turn that moves: the Pi finishes turns under 2 deg without moving")
LOW_MOVE_GUARD_M = Param(0.002, "RULE", "below a low move's lowest point the Pi's z_min sits this much lower: room for servo jitter, not for the jaws")
CLOSE_SPEED = Param(_robot("gripper.close_speed_dps"), "ROBOT", "gripper closing speed (deg/s; 30 units/s until Oct 29): slow enough for the Pi's stall detection to stop on the brick")
LOOK_SETTLE_S = Param(0.3, "RULE", "longest wait after a move before a frame (servo settling); after an arm move it ends once the measured TCP stops (skills._settle)")
PLACE_TRIES = Param(2, "RULE", "a place step that fails before letting go (still holding: the approach lost its target, the centring) retries this many times in code before the planner replans: Nov 4, the model boxed white sneakers as the cup once and the replan asked to pick the cup while holding the brick")
PICK_TRIES = Param(3, "RULE", "a pick step retries this many times in code before the planner replans (owner's choice, Oct 24)")
MAX_REPLANS = Param(2, "RULE", "times per task a failed step's remaining plan is run again before giving up (task_loop.recover; the planner's replans until Nov 11)")
FOLD_CLEAR_M = Param(_robot("arm.fold_clear_m"), "ROBOT", "fold: jaw tips above the floor beyond which folding can't catch a place target, so a fold that can't lift straight up still goes (v1's cup rim plane 0.105 + 0.06; Oct 26 the fold dragged a cup with the jaws ~13 cm up)")
BASE_SPEED_MPS = Param(_robot("base.speed_mps"), "ROBOT", "base drive speed (the Pi's default 0.08, its limit auto_control.MAX_BASE_XY_SPEED 0.15): base moves were 43 s of a 191 s two-object task (Nov 11)")
BASE_TURN_DPS = Param(_robot("base.turn_dps"), "ROBOT", "base turn speed, deg/s (the Pi's default 25, its limit MAX_BASE_THETA_SPEED 45)")
FREE_SPEED_MPS = Param(_robot("arm.free_speed_mps"), "ROBOT", "straight-line speed in free air: the arm planner's top speed (arm.MAX_EE_SPEED); 0.04 until Nov 11, when arm moves were 64 s of a 191 s two-object task")
BODY_FRONT_X_M = Param(_robot("body.front_x_m"), "ROBOT", "the arm planner's body keep-out: points past the elbow may not come back over the robot (x below this, arm base frame) lower than BODY_TOP_Z_M")
BODY_TOP_Z_M = Param(_robot("body.top_z_m"), "ROBOT", "the body keep-out's top (arm base frame)")
DEFAULT_FLOOR_Z_M = Param(_robot("body.floor_z_m"), "ROBOT", "the floor (jaw tips at contact, arm base frame) before a floor calibration: the arm's default; the brain takes the measured floor from calib.json (geometry.py)")
NEAR_SPEED_MPS = Param(_robot("arm.near_speed_mps"), "ROBOT", "speed for the last centimetres to the floor: 0.01 until Nov 11 (a 3.7 cm descent to a grasp took 4.4 s); a slow descent also let the Pi's contact watch read the arm's drifting droop as a touch (Nov 11)")


ALL = {name: p for name, p in globals().items() if isinstance(p, Param)}
