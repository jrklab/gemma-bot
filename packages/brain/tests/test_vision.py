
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

"""Tests for jaw_geometry on synthetic wrist frames: two blue jaws entering from the bottom."""

from pathlib import Path

import cv2
import numpy as np

from gemma_bot.brain.common import vision
from gemma_bot.brain.common.vision import jaw_geometry

FIXTURES = Path(__file__).parent / "fixtures"

W, H = 640, 480
BLUE = (200, 40, 20)  # BGR


def frame(moving_right: int, brick: tuple[int, int, int, int] | None = None) -> bytes:
    img = np.full((H, W, 3), 170, np.uint8)
    cv2.rectangle(img, (360, 362), (470, H - 1), BLUE, -1)  # fixed jaw
    cv2.rectangle(img, (moving_right - 60, 375), (moving_right, H - 1), BLUE, -1)
    if brick:
        cv2.rectangle(img, brick[:2], brick[2:], BLUE, -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_measures_both_jaws():
    g = jaw_geometry(frame(moving_right=140))
    assert abs(g["fixed_inner_u"] - 360 / W) < 0.005 and abs(g["fixed_tip_v"] - 362 / H) < 0.005
    assert abs(g["moving_inner_u"] - 140 / W) < 0.005
    assert abs(g["opening_u"] - 220 / W) < 0.01


def test_blue_brick_touching_fixed_jaw_does_not_move_it_when_calibrated():
    fixed = {"fixed_tip_v": 362 / H, "fixed_inner_u": 360 / W}
    jpeg = frame(moving_right=140, brick=(300, 300, 380, 365))
    assert jaw_geometry(jpeg)["fixed_tip_v"] < 0.7  # uncalibrated: the brick joins the jaw
    g = jaw_geometry(jpeg, fixed)
    assert g["fixed_inner_u"] == fixed["fixed_inner_u"]
    assert abs(g["moving_inner_u"] - 140 / W) < 0.005


def test_brick_apart_from_the_jaws_is_not_a_jaw():
    fixed = {"fixed_tip_v": 362 / H, "fixed_inner_u": 360 / W}
    g = jaw_geometry(frame(moving_right=140, brick=(200, 250, 280, 300)), fixed)
    assert abs(g["moving_inner_u"] - 140 / W) < 0.005


# --- an object's colour, sampled from the main model's box: no hue table ---

from gemma_bot.brain.common.vision import look_matches, measured_angle_of, sample_look  # noqa: E402

FLOOR_BGR = (165, 185, 200)  # the beige floor
LIME_BGR = (120, 215, 175)  # a pale lime brick: low saturation, Oct 30's failing one
RED_BGR = (40, 40, 210)


def _floor_with(bricks) -> bytes:
    img = np.full((H, W, 3), FLOOR_BGR, np.uint8)
    for (cx, cy), angle, colour in bricks:  # a 2x4 brick seen from above: 60 x 120 px
        box = cv2.boxPoints(((cx, cy), (60, 120), angle)).astype(np.int32)
        cv2.fillPoly(img, [box], colour)
    # A camera's pixel noise (~3 levels): what an object's colour scatter is measured against.
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return cv2.imencode(".jpg", np.clip(img + noise, 0, 255).astype(np.uint8))[1].tobytes()


def test_a_pale_brick_gets_its_angle_and_only_its_own_box_matches():
    jpeg = _floor_with([((200, 220), 30.0, LIME_BGR), ((470, 220), 0.0, RED_BGR)])
    # boxes as tight as the model's: the 30 deg brick spans x 144-256, y 153-287 px
    lime_box, red_box, floor_box = [0.22, 0.31, 0.41, 0.61], [0.68, 0.33, 0.79, 0.59], [0.3, 0.75, 0.5, 0.95]
    look = sample_look(jpeg, lime_box)
    assert look is not None and look.distinct()
    angle, how = measured_angle_of(jpeg, lime_box, look)
    assert how == "fit" and abs(abs(angle) - 30.0) < 4.0, angle  # the old hue-table mask: no angle
    assert look_matches(jpeg, lime_box, look)[0]
    assert not look_matches(jpeg, red_box, look)[0]
    assert not look_matches(jpeg, floor_box, look)[0]


def test_a_ball_cut_by_its_white_seam_is_still_round():
    # Nov 15 (runs 20261115T134415, T140432): a tennis ball's white seam isn't its colour and cut
    # its mask in two; the larger piece alone read 1.41-1.57 long, a brick's aspect, and the
    # grasp asked for the ball's angle. All the blobs centred in the box are the object.
    from gemma_bot.brain.common.vision import brick_angle

    img = np.full((H, W, 3), FLOOR_BGR, np.uint8)
    cv2.circle(img, (320, 240), 100, (60, 210, 190), -1)  # the yellow-green ball, 200 px across
    cv2.line(img, (275, 140), (285, 340), (235, 235, 235), 12)  # its seam, left of the middle
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    jpeg = cv2.imencode(".jpg", np.clip(img + noise, 0, 255).astype(np.uint8))[1].tobytes()
    box = [220 / W, 140 / H, 420 / W, 340 / H]
    m = brick_angle(jpeg, box, look=sample_look(jpeg, box))
    assert m is not None and m["aspect"] < 1.1, m


def test_an_object_colour_cannot_tell_from_the_floor_passes():
    # The limiting case: a "sample" of bare floor (an object of the floor's very colour). Colour
    # can't decide, so it doesn't: the main model's box stands.
    jpeg = _floor_with([])
    look = sample_look(jpeg, [0.4, 0.37, 0.6, 0.63])
    assert look is None or not look.distinct()
    assert look_matches(jpeg, [0.1, 0.1, 0.3, 0.3], look)[0]


def test_snap_top_raises_a_box_to_the_cups_rim():
    # Nov 4: Gemma's box stopped 20 px under a paper cup's white rim (rim at y ~140 of 480).
    jpeg = (FIXTURES / "front_cup_20261104.jpg").read_bytes()
    box, how = vision.snap_top(jpeg, [0.334, 0.334, 0.737, 0.658])
    assert how.startswith("raised") and 136 <= box[1] * 480 <= 145
    assert box[0] == 0.334 and box[2:] == [0.737, 0.658]


def test_snap_top_never_lowers_and_leaves_a_box_without_an_edge():
    img = np.full((100, 100, 3), 60, np.uint8)
    img[30:80, 30:70] = 230  # a light object on a dark background, its box top already on it
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    assert vision.snap_top(jpeg, [0.3, 0.3, 0.7, 0.8])[1] == "already at the edge"
    box, how = vision.snap_top(jpeg, [0.3, 0.4, 0.7, 0.8])  # 10 px short of its top
    assert how.startswith("raised") and abs(box[1] - 0.3) <= 0.015  # 10 px, give or take the blur
    flat = cv2.imencode(".jpg", np.full((100, 100, 3), 200, np.uint8))[1].tobytes()
    assert vision.snap_top(flat, [0.3, 0.6, 0.7, 0.8])[1] == "no edge within reach"


def test_side_profile_follows_a_silhouette_row_by_row():
    img = np.full((240, 320, 3), (150, 170, 190), np.uint8)  # a wooden floor
    cv2.circle(img, (160, 120), 40, (60, 200, 200), -1)  # a yellow-green ball, side on
    rows = vision.side_profile(cv2.imencode(".png", img)[1].tobytes(), [0.35, 0.3, 0.65, 0.7])
    widths = [(u1 - u0) * 320 for _, u0, u1 in rows]
    mid = widths[len(widths) // 2]
    assert 75 <= mid <= 84 and widths[2] < mid / 2 and widths[-3] < mid / 2


def test_a_dark_grey_finger_beside_a_coloured_ball_is_not_the_ball():
    """The PiPER's dark fingers beside the tennis ball on the brown table (sim, Nov 19): grey is
    nearer the ball's yellow-green than the table's chroma, and its box took a finger in. The
    snapped box is the ball's."""
    img = np.zeros((480, 848, 3), np.uint8)
    img[:] = (47, 70, 108)  # the sim's brown table (BGR, sampled from that run's frame 001)
    cv2.circle(img, (424, 380), 60, (88, 126, 106), -1)  # its shaded yellow-green ball
    cv2.rectangle(img, (470, 330), (530, 479), (14, 14, 14), -1)  # a dark grey finger over its edge
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    # The ball's colour as that run sampled it (its first box took a finger in too: nearer grey)
    look = vision.Look(ab=np.array([115.0, 144.0]), floor_ab=np.array([143.0, 149.0]), spread=10.5, floor_spread=4.1)
    box, how = vision.snap_box(jpeg, [364 / 848, 320 / 480, 530 / 848, 479 / 480], look=look)
    assert how == "snapped"
    assert box[2] < 475 / 848  # stops where the ball shows, not at the finger's far edge (530)


def _bowl_over_red_jaws() -> tuple[bytes, list[float]]:
    """A desk-arm wrist frame in miniature: a white bowl filling the top, the red jaws and a held
    pink brick rising into it from the bottom edge, on a table as colourless as the bowl (the
    run's: floor a, b 132, 128; so the bowl's own pixels read as floor and the sample is the
    brick's and the jaws')."""
    img = np.full((480, 640, 3), (70, 70, 72), np.uint8)  # a grey table (BGR)
    cv2.circle(img, (320, 150), 230, (225, 225, 225), -1)  # the white bowl
    cv2.rectangle(img, (130, 300), (540, 480), (40, 40, 170), -1)  # the red jaws, one blob as in the run (BGR)
    cv2.rectangle(img, (275, 220), (360, 380), (200, 160, 225), -1)  # the held pink brick
    ok, jpeg = cv2.imencode(".jpg", img)
    return jpeg.tobytes(), [0.14, 0.0, 0.86, 0.78]  # the main model's box: the bowl


def test_a_white_bowls_box_never_snaps_onto_red_jaws():
    # Nov 21, run 20261121T170944-voice: the desk arm's jaws are red, but the jaw mask was blue
    # only; the white bowl's sampled colour took the brick's and the jaws', and its rim boxes
    # snapped onto the jaws (33 of 54 re-snapped from that run; 0 with the jaws' own colour).
    jpeg, box = _bowl_over_red_jaws()
    look = sample_look(jpeg, box)
    wrong, _ = vision.snap_box(jpeg, box, look=look, jaw_colour="blue")
    assert wrong[1] > 0.5 and wrong[3] == 1.0, wrong  # masked as blue: onto the jaws, as in the run
    snapped, _ = vision.snap_box(jpeg, box, look=look, jaw_colour="red")
    assert snapped[1] < 0.2, snapped  # the jaws' own colour: still the bowl from the top
    assert all(b[3] < 0.99 for b in vision.coloured_blobs(jpeg, jaw_colour="red"))  # no jaw blob from the edge


def test_a_brick_of_the_jaws_colour_apart_from_them_still_snaps():
    """The sim's red jaws and a red brick on its side, apart from them, on the brown table, whose
    darker grain passes red's hue (Nov 25, run 20261125T150804-skills-pick: every red pixel was
    masked as jaw, the box never snapped, and the fast model's boxes drifted a brick's width onto
    the arm's shadow). A box that wide off snaps onto the brick; the jaws stay out."""
    rng = np.random.default_rng(0)
    img = np.clip(np.full((480, 640, 3), (60, 80, 110), np.float32) + rng.normal(0, 12, (480, 640, 3)), 0, 255).astype(np.uint8)
    img[150:300, 100:400] = (img[150:300, 100:400] * 0.6).astype(np.uint8)  # the arm's shadow
    cv2.fillPoly(img, [np.array([[40, 480], [70, 300], [130, 300], [150, 480]])], (25, 25, 120))  # the jaws (BGR)
    cv2.fillPoly(img, [np.array([[380, 480], [360, 330], [420, 330], [520, 480]])], (25, 25, 120))
    cv2.rectangle(img, (300, 180), (340, 300), (20, 20, 150), -1)  # the brick on its side, in the shadow
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    look = sample_look(jpeg, [300 / 640, 180 / 480, 340 / 640, 300 / 480])
    box, how = vision.snap_box(jpeg, [250 / 640, 180 / 480, 292 / 640, 300 / 480], look=look, jaw_colour="red")
    assert how == "snapped", how
    assert abs(box[0] - 300 / 640) < 0.02 and abs(box[2] - 340 / 640) < 0.02, box
    jaws = vision.jaw_pixels(img, "red")
    assert jaws[400, 100] and jaws[450, 450] and not jaws[240, 320] and not jaws[100, 600]


def test_the_jaws_stay_out_of_an_objects_angle_fit():
    """A pink eraser upright in the wrist view, its near end on a red jaw's tip (sim, Nov 26, run
    20261126T100115-skills-pick): red is nearer pink than the brown floor is, the fit took in the
    jaw, spanned 1.5 of the box and the angle was refused. Without the jaws it is upright."""
    rng = np.random.default_rng(0)
    img = np.clip(np.full((480, 640, 3), (60, 80, 110), np.float32) + rng.normal(0, 6, (480, 640, 3)), 0, 255).astype(np.uint8)
    img[130:330, 170:470] = (img[130:330, 170:470] * 0.55).astype(np.uint8)  # the arm's shadow
    cv2.fillPoly(img, [np.array([[40, 480], [100, 300], [130, 300], [170, 480]])], (15, 8, 80))  # the jaws (BGR)
    cv2.fillPoly(img, [np.array([[340, 480], [350, 325], [380, 330], [520, 480]])], (15, 8, 80))
    cv2.rectangle(img, (280, 190), (357, 335), (102, 91, 137), -1)  # the eraser, its end on the right jaw
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    box = [280 / 640, 190 / 480, 357 / 640, 335 / 480]
    look = sample_look(jpeg, box)
    angle, how = measured_angle_of(jpeg, box, look, jaw_colour="red")
    assert how == "fit" and abs(angle) < 3, (angle, how)



def test_a_box_that_takes_in_a_jaws_tip_still_matches_its_object():
    """The pink eraser's box took in the red jaw's tip; by one pixel row (y1 0.77917 passed,
    0.7791667 failed) the box's colour came out the jaw's and the eraser, in plain view, failed
    the colour check (sim, Nov 26, run 20261126T095859-skills-pick, frames 3 and 7). The jaws are
    neither the object nor the floor."""
    a = (FIXTURES / "wrist_sim_eraser_20261126_a.jpg").read_bytes()
    b = (FIXTURES / "wrist_sim_eraser_20261126_b.jpg").read_bytes()
    look = sample_look(a, [0.4109, 0.3771, 0.6609, 0.625])  # the main model's box
    for y1 in (0.77917, 0.7791667, 0.8, 0.85):  # however much of the jaw the box takes in
        assert look_matches(b, [0.425, 0.4146, 0.5781, y1], look, jaw_colour="red")[0], y1
    assert not look_matches(b, [0.55, 0.72, 0.75, 0.95], look, jaw_colour="red")[0]  # the jaw
    assert not look_matches(b, [0.25, 0.35, 0.40, 0.6], look, jaw_colour="red")[0]  # the arm's shadow


def test_an_objects_colour_is_sampled_without_the_jaws():
    """A white marker on a grey card: the main model's box took in the red jaw, which stood out
    from the card more than the marker did (94% of the pixels that stood out), the colour sampled
    was the jaw's, and the centring followed the jaw (desk, Nov 27, run 20261127T165815-skills-pick,
    frame 1). Without the jaws the marker's colour is sampled: none, as colourless as the card."""
    jpeg = (FIXTURES / "wrist_desk_white_marker_20261127.jpg").read_bytes()
    box = [0.194, 0.656, 0.576, 0.941]  # the main model's
    jaw_red = sample_look(jpeg, box)
    assert jaw_red.distinct() and jaw_red.ab[0] > 150  # red: a* well above neutral (128)
    look = sample_look(jpeg, box, jaw_colour="red")
    assert look is not None and not look.distinct() and abs(look.ab[0] - 128) < 5


def test_an_object_of_the_jaws_colour_against_them_keeps_its_colour():
    """A red brick against the red jaw is one blob with it (98% of the box): without the jaws a
    sliver of floor and shadow would be its colour (sim, Nov 26, run 20261126T115925-skills-pick,
    frame 6). Its colour is sampled with the jaws, as before."""
    jpeg = (FIXTURES / "wrist_sim_red_brick_at_jaw_20261126.jpg").read_bytes()
    box = [0.483, 0.401, 0.542, 0.631]  # the main model's
    look = sample_look(jpeg, box, jaw_colour="red")
    assert np.allclose(look.ab, sample_look(jpeg, box).ab)


def test_an_object_of_the_jaws_colour_pressed_against_them_is_told_from_them_by_their_outline():
    # Sim, run 20261127T172533-skills-pick: a red brick on its side, centred against the red
    # fixed jaw, is one blob with it in the last frame. Alone, that frame's jaws take in the
    # brick's lit face and its box doesn't snap (it stays off the brick, to its left); with the
    # jaws as the frames before showed them, the box snaps onto the whole brick.
    frames = [(FIXTURES / f"wrist_sim_red_brick_pressed_to_jaw_20261127_{k}.jpg").read_bytes() for k in (6, 7, 8)]
    jaws = vision.JawOutline("red")
    for f in frames:
        jaws.see(f)
    img = cv2.imdecode(np.frombuffer(frames[-1], np.uint8), cv2.IMREAD_COLOR)
    alone, voted = vision.jaw_pixels(img, "red"), vision.jaw_pixels(img, jaws)
    clean = vision.jaw_pixels(cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR), "red")
    assert alone.sum() > 1.5 * clean.sum() and abs(int(voted.sum()) - int(clean.sum())) < 0.05 * clean.sum()
    box = [0.453, 0.415, 0.545, 0.724]  # the fast box the pick centred on
    look = vision.sample_look(frames[0], [0.4891, 0.3458, 0.5563, 0.5938], jaw_colour="red")
    assert vision.snap_box(frames[-1], box, look=look, jaw_colour="red")[1] != "snapped"
    snapped, how = vision.snap_box(frames[-1], box, look=look, jaw_colour=jaws)
    assert how == "snapped" and 0.47 < snapped[0] < 0.50 and 0.55 < snapped[2] < 0.58  # the brick: u 0.484-0.566


def test_a_jaw_outline_ignores_frames_without_jaws_and_resets():
    # A bright object in view can push the jaws out of jaw_pixels' split (run 20261127T185211's
    # first frame: none found); such a frame doesn't vote. reset(): the gripper moved.
    jaws = vision.JawOutline("red")
    blank = cv2.imencode(".jpg", np.full((480, 640, 3), 90, np.uint8))[1].tobytes()
    jaws.see(blank)
    assert jaws.outline is None and jaws.n == 0
    jaws.see((FIXTURES / "wrist_sim_red_brick_pressed_to_jaw_20261127_6.jpg").read_bytes())
    assert jaws.n == 1 and jaws.outline.any()
    jaws.reset()
    assert jaws.outline is None and jaws.n == 0
