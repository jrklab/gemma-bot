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

"""Classical image geometry on top of Gemma's boxes: Gemma finds the brick (an axis-aligned
box), OpenCV measures what a box can't say, its in-plane orientation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def brick_angle(jpeg: bytes, box, pad: float = 0.25, look: Look | None = None, jaw_colour: str | JawOutline | None = None) -> dict | None:
    """Long-axis angle of the brick inside `box` (x0, y0, x1, y1 image fractions), in degrees
    from image vertical, in (-90, 90], positive = clockwise in the image (top leaning right).

    The crop around the box is segmented by colour distance from the floor around it (the
    median L*a*b* of the crop's border ring), Otsu-thresholded, and the largest blob's
    minimum-area rectangle gives the angle. Works for any brick colour that differs from the
    floor. With the object's sampled colour (`look`), the blob is the pixels nearer its colour
    than the floor's instead: the floor-distance mask also takes in the brick's shadow (Oct 27,
    run 20261027T032148: a brick ~20 deg off square came out square with its shadow, fill 1.45,
    and fell back to 0 deg), while a shadow keeps the floor's chroma. Until Oct 30 that blob was
    a colour word's fixed hue range above a fixed saturation: a pale lime brick had 42 such
    pixels and no angle.
    Returns None if no plausible blob is found.
    """
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    win_x0, win_y0 = int(max(0, (x0 - pad * bw) * w)), int(max(0, (y0 - pad * bh) * h))
    win_x1, win_y1 = int(min(w, (x1 + pad * bw) * w)), int(min(h, (y1 + pad * bh) * h))
    crop = img[win_y0:win_y1, win_x0:win_x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return None
    mask = None
    if look is not None and look.distinct():
        lab = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
        ring = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
        mask = _nearer_look(lab, look, np.median(ring, axis=0)).astype(np.uint8) * 255
    if mask is None:
        lab = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(float), (5, 5), 0)
        ring = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
        bg = np.median(ring, axis=0)
        score = np.linalg.norm(lab - bg, axis=2)
        score = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if jaw_colour is not None:
        # The jaws (jaw_pixels) left out (elongated_fit's second try): a pink eraser just above
        # the red jaws took in a jaw's tip, its blob spanned 1.5 of its box and the angle was
        # refused (sim, Nov 26, run 20261126T100115-skills-pick; 0 of 3 picks there).
        mask[jaw_pixels(img, jaw_colour)[win_y0:win_y1, win_x0:win_x1]] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Every blob centred inside the model's box is the object: a tennis ball's white seam isn't
    # its colour and cuts its mask in two, and the larger piece alone read 1.41-1.57 long, a
    # brick's aspect (Nov 15, runs 20261115T134415, T140432: the ball not round, the grasp asked
    # for its angle). The pad around the box (floor) stays out.
    bx0, by0, bx1, by1 = x0 * w - win_x0, y0 * h - win_y0, x1 * w - win_x0, y1 * h - win_y0

    def centred_inside(cnt) -> bool:
        m = cv2.moments(cnt)
        return m["m00"] > 0 and bx0 <= m["m10"] / m["m00"] <= bx1 and by0 <= m["m01"] / m["m00"] <= by1

    parts = [cnt for cnt in contours if centred_inside(cnt)] or [max(contours, key=cv2.contourArea)]
    c = np.vstack(parts)
    (cx, cy), (rw, rh), a = cv2.minAreaRect(c)
    # OpenCV 4.5+: a in (0, 90], rw measured along the rotated x axis.
    long_angle = a if rw < rh else a - 90.0
    long_angle = (long_angle + 90.0) % 180.0 - 90.0
    box_area = bw * w * bh * h
    # The two midpoints of the rectangle's long sides: the object's width across its long axis.
    t = math.radians(long_angle)
    half = min(rw, rh) / 2
    nx, ny = math.cos(t) * half, math.sin(t) * half  # normal to the long axis (image vertical + angle)
    across = [[round((win_x0 + cx - nx) / w, 4), round((win_y0 + cy - ny) / h, 4)],
              [round((win_x0 + cx + nx) / w, 4), round((win_y0 + cy + ny) / h, 4)]]
    # ...and of its short sides: its length along the long axis.
    lx, ly = -math.sin(t) * max(rw, rh) / 2, math.cos(t) * max(rw, rh) / 2
    along = [[round((win_x0 + cx - lx) / w, 4), round((win_y0 + cy - ly) / h, 4)],
             [round((win_x0 + cx + lx) / w, 4), round((win_y0 + cy + ly) / h, 4)]]
    # Its extent along the image's horizontal through the centre: what the jaws (closing
    # left-right in the wrist image) have to clear, a residual angle included.
    us = cv2.boxPoints(((cx, cy), (rw, rh), a))[:, 0]
    extent_u = [[round((win_x0 + float(us.min())) / w, 4), round((win_y0 + cy) / h, 4)],
                [round((win_x0 + float(us.max())) / w, 4), round((win_y0 + cy) / h, 4)]]
    return {
        "angle_deg": round(float(long_angle), 1),
        "across": across,
        "along": along,
        "extent_u": extent_u,
        "aspect": round(float(max(rw, rh) / max(1.0, min(rw, rh))), 2),
        "fill": round(float(sum(cv2.contourArea(cnt) for cnt in parts) / max(1.0, box_area)), 2),
        # How much of the model's box the blob spans (its own upright bounding rectangle's area
        # over the box's): what `fill` stood for, without assuming the object fills its box. A thin
        # pen lying diagonally covers ~a quarter of its box's area and spans all of it (sim, Nov 21,
        # run 20261121T181447-skills-pick: fill 0.26, the angle refused).
        "span": round(float(np.prod(cv2.boundingRect(c)[2:]) / max(1.0, box_area)), 2),
        "center": [round((win_x0 + cx) / w, 4), round((win_y0 + cy) / h, 4)],
    }


# The jaws' colour as hue ranges (OpenCV's 0-180), saturated and not dark: LeKiwi's are blue, the
# desk arm's red (red wraps round 0); "none" for jaws of no strong colour (the Pika's dark grey),
# so no object's colour is taken for them.
JAW_HUES = {"blue": ((95, 135),), "red": ((0, 10), (170, 180)), "none": ()}


def _jaw_hue(hsv: np.ndarray, colour: str) -> np.ndarray:
    """Pixels of the jaws' hue (JAW_HUES[colour]); saturation and brightness are the caller's."""
    hue = np.zeros(hsv.shape[:2], bool)
    for lo, hi in JAW_HUES[colour]:
        hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) if lo == 0 or hi == 180 else (hsv[..., 0] > lo) & (hsv[..., 0] < hi)
    return hue


def jaw_geometry(jpeg: bytes, fixed: dict | None = None, band: float = 0.06, colour: str = "blue") -> dict | None:
    """Where the gripper's jaws are in a wrist frame, as image fractions: for the fixed jaw
    (rigid with the camera, on the right) and the moving one (left), the tip row (top of its
    blob) and the inner edge column in a band of `band` of the height just below that tip; and
    the opening between the inner edges. Jaws are saturated blobs of `colour` (JAW_HUES) in the
    lower half that reach the bottom edge (they enter from below; a brick of their colour lying
    apart from them doesn't).
    `fixed` (calib.json "wrist_jaws": fixed_tip_v, fixed_inner_u) replaces the fixed jaw's
    measurement, since it can't move in the image, and keeps a blue brick touching it from
    shifting it. None if no fixed jaw; the moving jaw's keys are None when it isn't seen."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = (_jaw_hue(hsv, colour) & (hsv[..., 1] > 120) & (hsv[..., 2] > 50)).astype(np.uint8)
    blue[: h // 2] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(blue)
    blobs = [i for i in range(1, n) if stats[i][cv2.CC_STAT_AREA] > 0.004 * h * w
             and stats[i][cv2.CC_STAT_TOP] + stats[i][cv2.CC_STAT_HEIGHT] >= h - 2]

    def jaw(i: int, inner_is_left: bool) -> tuple[float, float]:
        tip = stats[i][cv2.CC_STAT_TOP]
        rows = labels[tip : tip + max(1, int(band * h))] == i
        cols = np.nonzero(rows.any(axis=0))[0]
        return tip / h, (cols.min() if inner_is_left else cols.max()) / w

    if fixed is not None:
        fixed_tip, fixed_inner = fixed["fixed_tip_v"], fixed["fixed_inner_u"]
        left = [i for i in blobs if (stats[i][cv2.CC_STAT_LEFT] + stats[i][cv2.CC_STAT_WIDTH]) / w < fixed_inner - 0.01]
    else:
        blobs = sorted(blobs, key=lambda i: -stats[i][cv2.CC_STAT_AREA])[:2]
        if not blobs:
            return None
        blobs.sort(key=lambda i: cents[i][0])  # left to right
        fixed_tip, fixed_inner = jaw(blobs[-1], inner_is_left=True)
        left = blobs[:-1]
    out = {"fixed_tip_v": fixed_tip, "fixed_inner_u": fixed_inner,
           "moving_tip_v": None, "moving_inner_u": None, "opening_u": None}
    if left:
        moving_tip, moving_inner = jaw(max(left, key=lambda i: stats[i][cv2.CC_STAT_AREA]), inner_is_left=False)
        out.update(moving_tip_v=moving_tip, moving_inner_u=moving_inner, opening_u=fixed_inner - moving_inner)
    return out


# coloured_blobs: a LEGO brick's colour against the floor, a board's black and white and the jaws'
# blue (L*a*b* chroma: the red brick ~60, the wooden floor under 20), and its least size in the
# image (share of the frame: a 2x4 brick from the hover is ~1.5%).
BLOB_MIN_CHROMA = 35.0
BLOB_MIN_AREA = 0.002


def coloured_blobs(jpeg: bytes, min_chroma: float = BLOB_MIN_CHROMA, jaw_colour: str = "blue") -> list[list[float]]:
    """The boxes (image fractions) of the strongly coloured blobs in a frame, not the jaws'
    colour (JAW_HUES), largest first: what the calibration's gripper step finds a brick by,
    without a model."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    h, w = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    jaw = _jaw_hue(hsv, jaw_colour) & (hsv[..., 1] > 120)
    mask = ((np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) > min_chroma) & ~jaw).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = [stats[i] for i in range(1, n) if stats[i][cv2.CC_STAT_AREA] >= BLOB_MIN_AREA * h * w]
    blobs.sort(key=lambda st: -st[cv2.CC_STAT_AREA])
    return [[round(float(x) / w, 4), round(float(y) / h, 4), round(float(x + bw) / w, 4), round(float(y + bh) / h, 4)]
            for x, y, bw, bh, _ in blobs]


# An outline at least this much longer than wide has a long side to align the jaws to (a 2x4
# brick ~2); under it, round enough for any roll (a ball ~1).
ELONGATED_ASPECT = 1.4

# snap_top: the object's colour is its box's top band (this share of the box's height, the
# middle of its width); a row above the box is still the object while this share of its middle
# is within TOP_MATCH_SPREADS of that colour's own spread (never under TOP_MIN_DELTA_E, L*a*b*);
# searched up to TOP_REACH of the box's height above it.
TOP_BAND = 0.15
TOP_SIDE_MARGIN = 0.2
TOP_ROW_SHARE = 0.5
TOP_MATCH_SPREADS = 3.0
TOP_MIN_DELTA_E = 12.0
TOP_REACH = 0.5


def snap_top(jpeg: bytes, box) -> tuple[list[float], str]:
    """A front-camera box's top raised to the object's own top edge. Gemma's boxes leave out a
    thin rim the colour of what's behind it: a paper cup's white lip against a light room,
    17-32 px short, read 6.5 cm tall as 5.0-5.7 (Nov 4, run 20261104T094659); its height is
    measured from the box's top (geometry.front_object_height). Walks up from the box's top
    while the rows' middle keeps the colour of the box's top band. Only ever raises the top (a
    higher top raises the place heights, the safe side); unchanged when the colour goes on past
    TOP_REACH (no edge: the object against its own colour); within the walk, the top goes on
    the strongest horizontal edge. Returns (box, how)."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return list(box), "no image"
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) * w, (y1 - y0) * h
    c0, c1 = int(x0 * w + TOP_SIDE_MARGIN * bw), int(x1 * w - TOP_SIDE_MARGIN * bw)
    top = int(round(y0 * h))
    if c1 - c0 < 3 or bh < 4:
        return list(box), "too small"
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    band = lab[top : top + max(2, int(TOP_BAND * bh)), c0:c1].reshape(-1, 3)
    ref = np.median(band, axis=0)
    spread = float(np.median(np.linalg.norm(band - ref, axis=1)))
    thr = max(TOP_MIN_DELTA_E, TOP_MATCH_SPREADS * spread)
    lowest = max(0, top - int(TOP_REACH * bh))
    y = top
    while y - 1 >= lowest:
        row = np.linalg.norm(lab[y - 1, c0:c1] - ref, axis=1)
        if np.mean(row <= thr) < TOP_ROW_SHARE:
            break
        y -= 1
    if y - 1 < lowest and y < top:
        return list(box), "no edge within reach"
    if y == top:
        return list(box), "already at the edge"
    # The colour can run on past the rim into a background of nearly its colour (Nov 4: a
    # light wall behind the cup's white rim, 18 px past it): the top is the strongest
    # horizontal edge between where the colour ends and the box's own top, across the middle.
    rows = lab[y - 1 : top + 2, c0:c1]
    edge = np.linalg.norm(rows[2:] - rows[:-2], axis=2).mean(axis=1)  # row k+1 against its neighbours
    y = y + int(np.argmax(edge))
    if y >= top:
        return list(box), "already at the edge"
    return [x0, y / h, x1, y1], f"raised {top - y} px"


# The voted outline's margin: a clean frame's jaws differ from the vote by up to ~1.5k of their
# ~29k pixels, 1-2 px along their edge (sim, Nov 27 runs).
JAW_OUTLINE_MARGIN_PX = 4  # convention: twice that


class JawOutline:
    """The jaws as most wrist frames since the gripper last moved show them: each pixel that is
    jaw_pixels in at least half of those frames that found any jaws, grown by
    JAW_OUTLINE_MARGIN_PX. The fixed jaw is rigid with the camera and the moving one keeps its
    place until the gripper moves (reset()), so pixels of the jaws' colour outside it are an
    object touching them, not jaw.
    Until Nov 27 each frame's jaw_pixels alone said what was jaw, and a red brick on its side
    pressed against the red fixed jaw was one blob with it: its box shrank onto its shadowed face,
    the centring moved it further onto the jaw and the jaw landed on its top (sim, 3 of 51 red
    brick picks Nov 26-27, runs 20261126T115925, 20261127T172533, 20261127T185211-skills-pick;
    6k-86k pixels outside this outline in those frames, none in the frames before). One frame
    can't serve as the outline: jaw_pixels' split moves with what else is in view, and a bright
    red brick or yellow pencil drops the jaws out of it partly or wholly (run 20261127T185211's
    first frame: none; T173058's fifth: 305 pixels of ~20k). The vote outweighs both.
    Pass it as `jaw_colour` to the functions here; empty, it leaves jaw_pixels as it is."""

    def __init__(self, colour: str):
        self.colour = colour
        self.votes: np.ndarray | None = None
        self.n = 0
        self.outline: np.ndarray | None = None

    def reset(self) -> None:
        self.votes, self.n, self.outline = None, 0, None

    def see(self, jpeg: bytes) -> None:
        """Adds a wrist frame's jaws to the vote (a frame where none are found adds nothing)."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        m = jaw_pixels(img, self.colour)
        if not m.any():
            return
        if self.votes is None or self.votes.shape != m.shape:
            self.votes, self.n = np.zeros(m.shape, np.int32), 0
        self.votes += m
        self.n += 1
        k = 2 * JAW_OUTLINE_MARGIN_PX + 1
        self.outline = cv2.dilate((2 * self.votes >= self.n).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def jaw_pixels(img: np.ndarray, colour: str | JawOutline) -> np.ndarray:
    """The jaws in a wrist frame (BGR): pixels of their hue (JAW_HUES) that stand out from the
    floor (Otsu's split of their colour distance from the frame's median, as _object_pixels),
    in blobs reaching the bottom edge, where the jaws enter (as jaw_geometry). Until Nov 26 every
    pixel of their hue was jaw: on the sim's brown table the floor's darker pixels pass red's hue
    and saturation, and with them a red brick lying in view, so its boxes never snapped; the fast
    model's boxes drifted a brick's width onto the arm's shadow and the centring gave up (4 of 6
    sim picks of a brick on its side 22 cm out, runs 20261125T150804-skills-pick ...), or were
    rejected there and the main model missed it (5 of 6 at 15 cm, run 20261125T150025).
    With a JawOutline, only those inside its outline (an object of their colour touching them
    is not jaw)."""
    outline = None
    if isinstance(colour, JawOutline):
        colour, outline = colour.colour, colour.outline
    h = img.shape[0]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 1:].astype(np.float32)
    d = np.linalg.norm(ab - np.median(ab.reshape(-1, 2), axis=0), axis=-1)
    d8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cut, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (_jaw_hue(hsv, colour) & (hsv[..., 1] > 120) & (d8 > cut)).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask)
    jaw = np.isin(labels, [i for i in np.unique(labels[h - 1]) if i != 0])
    return jaw & outline if outline is not None and outline.shape == jaw.shape else jaw


def snap_box(jpeg: bytes, box, min_chroma: float = 25.0, look: Look | None = None,
             jaw_colour: str | JawOutline = "blue") -> tuple[list[float], str]:
    """Gemma's box moved onto the coloured blob it was aimed at. E4B's wrist boxes can land a
    brick-height off the brick (Oct 24, red brick next to the jaws: the box on bare floor just
    above it, while the centring chased it); the brick itself is plain to colour segmentation.

    Searches a window of the box padded by one box size each way for strongly coloured pixels
    (L*a*b* chroma, not the jaws' colour, not dark), and takes the blob that overlaps the box
    most, else the nearest one. The box is replaced by that blob's bounding box when the blob
    is a plausible size for it (0.3x-3x the area); otherwise the box comes back unchanged.

    With the object's sampled colour (`look`), the blob is the pixels nearer its colour than the
    floor's, and blobs of another colour are skipped: Oct 26, lining up a held red brick over a
    blue one, the blue brick was masked out as jaw and the box snapped onto the held red brick.
    A saturated blue target is still masked as jaw, so its box comes back unsnapped.

    jaw_colour: the robot's jaws (JAW_HUES; params.JAW_COLOUR). Masked as blue on the desk arm,
    whose jaws are red, they weren't masked at all: a white bowl's sampled colour took the held
    pink brick's and the jaws', and 22 of its 66 rim boxes snapped onto the jaws (Nov 21, run
    20261121T170944-voice: the arm over the bowl, the place never settled). The jaws are
    jaw_pixels: an object of their colour lying apart from them is not. Returns (box, how)."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return list(box), "no image"
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    win_x0, win_y0 = int(max(0, (x0 - bw) * w)), int(max(0, (y0 - bh) * h))
    win_x1, win_y1 = int(min(w, (x1 + bw) * w)), int(min(h, (y1 + bh) * h))
    crop = img[win_y0:win_y1, win_x0:win_x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return list(box), "empty window"
    lab = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(float)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    jaw = jaw_pixels(img, jaw_colour)[win_y0:win_y1, win_x0:win_x1]
    if look is not None and look.distinct():
        ring = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
        floor_ab = np.median(ring[:, 1:], axis=0)
        mask = (_nearer_look(lab, look, np.median(ring, axis=0)) & ~jaw).astype(np.uint8) * 255
    else:
        floor_ab = None
        mask = ((chroma > min_chroma) & ~jaw & (lab[..., 0] > 40)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return list(box), "no coloured blob"
    bx0, by0, bx1, by1 = x0 * w - win_x0, y0 * h - win_y0, x1 * w - win_x0, y1 * h - win_y0
    best, best_key = None, None
    for i in range(1, n):
        sx, sy, sw, sh, area = stats[i]
        if area < 0.1 * bw * w * bh * h:
            continue
        # The whole blob's colour, not each pixel's: a brick's shaded side drifts while the blob
        # as a whole stays nearer the object's colour.
        if floor_ab is not None:
            blob = np.median(lab[labels == i][:, 1:], axis=0)
            if np.linalg.norm(blob - look.ab) >= np.linalg.norm(blob - floor_ab):
                continue
        ov = max(0, min(bx1, sx + sw) - max(bx0, sx)) * max(0, min(by1, sy + sh) - max(by0, sy))
        d = math.hypot(cents[i][0] - (bx0 + bx1) / 2, cents[i][1] - (by0 + by1) / 2)
        key = (ov > 0, ov, -d)
        if best_key is None or key > best_key:
            best, best_key = i, key
    if best is None:
        return list(box), "blobs too small"
    sx, sy, sw, sh, _ = stats[best]
    ratio = sw * sh / max(1.0, bw * w * bh * h)
    if not 0.3 <= ratio <= 3.0:
        return list(box), f"blob {ratio:.1f}x the box"
    return [(win_x0 + sx) / w, (win_y0 + sy) / h, (win_x0 + sx + sw) / w, (win_y0 + sy + sh) / h], "snapped"


@dataclass
class Look:
    """An object's colour as one camera sees it, sampled from a box the main model chose
    (sample_look): no colour names, no fixed hue or saturation ranges. A red brick can be
    saturated, dark or bright red; a green one light or dark: the words are the models' to
    judge (on the whole scene, where they compare), the pixels only follow what they chose.

    ab: the median chroma (L*a*b* a, b; OpenCV's 0-255 scale) of the object's pixels; floor_ab:
    the floor's around it then; spread, floor_spread: their pixels' mean distance from those."""

    ab: np.ndarray
    floor_ab: np.ndarray
    spread: float
    floor_spread: float = 0.0

    def distinct(self) -> bool:
        """Can colour tell this object from the floor? Not when their colours lie closer than
        the object's and the floor's own pixel scatter together (a white cup on a beige floor;
        the wood grain is the floor's scatter)."""
        return float(np.linalg.norm(self.ab - self.floor_ab)) > self.spread + self.floor_spread


def _box_and_ring(img: np.ndarray, box, pad: float = 0.25, jaw_colour: str | JawOutline | None = None):
    """The box's L*a*b* pixels and the floor's median a, b in a ring around it (pad of the
    box's size each way, at least 3 px): the floor right where the object lies. The jaws
    (jaw_pixels, when their colour is given) are neither: a pink eraser's box that took in a red
    jaw's tip read the jaw's colour by one pixel row more of it and failed the colour check, the
    eraser in plain view (sim, Nov 26, run 20261126T095859-skills-pick)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) * w, (y1 - y0) * h
    px, py = max(3, int(pad * bw)), max(3, int(pad * bh))
    win_x0, win_y0 = max(0, int(x0 * w) - px), max(0, int(y0 * h) - py)
    win_x1, win_y1 = min(w, int(x1 * w) + px), min(h, int(y1 * h) + py)
    lab = cv2.cvtColor(cv2.GaussianBlur(img[win_y0:win_y1, win_x0:win_x1], (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = np.zeros(lab.shape[:2], bool)
    inside[int(y0 * h) - win_y0 : int(y1 * h) - win_y0, int(x0 * w) - win_x0 : int(x1 * w) - win_x0] = True
    jaw = jaw_pixels(img, jaw_colour)[win_y0:win_y1, win_x0:win_x1] if jaw_colour is not None else np.zeros_like(inside)
    inside &= ~jaw
    ring = lab[~inside & ~jaw][:, 1:] if (~inside & ~jaw).any() else lab.reshape(-1, 3)[:, 1:]
    return lab, inside, np.median(ring, axis=0), ring


def _object_pixels(lab: np.ndarray, inside: np.ndarray, floor_ab: np.ndarray) -> np.ndarray:
    """The box's pixels that aren't floor: Otsu's split of their colour distance from the floor
    (the data sets the cut, not a number). (N, 3) L*a*b*."""
    px = lab[inside]
    if len(px) < 2:
        return px
    d = np.linalg.norm(px[:, 1:] - floor_ab, axis=1)
    if np.ptp(d) < 1e-6:
        return px[:0]
    d8 = cv2.normalize(d.reshape(-1, 1), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cut, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return px[d8.ravel() > cut]


def sample_look(jpeg: bytes, box, jaw_colour: str | JawOutline | None = None) -> Look | None:
    """The object's colour in the box the main model chose, or None if nothing stands out.
    With the jaws' colour, the jaws (jaw_pixels) are left out, unless they fill most of the box:
    a white marker on a grey card took the red jaw in its box (13% of it) for its colour, 94% of
    the box's pixels that stood out, and the centring then followed the jaw (desk, Nov 27, run
    20261127T165815-skills-pick). A red brick against the red jaw is one blob with it, 91-98% of
    its box (sim, run 20261126T115925-skills-pick): without the jaws, a sliver of floor and shadow
    would be sampled as its colour."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if jaw_colour is not None:
        h, w = img.shape[:2]
        in_box = jaw_pixels(img, jaw_colour)[int(box[1] * h) : int(box[3] * h), int(box[0] * w) : int(box[2] * w)]
        if in_box.size and in_box.mean() >= 0.5:  # convention: most of the box is jaw, the object one blob with them
            jaw_colour = None
    lab, inside, floor_ab, ring = _box_and_ring(img, box, jaw_colour=jaw_colour)
    obj = _object_pixels(lab, inside, floor_ab)
    if len(obj) == 0:
        return None
    ab = np.median(obj[:, 1:], axis=0)
    return Look(ab=ab, floor_ab=floor_ab, spread=float(np.mean(np.linalg.norm(obj[:, 1:] - ab, axis=1))),
                floor_spread=float(np.mean(np.linalg.norm(ring - floor_ab, axis=1))))


def look_matches(jpeg: bytes, box, look: Look | None, jaw_colour: str | JawOutline | None = None) -> tuple[bool, str]:
    """Does the box hold the sampled object? Its non-floor pixels' colour must be nearer the
    object's than the floor's is, and nearer it than the object's own colour is to the floor's:
    the object sets the scale (a pale pink brick, its colour close to the floor's, accepts only
    small changes; a vivid one larger), no threshold. The first condition alone let a pale pink
    sample accept blue and red bricks (Oct 30, 5 of 84 checks). With no sample, or an object
    colour can't tell from the floor, it passes: the main model's choice stands."""
    if look is None:
        return True, "no sample"
    if not look.distinct():
        return True, "colour can't tell it from the floor"
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False, "no image"
    ok, why = _matches(img, box, look)
    if not ok and jaw_colour is not None:
        # Tried again without the jaws, as elongated_fit is: a box that takes in a jaw's tip can
        # read the jaw's colour, while an object of the jaws' colour touching them is all jaw.
        ok2, why2 = _matches(img, box, look, jaw_colour)
        if ok2:
            return True, why2 + ", the jaws left out"
    return ok, why


def _matches(img: np.ndarray, box, look: Look, jaw_colour: str | JawOutline | None = None) -> tuple[bool, str]:
    """look_matches' test of one box, the jaws (jaw_pixels) left out when their colour is given."""
    lab, inside, floor_ab, _ = _box_and_ring(img, box, jaw_colour=jaw_colour)
    obj = _object_pixels(lab, inside, floor_ab)
    if len(obj) == 0:
        return False, "nothing but floor"
    c = np.median(obj[:, 1:], axis=0)
    to_obj, to_floor = float(np.linalg.norm(c - look.ab)), float(np.linalg.norm(c - floor_ab))
    own = float(np.linalg.norm(look.ab - look.floor_ab))
    return to_obj < min(to_floor, own), f"colour {to_obj:.0f} from the object's ({own:.0f} from the floor), {to_floor:.0f} from the floor's"


NEUTRAL_AB = np.array([128.0, 128.0])  # convention: L*a*b* a, b of a colourless pixel (OpenCV's scale)


def _nearer_look(lab: np.ndarray, look: Look, floor: np.ndarray) -> np.ndarray:
    """Pixels whose chroma is nearer the object's than the floor's (floor: its L*a*b*): the
    object, its shadow (a darker floor, the floor's chroma) not. For an object of a colour (one
    its pixels' scatter keeps clear of grey), not the dark colourless ones either: darker than
    the floor and nearer grey than the object's colour. The PiPER's dark grey fingers passed as
    a light green ball (grey lies nearer its yellow-green than the brown table's chroma): its box
    took a finger in, its centre swung 0.48 <-> 0.63 while the ball sat at 0.52 (sim run
    20261119T131012-skills-pick); over 1056 wrist boxes of LeKiwi and the desk arm (Nov 15-16)
    it changes none. Grey alone, without dark, cut the glare-lit light green block in half."""
    ab = lab[..., 1:]
    to_look = np.linalg.norm(ab - look.ab, axis=-1)
    mask = to_look < np.linalg.norm(ab - floor[1:], axis=-1)
    if np.linalg.norm(look.ab - NEUTRAL_AB) > look.spread:
        mask &= ~((lab[..., 0] < floor[0]) & (to_look >= np.linalg.norm(ab - NEUTRAL_AB, axis=-1)))
    return mask


def side_profile(jpeg: bytes, box, look: Look | None = None) -> list[tuple[float, float, float]]:
    """The object's silhouette row by row in a side-on (front camera) box: [(v, u_left, u_right)],
    image fractions, top to bottom, for the rows where the object's blob is. The blob as
    brick_angle finds it (the object's sampled colour, else its difference from the floor around
    it), the largest one; each row's extent across it. Empty when there's no blob."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    pad = 0.15  # convention: some floor and background around the box, for its colour
    cx0, cy0 = int(max(0, (x0 - pad * bw) * w)), int(max(0, (y0 - pad * bh) * h))
    cx1, cy1 = int(min(w, (x1 + pad * bw) * w)), int(min(h, (y1 + pad * bh) * h))
    crop = img[cy0:cy1, cx0:cx1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return []
    lab = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
    ring = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3), lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    if look is not None and look.distinct():
        mask = _nearer_look(lab, look, np.median(ring, axis=0)).astype(np.uint8) * 255
    else:
        score = np.linalg.norm(lab - np.median(ring, axis=0), axis=2)
        score = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return []
    blob = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = []
    for r in range(blob.shape[0]):
        cols = np.nonzero(blob[r])[0]
        if cols.size:
            out.append(((cy0 + r) / h, (cx0 + cols.min()) / w, (cx0 + cols.max() + 1) / w))
    return out


def measured_angle_of(jpeg: bytes, box, look: Look | None = None, jaw_colour: str | JawOutline | None = None) -> tuple[float | None, str]:
    """The object's long-side angle from image vertical and how it was measured, or (None,
    "unmeasured") when the colour blob isn't elongated or doesn't span the model's box: v2 doesn't
    fall back to a guess (v1's box-shape fallback said 0 deg for bricks 15-22 deg off, Oct 27).
    The span, not the fill: until Nov 21 a blob had to fill 40% of the box's area, which a pen or
    pencil lying diagonally never does (4 of 10 sim picks: "angle couldn't be measured")."""
    m = elongated_fit(jpeg, box, look, jaw_colour=jaw_colour)
    return (m["angle_deg"], "fit") if m is not None else (None, "unmeasured")


def elongated_fit(jpeg: bytes, box, look: Look | None = None, spanning: bool = True, jaw_colour: str | JawOutline | None = None) -> dict | None:
    """brick_angle's fit when it is an elongated blob spanning the model's box (what
    measured_angle_of takes an angle from), else None. spanning=False: any elongated blob
    centred in the box (brick_angle's), however the box frames it: for where the object is, the
    blob is the better measure when the box is off (the fast model's boxes of a brick on its side
    jumped a box's width between looks, the blob stayed put; sim, run 20261121T223027-skills-pick).
    With the jaws' colour, a fit that fails is tried again without the jaws (brick_angle's
    jaw_colour): an object of their colour touching them can't be told from them by colour, so the
    first try keeps them (sim, Nov 26: a red brick against the red jaw is all jaw_pixels)."""

    def fits(m: dict | None) -> bool:
        return m is not None and (not spanning or 0.4 <= m["span"] <= 1.15) and m["aspect"] >= ELONGATED_ASPECT

    m = brick_angle(jpeg, box, look=look) if jpeg else None
    if not fits(m) and jpeg and jaw_colour is not None:
        m = brick_angle(jpeg, box, look=look, jaw_colour=jaw_colour)
    return m if fits(m) else None
