"""Where the calibration sheet lies, from one look of the wrist camera with the arm folded.

Before a calibration neither the camera nor the joints are measured, so this uses the shipped arm's: its
lens, its camera's mount, and where its arm lies folded. That is good to a centimetre or so, which is what
placing a sheet by hand needs. Every marker on the sheet is different, so any two tell where its
middle is. The markers' own corners, not the squares' (boards.detect): those need whole neighbouring markers,
and folded, the camera sees few (Jan 1 2027, 12 simulated new arms: a sheet in reach not found in 8 of 48 looks)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gemma_bot.brain.calibration import boards
from gemma_bot.models import so101_kinematics

BOARD = "wrist"
MIN_MARKERS = 2
JOINTS = ("arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll")


# How far off it may look. Simulated new arms calibrated as well as with the sheet in its place at 50 mm (towards
# the arm, away and sideways) and at 30 deg off; this look is itself up to 22 mm and 6 deg out on an arm not yet
# calibrated (12 simulated, camera mounts to 3 deg and folded poses to 4 deg apart). Jan 1 2027.
OFF_MM, TURNED_DEG = 30.0, 15.0


@dataclass(frozen=True)
class Place:
    """The sheet's middle from where it belongs: away from the arm, to the arm's left, and turned left."""

    away_mm: float
    left_mm: float
    turned_deg: float


def markers(jpeg: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """The corners of the sheet's markers in view: on the sheet (m) and in the picture (px)."""
    board = boards.BOARDS[BOARD]
    where = {int(i): np.asarray(p)[:, :2] for i, p in zip(board.getIds().ravel(), board.getObjPoints(), strict=True)}
    found, ids, _ = cv2.aruco.ArucoDetector(board.getDictionary()).detectMarkers(boards.decode(jpeg))
    seen = [(where[int(i)], c.reshape(4, 2)) for i, c in zip([] if ids is None else ids.ravel(), found, strict=True) if int(i) in where]
    if len(seen) < MIN_MARKERS:
        return None
    return np.vstack([a for a, _ in seen]).astype(float), np.vstack([b for _, b in seen]).astype(float)


def joints(setup, status: dict | None) -> dict[str, float]:
    """The arm's angles: as read once it's calibrated; before that, where an arm lies folded."""
    if (status or {}).get("arm_calibration") == "calibrated":
        return status["joints"]
    return tomllib.loads((setup.shipped / "robot.toml").read_text())["rest"]


def place(jpeg: bytes, at: dict[str, float], folder: Path, shipped: Path) -> Place | None:
    """The sheet's place, or None when the camera doesn't see enough of it. folder: this arm's calib.json."""
    seen = markers(jpeg)
    if seen is None:
        return None
    try:
        cam = json.loads((folder / "calib.json").read_text())["cameras"]["value"]["wrist"]
    except (OSError, ValueError, KeyError):  # not measured yet
        cam = json.loads((shipped / "calib.json").read_text())["cameras"]["value"]["wrist"]
    pose = so101_kinematics.forward_kinematics(np.radians([at[j] for j in JOINTS])) @ np.array(cam["T_tcp_cam"])
    on_sheet, px = seen[0], seen[1].reshape(-1, 1, 2)
    rays = np.c_[cv2.undistortPoints(px, np.array(cam["K"]), np.array(cam["dist"], float)).reshape(-1, 2), np.ones(len(px))] @ pose[:3, :3].T
    table = (pose[:3, 3] - rays * (pose[2, 3] / rays[:, 2:]))[:, :2]  # where each corner's ray meets the table, z = 0
    (sx, sy), square, _, _ = boards.SPECS[BOARD]
    middle = np.array([sx, sy]) * square / 2
    on_sheet = on_sheet - middle
    on_sheet[:, 1] *= -1  # the sheet's y runs down the page: seen from above, right-handed
    a, b = on_sheet - on_sheet.mean(0), table - table.mean(0)
    turn = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(turn), np.sin(turn)
    at_xy = table.mean(0) - np.array([[c, -s], [s, c]]) @ on_sheet.mean(0)
    want = tomllib.loads((shipped / "robot.toml").read_text())["calibration"]["board_x_m"]
    off = (np.degrees(turn) + 90.0 + 90.0) % 180.0 - 90.0  # its long side along the arm's left-right; either way up
    return Place(1000 * float(at_xy[0] - want), 1000 * float(at_xy[1]), float(off))


def judge(p: Place | None) -> dict:
    """Is it close enough, and if not, which way to move it, for someone facing the arm (its left is their right), as
    in the picture from above. A turn first: it changes the rest."""
    if p is None:
        return {"state": "unseen", "text": "The camera doesn't see the sheet. Slide it under the gripper tip as in the pictures, and check the light."}
    at = {"away_mm": round(p.away_mm), "left_mm": round(p.left_mm), "turned_deg": round(p.turned_deg)}
    if abs(p.turned_deg) > TURNED_DEG:
        return {"state": "off_place", "text": f"Turn the sheet about {abs(p.turned_deg):.0f}° {'clockwise' if p.turned_deg > 0 else 'anticlockwise'}, so its long side runs from left to right.", **at}
    moves = []
    if abs(p.away_mm) > OFF_MM:
        moves.append(f"{abs(p.away_mm) / 10:.0f} cm {'towards the arm' if p.away_mm > 0 else 'away from the arm'}")
    if abs(p.left_mm) > OFF_MM:
        moves.append(f"{abs(p.left_mm) / 10:.0f} cm to your {'left' if p.left_mm > 0 else 'right'} as you face the arm")
    if moves:
        return {"state": "off_place", "text": f"Move the sheet about {' and '.join(moves)}.", **at}
    return {"state": "ok", "text": "The sheet is in the right place.", **at}
