"""Textures for the simulated room, made once into ~/.cache/gemma-bot/textures/:
- the shoe box's ArUco markers, as make_markers.py prints them (DICT_5X5_100, ids 90 and 91, a
  60 mm black square with its 10 mm white margin), so the brain's marker detection reads them;
- the tennis ball: optic yellow with a little fuzz and its white seam (the classic two-lobed
  curve), as a cube map: MuJoCo wraps a cube texture onto a sphere without seams of its own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "gemma-bot" / "textures"
MARKER_MM, MARGIN_MM = 60.0, 10.0  # make_markers.py
MARKER_PX_PER_MM = 8  # convention: sharp at the front camera's closest look
BALL_FACE_PX = 256  # convention: each cube face; the ball is ~60 px across in the front camera at 30 cm
BALL_RGB = (207, 250, 170)  # fitted to LeKiwi's frames (model.py ROOM_AMBIENT's note), Nov 18; by eye it was (205, 222, 95)
SEAM_RGB = (235, 235, 225)
SEAM_HALF_WIDTH_RAD = 0.06  # convention: a ~4 mm seam on the 64.5 mm ball


def marker_png(marker_id: int) -> Path:
    """The marker with its white margin, as printed (make_markers.py)."""
    import cv2

    out = CACHE / f"aruco_5x5_100_id{marker_id}.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        side = int(MARKER_MM * MARKER_PX_PER_MM)
        m = int(MARGIN_MM * MARKER_PX_PER_MM)
        img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100), marker_id, side, borderBits=1)
        cv2.imwrite(str(out), cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255))
    return out


# The wrist calibration board as printed: the brain's boards.py SPECS["wrist"] (test_sim_new_arm
# holds them equal), its white margin by convention.
BOARD_SQUARES, BOARD_SQUARE_M, BOARD_MARKER_M, BOARD_MARGIN_M = (10, 7), 0.025, 0.018, 0.012
BOARD_PX_PER_M = 4000  # convention: sharp at the wrist camera's closest look


def board_png() -> Path:
    """The board's printed side with its white margin, as an image."""
    import cv2

    out = CACHE / f"wrist_board_{BOARD_PX_PER_M}.png"
    if not out.exists():
        (sx, sy), d = BOARD_SQUARES, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        board = cv2.aruco.CharucoBoard((sx, sy), BOARD_SQUARE_M, BOARD_MARKER_M, d, np.arange(sx * sy // 2))
        size = (int(round(sx * BOARD_SQUARE_M * BOARD_PX_PER_M)), int(round(sy * BOARD_SQUARE_M * BOARD_PX_PER_M)))
        m = int(round(BOARD_MARGIN_M * BOARD_PX_PER_M))
        img = cv2.copyMakeBorder(board.generateImage(size, marginSize=0, borderBits=1), m, m, m, m, cv2.BORDER_CONSTANT, value=255)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return out


def _seam(n: int = 720) -> np.ndarray:
    """Points along a tennis ball's seam (unit vectors): the classic two-lobed curve."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = 0.75, 0.25  # convention: the usual lobe shape
    p = np.stack([a * np.cos(t) + b * np.cos(3 * t), a * np.sin(t) - b * np.sin(3 * t), 2 * np.sqrt(a * b) * np.sin(2 * t)], axis=1)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def ball_png() -> Path:
    """The ball's cube map, one image laid out as MuJoCo's gridlayout ".U..LFRB.D.." (3 x 4)."""
    from PIL import Image

    out = CACHE / f"tennis_ball_cube_{'_'.join(map(str, BALL_RGB))}.png"  # a new colour, a new map
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    n = BALL_FACE_PX
    seam = _seam()
    rng = np.random.default_rng(64)
    u = (np.arange(n) + 0.5) / n * 2 - 1
    uu, vv = np.meshgrid(u, -u)
    ones = np.ones_like(uu)
    # Each face's outward directions (MuJoCo's cube faces: +x right, -x left, +y up... as a skybox).
    faces = {"R": (ones, vv, -uu), "L": (-ones, vv, uu), "U": (uu, ones, -vv), "D": (uu, -ones, vv),
             "F": (uu, vv, ones), "B": (-uu, vv, -ones)}
    grid = Image.new("RGB", (4 * n, 3 * n))
    where = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
    for face, (x, y, z) in faces.items():
        d = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        near = np.zeros(len(d))
        for k in range(0, len(d), 8192):  # the angle to the nearest seam point, in chunks
            near[k:k + 8192] = np.arccos(np.clip((d[k:k + 8192] @ seam.T).max(axis=1), -1, 1))
        img = np.empty((len(d), 3))
        img[:] = BALL_RGB
        img *= rng.uniform(0.9, 1.06, (len(d), 1))  # the felt's fuzz
        on = near < SEAM_HALF_WIDTH_RAD
        img[on] = SEAM_RGB
        gx, gy = where[face]
        grid.paste(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8).reshape(n, n, 3)), (gx * n, gy * n))
    grid.save(out)
    return out


WALL_PX = (1024, 256)  # convention: width, height of the wall texture (one wall's length, its height)
WALL_BLOCKS = 220  # convention: furniture, shelves, books, cloth: enough to break up a 3 m wall
WALL_SEED = 1118  # convention: the same clutter every time


def wall_png(shade: float) -> Path:
    """LeKiwi's room seen above the floor's horizon: clutter (shelves, books, a couch, a bag),
    mostly dark, some light, as rectangles of greys and browns. `shade` scales them all (0-1;
    model.WALL_SHADE, fitted to the robot's front frames). The same seeded pattern each time."""
    import cv2

    out = CACHE / f"wall_clutter_{shade:.3f}.png"
    if out.exists():
        return out
    rng = np.random.default_rng(WALL_SEED)
    w, h = WALL_PX
    img = np.full((h, w, 3), 0.25, np.float32)
    for _ in range(WALL_BLOCKS):
        bw, bh = int(rng.uniform(8, 160)), int(rng.uniform(16, h))
        x, y = int(rng.uniform(0, w - bw)), int(rng.uniform(0, h - bh))
        v = rng.beta(1.2, 3.0)  # mostly dark, a few light (a window, white drawers)
        tint = np.array([1.0, 1.0 - 0.15 * rng.random(), 1.0 - 0.3 * rng.random()], np.float32)  # greys to browns (BGR)
        img[y:y + bh, x:x + bw] = v * tint
    img = np.clip(img * shade, 0.0, 1.0)
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), (img * 255).astype(np.uint8))
    return out
