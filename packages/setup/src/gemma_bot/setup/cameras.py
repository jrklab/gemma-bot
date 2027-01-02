"""Step 6: a picture from every camera. A program of its own (`python -m gemma_bot.setup.cameras
--out <folder>`), because macOS asks for camera permission only on a program's main thread, which
the page's server doesn't have to spare. Its last line is JSON: [{"camera": "0", "picture": "0.jpg",
"size": [w, h], "dark": false}, ...]. "camera" is what so101-desk-server --wrist-camera takes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2

INDICES = 4  # as tools/find_cameras.py
SETTLE = 15  # frames, for the exposure
DARK = 8.0  # mean grey level: a lens cap, or macOS's black frames without permission


def called(camera: str) -> str:
    """A camera's name for people: a number on a Mac, the maker's name in Linux's long path."""
    name = camera.rsplit("/", 1)[-1]
    return name.removeprefix("usb-").split("-video-index")[0].replace("_", " ") if "/" in camera else f"camera {camera}"


def sources(by_id: Path = Path("/dev/v4l/by-id")) -> list[int | str]:
    """Linux: the stable names (index0: index1 is the same camera's metadata). Else OpenCV's indices."""
    named = sorted(str(p) for p in by_id.glob("*-video-index0")) if by_id.is_dir() else []
    return named or list(range(INDICES))


def look(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    found = []
    for n, src in enumerate(sources()):
        cap = cv2.VideoCapture(src)
        frame = None
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # what the executor asks for
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(SETTLE):
                ok, f = cap.read()
                frame = f if ok else frame
        cap.release()
        if frame is not None:
            cv2.imwrite(str(out / f"{n}.jpg"), frame)
            found.append({"camera": str(src), "picture": f"{n}.jpg", "size": [frame.shape[1], frame.shape[0]],
                          "dark": bool(frame.mean() < DARK)})
    return found


def look_apart(out: Path, timeout: float = 60) -> tuple[list[dict], str]:
    """look() in its own process: (the cameras, what it printed besides)."""
    r = subprocess.run([sys.executable, "-m", "gemma_bot.setup.cameras", "--out", str(out)],
                       capture_output=True, text=True, timeout=timeout)
    lines = r.stdout.strip().splitlines()
    try:
        return json.loads(lines[-1]), r.stderr[-2000:]
    except (IndexError, ValueError):
        return [], (r.stderr or r.stdout)[-2000:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    print(json.dumps(look(ap.parse_args().out)))
