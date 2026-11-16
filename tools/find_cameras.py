"""Which camera index is which: a frame from each of OpenCV's indices 0-3, side by side with the
index written on it, saved to runs/cameras.jpg. Run from Terminal (macOS lets apps the user
allowed open cameras, not every process):

    cd ~/Work/gemma-bot && uv run python tools/find_cameras.py
"""

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "runs" / "cameras.jpg"
frames = []
for i in range(4):
    cap = cv2.VideoCapture(i)
    frame = None
    if cap.isOpened():
        for _ in range(15):  # let its exposure settle
            ok, f = cap.read()
            frame = f if ok else frame
    cap.release()
    print(f"index {i}: " + ("no camera" if frame is None else f"{frame.shape[1]}x{frame.shape[0]}"))
    if frame is not None:
        small = cv2.resize(frame, (480, 270))
        frames.append(cv2.putText(small, str(i), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3))
if frames:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), np.hstack(frames))
    print(f"saved {OUT}")
