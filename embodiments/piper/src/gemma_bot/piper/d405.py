"""The Pika's Intel RealSense D405 as a CameraSource: colour and depth at 848x480, 30 fps, the
depth aligned to the colour (dual-piper-teleop arm/robot.py's D405: 29.0-29.3 fps measured, no
frames dropped over a good USB 3 link). Its own thread keeps the latest pair. Not run here yet:
the real arm's bring-up reads its intrinsics into configs/piper/calib.json from it.

No IR projector: depth is good from 7 to 50 cm, noisy beyond and on plain white (dual-piper-teleop
bench-results.md); 0 where it has none.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from gemma_bot.piper.io import Frame

logger = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 848, 480, 30


class D405Source:
    def __init__(self, serial: str | None = None):
        import pyrealsense2 as rs

        self.rs = rs
        found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()
                 if "D405" in d.get_info(rs.camera_info.name)]
        if not found:
            raise RuntimeError("no D405 found (the Pika's camera needs a USB 3 link)")
        cfg = rs.config()
        cfg.enable_device(serial or found[0])  # not another RealSense on the same computer
        cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
        self.pipe = rs.pipeline()
        prof = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = {"K": [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]], "dist": list(i.coeffs),
                           "size": [i.width, i.height]}
        logger.info("D405 %s: %s", serial or found[0], self.intrinsics)
        self._latest: Frame | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="d405", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frames = self.align.process(self.pipe.wait_for_frames(1000))
                c, d = frames.get_color_frame(), frames.get_depth_frame()
                if not c or not d:
                    continue
                depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale_mm
                self._latest = Frame(np.asanyarray(c.get_data()).copy(), np.clip(depth, 0, 65535).astype(np.uint16), time.time())
            except Exception as e:
                logger.warning("D405: %s", e)
                time.sleep(0.1)

    def latest(self) -> Frame | None:
        return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.pipe.stop()
