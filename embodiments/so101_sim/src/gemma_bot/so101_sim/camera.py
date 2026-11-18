"""The simulated wrist camera: a LeRobot Camera rendering a SimWorld's camera at its fps on its
own thread (an OpenGL context belongs to the thread that made it), the latest frame kept for
read_latest(), as LeRobot's OpenCVCamera keeps its capture thread's. Frames are RGB, as
OpenCVCamera's default color mode, which the executor turns into JPEGs."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import mujoco
import numpy as np
from lerobot.cameras import Camera, CameraConfig

from gemma_bot.so101_sim import model
from gemma_bot.so101_sim.world import SimWorld

logger = logging.getLogger(__name__)


@CameraConfig.register_subclass("so101_sim")
@dataclass
class SimCameraConfig(CameraConfig):
    name: str = "wrist"  # the camera in the MuJoCo world
    fps: int = 30
    width: int = model.WIDTH
    height: int = model.HEIGHT


class SimCamera(Camera):
    world: SimWorld | None = None  # set before connect (SO101Sim): the config holds no objects

    def __init__(self, config: SimCameraConfig, world: SimWorld | None = None):
        super().__init__(config)
        self.config = config
        if world is not None:
            self.world = world
        self._frame: np.ndarray | None = None
        self._frame_t = 0.0
        self._new = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_connected(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @staticmethod
    def find_cameras() -> list[dict]:
        return []

    def connect(self, warmup: bool = True) -> None:
        if self.world is None:
            raise ConnectionError("the simulated camera has no world")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"sim_camera_{self.config.name}", daemon=True)
        self._thread.start()
        if warmup and not self._new.wait(5.0):
            raise ConnectionError(f"the simulated {self.config.name} camera rendered nothing in 5 s")

    def _run(self) -> None:
        renderer = mujoco.Renderer(self.world.m, self.height, self.width)
        try:
            period = 1.0 / self.fps
            while not self._stop.is_set():
                t = time.monotonic()
                with self.world.lock:
                    renderer.update_scene(self.world.d, camera=self.config.name)
                frame = renderer.render().copy()
                self._frame, self._frame_t = frame, time.monotonic()
                self._new.set()
                self._stop.wait(max(0.0, period - (time.monotonic() - t)))
        except Exception:
            logger.exception("the simulated %s camera stopped", self.config.name)
        finally:
            renderer.close()

    def read(self, color_mode=None) -> np.ndarray:
        return self.async_read()

    def async_read(self, timeout_ms: float = 200) -> np.ndarray:
        self._new.clear()
        if not self._new.wait(timeout_ms / 1000):
            raise TimeoutError(f"no frame from the simulated {self.config.name} camera in {timeout_ms} ms")
        return self._frame

    def read_latest(self, max_age_ms: int = 500) -> np.ndarray:
        if self._frame is None or (time.monotonic() - self._frame_t) * 1000 > max_age_ms:
            raise TimeoutError(f"the simulated {self.config.name} camera's latest frame is too old")
        return self._frame

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
