"""The simulated wrist camera: a Camera (gemma_bot.executor.camera) rendering a SimWorld's camera at its fps on its
own thread (an OpenGL context belongs to the thread that made it), the latest frame kept for
read_latest(), as OpenCVCamera keeps its capture thread's. Frames are RGB, as
OpenCVCamera's default color mode, which the executor turns into JPEGs; drawn through the real
lens (model.lens: a wider pinhole render, remapped by the lens's distortion), and developed as
the real camera's sensor does where the world has one (Sensor: its white balance, exposure,
colour and noise)."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from gemma_bot.executor.camera import Camera, CameraConfig
from gemma_bot.sim import model
from gemma_bot.sim.world import SimWorld

# GEMMA_BOT_SIM_SHADOWS=0 draws the cameras without shadows, for computers with no GPU (CI). In
# software (Mesa llvmpipe or OSMesa, 2 cores of HP-15z, Nov 29) a 835x630 front frame took 611 ms
# with shadows and 120 ms without; the map size barely matters (398 ms at 512), so it is the
# shadow passes. At ~1 frame/s, reads that want a frame under 500 ms old failed.
SHADOWS = os.environ.get("GEMMA_BOT_SIM_SHADOWS", "1") != "0"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sensor:
    """What the real camera does to the light, each step as the real one runs it (LeKiwi's: auto
    exposure and white balance on, camera_controls.py): grey-world white balance (the channels'
    means made equal), auto exposure (a gain bringing the frame's mean L* to `mean_l`), and noise
    (8-bit levels, before the JPEG). No saturation step: the frames' saturation gap (the real
    wrist's 32 vs the sim's 25 after these, run 20261117T195617-plan replayed) is the floor's
    colour, not the sensor's, as the sim's red brick is already the more saturated (chroma 45 vs 37)."""

    mean_l: float
    noise_sd: float


GAMMA = 2.2  # convention: sRGB as a plain power, for the gains in linear light
AE_STEPS = 12  # convention: bisection steps for the exposure gain (to ~0.02% of its range)
TO_LINEAR = ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32)
OUT_LEVELS = 4096  # convention: linear light quantized this finely on the way back (under 0.1 of an 8-bit level)
FROM_LINEAR = ((np.arange(OUT_LEVELS) / (OUT_LEVELS - 1)) ** (1 / GAMMA) * 255.0).astype(np.float32)


def develop(rgb: np.ndarray, sensor: Sensor, rng: np.random.Generator) -> np.ndarray:
    """A rendered RGB frame as the sensor makes it (Sensor)."""
    lin = TO_LINEAR[rgb]
    means = lin.reshape(-1, 3).mean(axis=0)
    lin *= means.mean() / np.maximum(means, 1e-6)  # grey world
    small = lin[::4, ::4]  # convention: the exposure metered on every 4th pixel
    lum = small @ np.array([0.2126, 0.7152, 0.0722], np.float32)  # Rec. 709, sRGB's primaries

    def mean_l(g: float) -> float:
        y = np.clip(lum * g, 0.0, 1.0)
        return float(np.where(y > 0.008856, 116.0 * np.cbrt(y) - 16.0, 903.3 * y).mean())  # CIE L*

    lo, hi = 1 / 16, 16.0  # convention: the gain's range (+/- 4 stops)
    for _ in range(AE_STEPS):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if mean_l(mid) < sensor.mean_l else (lo, mid)
    out = FROM_LINEAR[(np.clip(lin * (lo * hi) ** 0.5, 0.0, 1.0) * (OUT_LEVELS - 1)).astype(np.int32)]
    out += sensor.noise_sd * rng.standard_normal(out.shape, dtype=np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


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
        lens = self.world.lenses.get(self.config.name, model.lens(np.eye(3), np.zeros(5)))
        rng = np.random.default_rng()
        renderer = mujoco.Renderer(self.world.m, lens["size"][1], lens["size"][0])
        try:
            period = 1.0 / self.fps
            while not self._stop.is_set():
                t = time.monotonic()
                with self.world.lock:
                    renderer.update_scene(self.world.d, camera=self.config.name)
                if not SHADOWS:
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                frame = model.frame(renderer.render(), lens)
                sensor = getattr(self.world, "sensors", {}).get(self.config.name)  # each frame: a trial may change it
                frame = develop(frame, sensor, rng) if sensor is not None else frame.copy()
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


SimCameraConfig.camera_class = SimCamera  # make_cameras_from_configs builds a SimCamera from its config
