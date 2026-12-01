# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
#
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec) lerobot/cameras/camera.py,
# lerobot/cameras/configs.py, lerobot/cameras/utils.py, lerobot/cameras/opencv/camera_opencv.py and
# lerobot/cameras/opencv/configuration_opencv.py, without draccus.

"""The executors' cameras: LeRobot's Camera base class and its OpenCVCamera, with the fork's
connect retry, behaving as LeRobot's do (the same calls on cv2.VideoCapture, in the same order:
test_parity_lekiwi_with_lerobot.py at fbb75e2, deleted with LeRobot).

Left out of LeRobot's: find_cameras (tools/find_cameras.py does that job), the draccus
ChoiceRegistry behind CameraConfig (make_cameras_from_configs builds an OpenCVCamera from an
OpenCVCameraConfig, any other camera from its config's camera_class) and the Windows MSMF
environment switch.
"""

from __future__ import annotations

import abc
import logging
import math
import time
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, ClassVar

import cv2
from numpy.typing import NDArray

from gemma_bot.feetech.bus import (
    DeviceNotConnectedError,
    check_if_already_connected,
    check_if_not_connected,
)

logger = logging.getLogger(__name__)


# --- configs (configs.py, opencv/configuration_opencv.py) ---


class ColorMode(str, Enum):  # noqa: UP042 - as LeRobot's: a StrEnum's str() differs
    RGB = "rgb"
    BGR = "bgr"

    @classmethod
    def _missing_(cls, value: object) -> None:
        raise ValueError(f"`color_mode` is expected to be in {list(cls)}, but {value} is provided.")


class Cv2Rotation(int, Enum):
    NO_ROTATION = 0
    ROTATE_90 = 90
    ROTATE_180 = 180
    ROTATE_270 = -90

    @classmethod
    def _missing_(cls, value: object) -> None:
        raise ValueError(f"`rotation` is expected to be in {list(cls)}, but {value} is provided.")


class Cv2Backends(int, Enum):
    ANY = 0
    V4L2 = 200
    DSHOW = 700
    PVAPI = 800
    ANDROID = 1000
    AVFOUNDATION = 1200
    MSMF = 1400

    @classmethod
    def _missing_(cls, value: object) -> None:
        raise ValueError(f"`backend` is expected to be in {list(cls)}, but {value} is provided.")


@dataclass(kw_only=True)
class CameraConfig:
    """A camera's frame rate and size; a subclass names its camera class (camera_class) for
    make_cameras_from_configs."""

    camera_class: ClassVar[type[Camera] | None] = None

    fps: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class OpenCVCameraConfig(CameraConfig):
    """Configuration class for OpenCV-based camera devices or video files.

    Attributes:
        index_or_path: Either an integer representing the camera device index,
                      or a Path object pointing to a video file.
        fps: Requested frames per second for the color stream.
        width: Requested frame width in pixels for the color stream.
        height: Requested frame height in pixels for the color stream.
        color_mode: Color mode for image output (RGB or BGR). Defaults to RGB.
        rotation: Image rotation setting (0°, 90°, 180°, or 270°). Defaults to no rotation.
        warmup_s: Time reading frames before returning from connect (in seconds)
        fourcc: FOURCC code for video format (e.g., "MJPG", "YUYV", "I420"). Defaults to None (auto-detect).
        backend: OpenCV backend identifier (https://docs.opencv.org/3.4/d4/d15/group__videoio__flags__base.html). Defaults to ANY.
        connect_retry_timeout_s: If > 0, retry a failed connect() (open or warmup failure) with a
                      fixed delay until this many seconds have elapsed, instead of failing on the
                      first attempt. Useful for USB cameras that aren't reliably ready right after
                      boot. Defaults to 0 (no retry, fail immediately as before).
        connect_retry_interval_s: Delay between connect() retry attempts when
                      `connect_retry_timeout_s` > 0. Defaults to 2.0 seconds.

    Note:
        - Only 3-channel color output (RGB/BGR) is currently supported.
        - FOURCC codes must be 4-character strings (e.g., "MJPG", "YUYV").
        - Setting FOURCC can help achieve higher frame rates on some cameras.
    """

    index_or_path: int | Path
    color_mode: ColorMode = ColorMode.RGB
    rotation: Cv2Rotation = Cv2Rotation.NO_ROTATION
    warmup_s: int = 1
    fourcc: str | None = None
    backend: Cv2Backends = Cv2Backends.ANY
    connect_retry_timeout_s: float = 0.0
    connect_retry_interval_s: float = 2.0

    def __post_init__(self) -> None:
        self.color_mode = ColorMode(self.color_mode)
        self.rotation = Cv2Rotation(self.rotation)
        self.backend = Cv2Backends(self.backend)

        if self.fourcc is not None and (not isinstance(self.fourcc, str) or len(self.fourcc) != 4):
            raise ValueError(
                f"`fourcc` must be a 4-character string (e.g., 'MJPG', 'YUYV'), but '{self.fourcc}' is provided."
            )


# --- the base class (camera.py) ---


class Camera(abc.ABC):
    """Base class for camera implementations.

    Manages basic camera properties (FPS, resolution) and core operations:
    - Connection/disconnection
    - Frame capture (sync/async/latest)

    Attributes:
        fps (int | None): Configured frames per second
        width (int | None): Frame width in pixels
        height (int | None): Frame height in pixels
    """

    def __init__(self, config: CameraConfig):
        self.fps: int | None = config.fps
        self.width: int | None = config.width
        self.height: int | None = config.height

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.disconnect()

    def __del__(self) -> None:
        """Destructor safety net: disconnects if garbage collected while connected."""
        try:
            if self.is_connected:
                self.disconnect()
        except Exception:  # nosec B110
            pass

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """True if the camera is connected and ready to capture frames."""

    @abc.abstractmethod
    def connect(self, warmup: bool = True) -> None:
        """Establish connection to the camera; with warmup, capture frames before returning."""

    @abc.abstractmethod
    def read(self) -> NDArray[Any]:
        """Capture and return a single frame synchronously (blocking)."""

    @abc.abstractmethod
    def async_read(self, timeout_ms: float = ...) -> NDArray[Any]:
        """Return the latest unconsumed frame, waiting up to `timeout_ms` for a new one.

        Raises:
            TimeoutError: If no new frame arrives within `timeout_ms`.
        """

    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        """Return the most recent frame immediately (peeking); it may be stale.

        Raises:
            TimeoutError: If the latest frame is older than `max_age_ms`.
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If the camera is connected but has not captured any frames yet.
        """
        warnings.warn(
            f"{self.__class__.__name__}.read_latest() is not implemented. "
            "Please override read_latest(); it will be required in future releases.",
            FutureWarning,
            stacklevel=2,
        )
        return self.async_read()

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the camera and release resources."""


def make_cameras_from_configs(camera_configs: dict[str, CameraConfig]) -> dict[str, Camera]:
    cameras: dict[str, Camera] = {}
    for key, cfg in camera_configs.items():
        if isinstance(cfg, OpenCVCameraConfig):
            cameras[key] = OpenCVCamera(cfg)
        elif cfg.camera_class is not None:
            cameras[key] = cfg.camera_class(cfg)
        else:
            raise ValueError(f"Error creating camera {key} with config {cfg}: no camera class for it")
    return cameras


def get_cv2_rotation(rotation: Cv2Rotation) -> int | None:
    if rotation == Cv2Rotation.ROTATE_90:
        return int(cv2.ROTATE_90_CLOCKWISE)
    elif rotation == Cv2Rotation.ROTATE_180:
        return int(cv2.ROTATE_180)
    elif rotation == Cv2Rotation.ROTATE_270:
        return int(cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        return None


# --- OpenCV (opencv/camera_opencv.py) ---


class OpenCVCamera(Camera):
    """
    A camera through OpenCV's VideoCapture: a device index or path (on the Pi, a /dev/v4l/by-path
    path), its settings applied at connect (FOURCC first, then size, then FPS), a background
    thread reading frames, and the latest one kept for read_latest() / async_read().

    Example:
        ```python
        camera = OpenCVCamera(OpenCVCameraConfig(index_or_path=0))
        camera.connect()
        color_image = camera.read()  # blocking
        async_image = camera.async_read()  # waits for a new frame with a timeout
        latest_image = camera.read_latest()  # no wait
        camera.disconnect()
        ```
    """

    def __init__(self, config: OpenCVCameraConfig):
        super().__init__(config)

        self.config = config
        self.index_or_path = config.index_or_path

        self.fps = config.fps
        self.color_mode = config.color_mode
        self.warmup_s = config.warmup_s

        self.videocapture: cv2.VideoCapture | None = None

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: NDArray[Any] | None = None
        self.latest_timestamp: float | None = None
        self.new_frame_event: Event = Event()

        self.rotation: int | None = get_cv2_rotation(config.rotation)
        self.backend: int = config.backend

        if self.height and self.width:
            self.capture_width, self.capture_height = self.width, self.height
            if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                self.capture_width, self.capture_height = self.height, self.width

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.index_or_path})"

    @property
    def is_connected(self) -> bool:
        """Checks if the camera is currently connected and opened."""
        return isinstance(self.videocapture, cv2.VideoCapture) and self.videocapture.isOpened()

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        """
        Opens the camera, applies its settings, starts the background read thread and (with
        warmup) waits until it has captured a frame.

        Some USB UVC cameras (especially right after boot, or when sharing a hub with
        another camera) briefly fail to open or to deliver frames while the driver/hardware
        is still settling, then work fine moments later. If `config.connect_retry_timeout_s`
        is set (> 0), transient failures are retried with a fixed delay
        (`config.connect_retry_interval_s`) until that time budget is exhausted, instead of
        failing on the first attempt. Defaults to 0 (no retry).

        Raises:
            DeviceAlreadyConnectedError: If the camera is already connected.
            ConnectionError: If the specified camera index/path is not found or fails to open,
                              even after exhausting any configured retries.
            RuntimeError: If the camera opens but fails to apply requested settings.
        """

        # Use 1 thread for OpenCV operations to avoid potential conflicts or
        # blocking in multi-threaded applications, especially during data collection.
        cv2.setNumThreads(1)

        deadline = time.time() + self.config.connect_retry_timeout_s
        attempt = 0
        while True:
            attempt += 1
            try:
                self._connect_once(warmup)
                return
            except Exception as e:
                self._release_after_failed_connect()
                if time.time() >= deadline:
                    if attempt > 1:
                        raise ConnectionError(
                            f"{self} failed to connect after {attempt} attempts over "
                            f"~{self.config.connect_retry_timeout_s:.0f}s (last error: {e})"
                        ) from e
                    raise
                logger.warning(
                    f"{self} connect attempt {attempt} failed ({e}); "
                    f"retrying in {self.config.connect_retry_interval_s:.1f}s..."
                )
                time.sleep(self.config.connect_retry_interval_s)

    def _connect_once(self, warmup: bool) -> None:
        """Single connect attempt: open, configure, start read thread, and optionally warm up."""
        self.videocapture = cv2.VideoCapture(self.index_or_path, self.backend)

        if not self.videocapture.isOpened():
            self.videocapture.release()
            self.videocapture = None
            raise ConnectionError(f"Failed to open {self}.Run `tools/find_cameras.py` to find available cameras.")

        self._configure_capture_settings()
        self._start_read_thread()

        if warmup and self.warmup_s > 0:
            start_time = time.time()
            while time.time() - start_time < self.warmup_s:
                self.async_read(timeout_ms=self.warmup_s * 1000)
                time.sleep(0.1)
            with self.frame_lock:
                if self.latest_frame is None:
                    raise ConnectionError(f"{self} failed to capture frames during warmup.")

        logger.info(f"{self} connected.")

    def _release_after_failed_connect(self) -> None:
        """Tears down any partial state (read thread, capture handle) left by a failed connect attempt."""
        self._stop_read_thread()
        if self.videocapture is not None:
            self.videocapture.release()
            self.videocapture = None

    @check_if_not_connected
    def _configure_capture_settings(self) -> None:
        """
        Applies the configured FOURCC, width/height and FPS, in that order (FOURCC first, as it
        can affect the available FPS and resolution options), and checks the camera took them.
        Unset size or FPS: the camera's defaults are read instead.

        Raises:
            RuntimeError: If the camera fails to set the size or FPS (a FOURCC it refuses is only
                          logged).
            DeviceNotConnectedError: If the camera is not connected.
        """

        if self.config.fourcc is not None:
            self._validate_fourcc()
        if self.videocapture is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")

        default_width = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        default_height = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        if self.width is None or self.height is None:
            self.width, self.height = default_width, default_height
            self.capture_width, self.capture_height = default_width, default_height
            if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                self.width, self.height = default_height, default_width
                self.capture_width, self.capture_height = default_width, default_height
        else:
            self._validate_width_and_height()

        if self.fps is None:
            self.fps = self.videocapture.get(cv2.CAP_PROP_FPS)
        else:
            self._validate_fps()

    def _validate_fps(self) -> None:
        """Validates and sets the camera's frames per second (FPS)."""

        if self.videocapture is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")

        if self.fps is None:
            raise ValueError(f"{self} FPS is not set")

        success = self.videocapture.set(cv2.CAP_PROP_FPS, float(self.fps))
        actual_fps = self.videocapture.get(cv2.CAP_PROP_FPS)
        # Use math.isclose for robust float comparison
        if not success or not math.isclose(self.fps, actual_fps, rel_tol=1e-3):
            raise RuntimeError(f"{self} failed to set fps={self.fps} ({actual_fps=}).")

    def _validate_fourcc(self) -> None:
        """Validates and sets the camera's FOURCC code."""

        fourcc_code = cv2.VideoWriter_fourcc(*self.config.fourcc)

        if self.videocapture is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")

        success = self.videocapture.set(cv2.CAP_PROP_FOURCC, fourcc_code)
        actual_fourcc_code = self.videocapture.get(cv2.CAP_PROP_FOURCC)

        # Convert actual FOURCC code back to string for comparison
        actual_fourcc_code_int = int(actual_fourcc_code)
        actual_fourcc = "".join([chr((actual_fourcc_code_int >> 8 * i) & 0xFF) for i in range(4)])

        if not success or actual_fourcc != self.config.fourcc:
            logger.warning(
                f"{self} failed to set fourcc={self.config.fourcc} (actual={actual_fourcc}, success={success}). "
                f"Continuing with default format."
            )

    def _validate_width_and_height(self) -> None:
        """Validates and sets the camera's frame capture width and height."""

        if self.videocapture is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")

        if self.capture_width is None or self.capture_height is None:
            raise ValueError(f"{self} capture_width or capture_height is not set")

        width_success = self.videocapture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.capture_width))
        height_success = self.videocapture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.capture_height))

        actual_width = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        if not width_success or self.capture_width != actual_width:
            raise RuntimeError(
                f"{self} failed to set capture_width={self.capture_width} ({actual_width=}, {width_success=})."
            )

        actual_height = int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not height_success or self.capture_height != actual_height:
            raise RuntimeError(
                f"{self} failed to set capture_height={self.capture_height} ({actual_height=}, {height_success=})."
            )

    def _read_from_hardware(self) -> NDArray[Any]:
        if self.videocapture is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")

        ret, frame = self.videocapture.read()

        if not ret:
            raise RuntimeError(f"{self} read failed (status={ret}).")

        return frame

    @check_if_not_connected
    def read(self, color_mode: ColorMode | None = None) -> NDArray[Any]:
        """
        Reads a single frame synchronously: waits (up to 10 s) for the read thread's next frame.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If the read thread isn't running.
            TimeoutError: If no frame comes.
        """

        start_time = time.perf_counter()

        if color_mode is not None:
            logger.warning(
                f"{self} read() color_mode parameter is deprecated and will be removed in future versions."
            )

        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        self.new_frame_event.clear()
        frame = self.async_read(timeout_ms=10000)

        read_duration_ms = (time.perf_counter() - start_time) * 1e3
        logger.debug(f"{self} read took: {read_duration_ms:.1f}ms")

        return frame

    def _postprocess_image(self, image: NDArray[Any]) -> NDArray[Any]:
        """
        Applies color conversion, dimension validation, and rotation to a raw (BGR) frame.

        Raises:
            ValueError: If the requested `color_mode` is invalid.
            RuntimeError: If the raw frame dimensions do not match the configured
                          `width` and `height`.
        """

        if self.color_mode not in (ColorMode.RGB, ColorMode.BGR):
            raise ValueError(
                f"Invalid color mode '{self.color_mode}'. Expected {ColorMode.RGB} or {ColorMode.BGR}."
            )

        h, w, c = image.shape

        if h != self.capture_height or w != self.capture_width:
            raise RuntimeError(
                f"{self} frame width={w} or height={h} do not match configured width={self.capture_width} or height={self.capture_height}."
            )

        if c != 3:
            raise RuntimeError(f"{self} frame channels={c} do not match expected 3 channels (RGB/BGR).")

        processed_image = image
        if self.color_mode == ColorMode.RGB:
            processed_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.rotation in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]:
            processed_image = cv2.rotate(processed_image, self.rotation)

        return processed_image

    def _read_loop(self) -> None:
        """
        The background thread: reads a frame, keeps it with its time (under the lock), sets
        new_frame_event. Stops on DeviceNotConnectedError; logs other errors and goes on, up to
        11 in a row, then raises.
        """
        # Capture a local reference so that _stop_read_thread setting
        # self.stop_event = None cannot cause an AttributeError here.
        stop_event = self.stop_event
        if stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")

        failure_count = 0
        while not stop_event.is_set():
            try:
                raw_frame = self._read_from_hardware()
                processed_frame = self._postprocess_image(raw_frame)
                capture_time = time.perf_counter()

                with self.frame_lock:
                    self.latest_frame = processed_frame
                    self.latest_timestamp = capture_time
                self.new_frame_event.set()
                failure_count = 0

            except DeviceNotConnectedError:
                break
            except Exception as e:
                if failure_count <= 10:
                    failure_count += 1
                    logger.warning(f"Error reading frame in background thread for {self}: {e}")
                else:
                    raise RuntimeError(f"{self} exceeded maximum consecutive read failures.") from e

    def _start_read_thread(self) -> None:
        """Starts or restarts the background read thread if it's not running."""
        self._stop_read_thread()

        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, args=(), name=f"{self}_read_loop")
        self.thread.daemon = True
        self.thread.start()
        time.sleep(0.1)

    def _stop_read_thread(self) -> None:
        """Signals the background read thread to stop and waits for it to join."""
        if self.stop_event is not None:
            self.stop_event.set()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        self.thread = None
        self.stop_event = None

        with self.frame_lock:
            self.latest_frame = None
            self.latest_timestamp = None
            self.new_frame_event.clear()

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        """
        The latest frame from the read thread, waiting up to timeout_ms for one not yet consumed.

        Raises:
            DeviceNotConnectedError: If the camera is not connected.
            TimeoutError: If no frame becomes available within the specified timeout.
            RuntimeError: If the read thread isn't running.
        """

        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            raise TimeoutError(
                f"Timed out waiting for frame from camera {self} after {timeout_ms} ms. "
                f"Read thread alive: {self.thread.is_alive()}."
            )

        with self.frame_lock:
            frame = self.latest_frame
            self.new_frame_event.clear()

        if frame is None:
            raise RuntimeError(f"Internal error: Event set but no frame available for {self}.")

        return frame

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 500) -> NDArray[Any]:
        """The most recent frame, now (no wait).

        Raises:
            TimeoutError: If the latest frame is older than `max_age_ms`.
            DeviceNotConnectedError: If the camera is not connected.
            RuntimeError: If the camera is connected but has not captured any frames yet.
        """

        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")

        with self.frame_lock:
            frame = self.latest_frame
            timestamp = self.latest_timestamp

        if frame is None or timestamp is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")

        age_ms = (time.perf_counter() - timestamp) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(
                f"{self} latest frame is too old: {age_ms:.1f} ms (max allowed: {max_age_ms} ms)."
            )

        return frame

    def disconnect(self) -> None:
        """
        Stops the background read thread (if running) and releases the VideoCapture.

        Raises:
            DeviceNotConnectedError: If the camera is already disconnected.
        """
        if not self.is_connected and self.thread is None:
            raise DeviceNotConnectedError(f"{self} not connected.")

        if self.thread is not None:
            self._stop_read_thread()

        if self.videocapture is not None:
            self.videocapture.release()
            self.videocapture = None

        with self.frame_lock:
            self.latest_frame = None
            self.latest_timestamp = None
            self.new_frame_event.clear()

        logger.info(f"{self} disconnected.")
