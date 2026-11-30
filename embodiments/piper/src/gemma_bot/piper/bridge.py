"""The PiPER's bridge: what the shared executor (gemma_bot.executor.server) asks of a RobotBridge, for an
arm behind io.PiperIO and cameras behind io.CameraSource. Its control loop reads the arm, runs
the auto mode's AutoController (the same validation, trajectories, floor guard, contact stop and
gripper hold as LeKiwi's) on the readings in degrees, and sends the targets.

Only auto mode drives the arm here: no gamepad, VR, recording or playback (those routes answer
that this robot has none). Out of auto mode, and after any abort, the arm holds its targets.
Nothing here ever disables the motors: a disabled PiPER drops a raised arm.

Read-only (read_only=True, piper-server --read-only): the motors are never enabled and no target
is sent (piper_sdk's ConnectPort still sends its start-up queries: firmware, limits); the arm's state and the camera's frames are served, and auto mode is refused, so every
command answers "not in auto mode". The real arm's first runs: the brain's looks and the page
against the real feedback, before any motion (the owner's rule: confirm each new kind of motion).

Zero offsets: joints read `offset` degrees short of their true angle get it added to every
reading and taken off every command (dual-piper-teleop: J5 +2.72, its board calibration, Oct 23).
"""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from gemma_bot.executor.auto_control import AutoController
from gemma_bot.models.arm_models import PIPER
from gemma_bot.models.joint_angles import DegreeAngles
from gemma_bot.piper.io import JOINTS, CameraSource, Frame, PiperIO

logger = logging.getLogger(__name__)

LOOP_HZ = 50.0  # convention: the auto mode's tick (LeKiwi's is 30); the IO repeats the target at its own rate
JPEG_QUALITY = 90  # convention: as LeKiwi's frames
GRIPPER_MAX_MM = PIPER.gripper_max  # the Pika's opening at the arm's full GripperCtrl range
# The gripper is "stalled" (closed on something) when it pushes with this share of its force
# limit while lagging its target (AutoController's GRIPPER_STALL_LAG_DEG, here mm): the close stops
# there and holds a squeeze past it. In the sim a free close pushes ~0.13 (its servo 2 mm behind),
# and closed on the 2x4 brick 0.41 (at 0.5 the brain read a held brick as missed, run
# 20261119T084600-skills-pick). The real Pika's effort feedback isn't measured yet: re-measure.
GRIP_STALL_EFFORT = 0.25
NO_RECORDING = {"recording": False, "task": "", "elapsed_s": 0.0, "frame_count": 0, "episodes": [],
                "upload_status": "idle", "upload_message": "", "playing": False}


def wire(name: str) -> str:
    """A model joint (j1) by its name on the wire (arm_j1)."""
    return f"arm_{name}"


class PiperBridge:
    def __init__(self, arm: PiperIO, cameras: dict[str, CameraSource] | None = None,
                 offsets_deg: dict[str, float] | None = None, read_only: bool = False):
        self.arm = arm
        self.read_only = read_only
        self.cameras = dict(cameras or {})
        self.offsets = {wire(j): float((offsets_deg or {}).get(j, 0.0)) for j in JOINTS}
        limits = PIPER.limits_deg()
        limits[PIPER.gripper] = (0.0, GRIPPER_MAX_MM)
        self._angles = DegreeAngles(limits, PIPER.gripper)
        self._auto = AutoController(lambda: self._angles)
        self._lock = threading.Lock()
        self._mode = "gamepad"  # LeKiwi's name for "not auto": here the arm only holds
        self._targets: dict[str, float] = {}
        self._state: dict[str, dict] = {}
        self._fault: str | None = None
        self._jpeg: dict[str, tuple[float, bytes]] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.after_camera_reconnect = None  # the server sets it where cameras have controls

    # --- the loop ---

    def _measure(self) -> dict[str, dict]:
        r = self.arm.read()
        state = {wire(j): {"pos": r.joints_deg[j] + self.offsets[wire(j)], "load": 0.0, "speed": 0.0, "severity": 0.0}
                 for j in JOINTS}
        effort = float(r.gripper_effort)
        state[PIPER.gripper] = {"pos": r.gripper_mm, "load": effort, "speed": 0.0,
                                "severity": effort if effort >= GRIP_STALL_EFFORT else 0.0}
        with self._lock:
            self._fault = r.fault
        return state

    def _send(self, targets: dict[str, float]) -> None:
        self.arm.send({j: targets[wire(j)] - self.offsets[wire(j)] for j in JOINTS}, targets[PIPER.gripper])

    def start(self) -> None:
        state = self._measure()
        self._targets = {j: s["pos"] for j, s in state.items()}
        with self._lock:
            self._state = state
        if not self.read_only:
            self._send(self._targets)
            self.arm.enable()
        self._auto.sync_targets(self._targets)
        self._thread = threading.Thread(target=self._run, name="piper_bridge", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / LOOP_HZ
        while not self._stop.is_set():
            t = time.monotonic()
            try:
                state = self._measure()
                with self._lock:
                    self._state = state
                    mode = self._mode
                if mode == "auto":
                    self._auto.step(t, self._targets, state, {})
                else:
                    self._auto.sync_targets(self._targets)
                if not self.read_only:
                    self._send(self._targets)
            except Exception:
                logger.exception("piper bridge tick failed")
            self._stop.wait(max(0.0, period - (time.monotonic() - t)))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.arm.close()
        for cam in self.cameras.values():
            cam.close()

    # --- what the server asks ---

    @property
    def auto(self) -> AutoController:
        return self._auto

    def joint_angles(self) -> DegreeAngles:
        return self._angles

    def get_control_mode(self) -> str:
        with self._lock:
            return self._mode

    def set_control_mode(self, mode: str) -> None:
        if mode == "auto" and self.read_only:
            raise ValueError("read-only: this executor was started with --read-only (motors off, nothing sent)")
        with self._lock:
            if mode == self._mode:
                return
            self._mode = mode
        if mode != "auto":
            self._auto.abort(f"mode changed to {mode}")

    def get_joint_state(self) -> dict[str, dict]:
        with self._lock:
            return {j: dict(s) for j, s in self._state.items()}

    def get_arm_calibration(self) -> dict[str, dict]:
        return {}  # degrees already: the arm's own zeros (plus self.offsets)

    def arm_calibration_state(self) -> str:
        return "calibrated"

    def write_arm_calibration(self, joints: dict, save: bool, relax_s: float = 0.0) -> dict:
        raise ValueError("the PiPER keeps its own joint zeros (piper_sdk JointConfig); nothing to write here")

    def health(self) -> dict:
        with self._lock:
            fault = self._fault
        return {"bus_ok": fault is None, "bus_error_age_s": None, "fault": fault, "read_only": self.read_only}

    def emergency_stop(self) -> None:
        """Stop the command and hold where the arm is (never cut the motors: a raised arm falls)."""
        self._auto.abort("emergency stop")
        if self.read_only:
            return  # nothing was ever sent
        state = self._measure()
        self._targets.update({j: s["pos"] for j, s in state.items() if j != PIPER.gripper})

    def reset_arm(self) -> None:
        self._auto.abort("reset requested")

    # --- frames ---

    def _frame(self, cam_name: str) -> Frame | None:
        cam = self.cameras.get(cam_name)
        return None if cam is None else cam.latest()

    def get_jpeg_frame(self, cam_name: str) -> bytes | None:
        f = self._frame(cam_name)
        return None if f is None else self._encode(cam_name, f)

    def _encode(self, cam_name: str, f: Frame) -> bytes:
        with self._lock:
            cached = self._jpeg.get(cam_name)
        if cached is not None and cached[0] == f.t:
            return cached[1]
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        jpeg = buf.tobytes() if ok else b""
        with self._lock:
            self._jpeg[cam_name] = (f.t, jpeg)
        return jpeg

    def _frame_after(self, cam_name: str, after: float, timeout_s: float) -> Frame | None:
        deadline = time.monotonic() + timeout_s
        while True:
            f = self._frame(cam_name)
            if f is not None and f.t > after:
                return f
            if time.monotonic() > deadline:
                return None
            time.sleep(0.01)

    def get_jpeg_frame_after(self, cam_name: str, after: float, timeout_s: float = 1.0) -> tuple[bytes, float] | None:
        f = self._frame_after(cam_name, after, timeout_s)
        return None if f is None else (self._encode(cam_name, f), f.t)

    def get_depth_png_after(self, cam_name: str, after: float, timeout_s: float = 1.0) -> tuple[bytes, float] | None:
        f = self._frame_after(cam_name, after, timeout_s)
        if f is None or f.depth_mm is None:
            return None
        ok, buf = cv2.imencode(".png", np.asarray(f.depth_mm, np.uint16))
        return (buf.tobytes(), f.t) if ok else None

    # --- what this robot doesn't have (the page's teleop and recording) ---

    def get_recording_status(self) -> dict:
        return dict(NO_RECORDING)

    def _ignore(self, *args, **kwargs) -> None:
        """The page's teleop messages (sent at its 30 Hz whether used or not): no teleop here."""

    def _none(self, *args, **kwargs):
        raise ValueError("the PiPER's executor drives the arm from the brain only (auto mode)")

    update_base = update_jog = update_vr_pose = set_arm_absolute = _ignore
    start_recording = stop_recording = discard_recording = delete_episode = upload_to_hub = _none
    start_playback = stop_playback = _none
