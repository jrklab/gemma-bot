"""The PiPER arm and its wrist camera as the bridge (bridge.py) sees them: two small interfaces,
filled by the real hardware (SdkPiperIO, here; the D405 later) or by the simulation
(gemma_bot.so101_sim.piper_world), so the executor above them is the same code on both.

Units at this interface: joints in the arm's own degrees (piper_sdk's, before any zero offset
of ours), the gripper's opening in mm on the Pika's own scale (0 closed, about 78 open).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")


@dataclass
class Reading:
    joints_deg: dict[str, float]  # by JOINTS
    gripper_mm: float
    gripper_effort: float  # 0..1 of the gripper's force limit: what it pushes on
    ok: bool = True
    fault: str | None = None  # the arm's own error, stale feedback, a failed send
    t: float = field(default_factory=time.time)


@dataclass
class Frame:
    rgb: np.ndarray  # HxWx3 uint8, RGB
    depth_mm: np.ndarray | None  # HxW uint16, aligned to rgb, 0 where unknown
    t: float  # wall clock at capture


class PiperIO(Protocol):
    def enable(self) -> None:
        """Motors on, holding where they are. Never the reverse here: disabling drops a raised arm."""

    def read(self) -> Reading: ...

    def send(self, joints_deg: dict[str, float], gripper_mm: float) -> None:
        """The latest target: the IO keeps sending it (the arm wants its commands repeated)."""

    def close(self) -> None:
        """Stop sending. The arm holds its last position, motors on (Cereb's measurement: over a
        minute, S-V1.7-3)."""


class CameraSource(Protocol):
    def latest(self) -> Frame | None: ...

    def close(self) -> None: ...


# --- the real arm, through piper_sdk (dual-piper-teleop robots/piper.py's use of it) ---

MDEG = 1000.0  # piper_sdk's joint unit: 0.001 deg
UM = 1000.0  # its gripper unit: 0.001 mm
# The Pika on the arm's CAN: the 0-70 mm GripperCtrl range opens it 0-78 mm (dual-piper-teleop
# bench-results.md 5.3: 40/70/20 mm commanded read 39.2/77.8/17.7 on the Pika, the arm's own
# feedback 39.0/68.9/20.1). Commands and feedback on the CAN scale, this interface on the Pika's.
CAN_PER_PIKA_MM = 0.9
LEADER_MODE = 0x06  # ctrl_mode of an arm set up as a teaching arm: no follower feedback
SEND_HZ = 200.0  # piper_sdk's demos and dual-piper-teleop: MotionCtrl_2 + JointCtrl + GripperCtrl each cycle
FEEDBACK_TIMEOUT_S = 0.1
ENABLE_TIMEOUT_S = 3.0
GRIPPER_EFFORT = 1000  # GripperCtrl's effort, 0.001 N m: dual-piper-teleop's default (configs)
GRIPPER_EFFORT_FULL_NM = 1.0  # its feedback's scale for `gripper_effort` 1.0 (that effort)


class SdkPiperIO:
    """The real arm: piper_sdk's C_PiperInterface_V2 on a SocketCAN interface (candleLight, or a
    Cereb board through slcand). Not run on the arm yet: the first motion is the owner's call,
    J6 alone as in Cereb's test (docs/roadmap.md)."""

    def __init__(self, can_name: str, speed_pct: int = 20):
        from piper_sdk import C_PiperInterface_V2

        self.speed_pct = int(speed_pct)  # MotionCtrl_2's speed: dual-piper-teleop's 20
        self.p = C_PiperInterface_V2(can_name)
        self.p.ConnectPort()
        deadline = time.monotonic() + 1.0
        self.firmware = None
        while time.monotonic() < deadline:
            fw = self.p.GetPiperFirmwareVersion()
            if isinstance(fw, str) and fw.startswith("S-V"):
                self.firmware = fw
                break
            time.sleep(0.05)
        if int(self.p.GetArmStatus().arm_status.ctrl_mode) == LEADER_MODE:
            raise RuntimeError(f"the arm on {can_name} is in leader (teaching) mode: no joint feedback; "
                               "switch it to follower first (MasterSlaveConfig(0xFC, 0, 0, 0))")
        self._lock = threading.Lock()
        self._target: tuple[list[int], int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.send_errors = 0

    def enable(self) -> None:
        r = self.read()
        if not r.ok:
            raise RuntimeError(f"no fresh feedback from the arm ({r.fault}): not enabling")
        self.send(r.joints_deg, r.gripper_mm)  # hold where it is
        deadline = time.monotonic() + ENABLE_TIMEOUT_S
        while not self.p.EnablePiper():
            if time.monotonic() > deadline:
                raise RuntimeError(f"the motors didn't report enabled in {ENABLE_TIMEOUT_S} s")
            time.sleep(0.01)
        self._thread = threading.Thread(target=self._sender, name="piper_sender", daemon=True)
        self._thread.start()

    def read(self) -> Reading:
        j, g, s = self.p.GetArmJointMsgs(), self.p.GetArmGripperMsgs(), self.p.GetArmStatus()
        now = time.time()
        fresh = j.time_stamp > 0 and now - j.time_stamp <= FEEDBACK_TIMEOUT_S
        js = j.joint_state
        q = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
        status = int(s.arm_status.arm_status)
        fault = None if fresh else "stale joint feedback"
        if status != 0:
            fault = f"arm_status 0x{status:02X}"
        if self.send_errors:
            fault = fault or f"{self.send_errors} failed sends"
        return Reading({n: v / MDEG for n, v in zip(JOINTS, q, strict=True)},
                       g.gripper_state.grippers_angle / UM / CAN_PER_PIKA_MM,
                       min(1.0, abs(g.gripper_state.grippers_effort) / 1000.0 / GRIPPER_EFFORT_FULL_NM),
                       ok=fault is None, fault=fault, t=now)

    def send(self, joints_deg: dict[str, float], gripper_mm: float) -> None:
        with self._lock:
            self._target = ([round(joints_deg[n] * MDEG) for n in JOINTS], round(max(0.0, gripper_mm) * CAN_PER_PIKA_MM * UM))

    def _sender(self) -> None:
        period, nxt = 1.0 / SEND_HZ, time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                target = self._target
            if target is not None:
                try:
                    self.p.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)
                    self.p.JointCtrl(*target[0])
                    self.p.GripperCtrl(target[1], GRIPPER_EFFORT, 0x01, 0x00)
                except Exception as e:  # the next read reports it
                    self.send_errors += 1
                    logger.error("piper send failed: %s", e)
            nxt += period
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.monotonic()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
