"""The simulated SO-101's physics: one MuJoCo world, stepped in real time on its own thread,
shared by the motor bus (bus.py) and the camera (camera.py) behind one lock.

Each joint is the model's position actuator, standing in for an STS3215 at LeRobot's P = 16
(TheRobotStudio's fit: kp 998.22, kv 2.731, +/-2.94 N m). What the servo's registers change is
applied here: the torque on or off (off: no force, the joint hangs), the position gain scaled by
P_Coefficient / 16, the force limit by Torque_Limit / 1000.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from gemma_bot.so101_sim import model

logger = logging.getLogger(__name__)

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
P_REFERENCE = 16  # the servo P the model's gains stand for (LeRobot's SO-101 default)
MAX_CATCH_UP_S = 0.1  # a stall longer than this is dropped, not raced through
STEP_PERIOD_S = 0.002  # the physics thread wakes this often (the model's timestep)


class SimWorld:
    def __init__(self, calib_path: Path, start: dict[str, float] | None = None):
        """start: joint angles (rad) by joint name, the arm placed there at rest."""
        self.m = mujoco.MjModel.from_xml_string(model.world_xml(calib_path))
        self.d = mujoco.MjData(self.m)
        self.lock = threading.RLock()
        self._act = {name: self.m.actuator(name).id for name in JOINTS}
        self._qpos = {name: self.m.jnt_qposadr[self.m.joint(name).id] for name in JOINTS}
        self._dof = {name: self.m.jnt_dofadr[self.m.joint(name).id] for name in JOINTS}
        self._kp0 = {n: float(self.m.actuator_gainprm[a, 0]) for n, a in self._act.items()}
        self._kv0 = {n: float(-self.m.actuator_biasprm[a, 2]) for n, a in self._act.items()}
        self._force0 = {n: self.m.actuator_forcerange[a].copy() for n, a in self._act.items()}
        self._torque = dict.fromkeys(JOINTS, False)
        self._p = dict.fromkeys(JOINTS, P_REFERENCE)
        self._limit = dict.fromkeys(JOINTS, 1000)
        for name, q in (start or {}).items():
            self.d.qpos[self._qpos[name]] = q
        for name in JOINTS:
            self.d.ctrl[self._act[name]] = self.d.qpos[self._qpos[name]]
            self._apply(name)
        mujoco.mj_forward(self.m, self.d)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- the thread ---

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="sim_physics", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self) -> None:
        """Keep the sim's clock with the wall clock: as many steps as the time passed."""
        t0, sim0 = time.monotonic(), self.d.time
        while not self._stop.is_set():
            behind = (time.monotonic() - t0) - (self.d.time - sim0)
            if behind > MAX_CATCH_UP_S:
                logger.warning("the simulation fell %.2f s behind the clock: dropped", behind)
                t0, sim0 = time.monotonic(), self.d.time
                behind = 0.0
            n = int(behind / self.m.opt.timestep)
            if n > 0:
                with self.lock:
                    mujoco.mj_step(self.m, self.d, nstep=n)
            time.sleep(STEP_PERIOD_S)

    def step(self, seconds: float) -> None:
        """Advance by hand (tests, no thread)."""
        with self.lock:
            mujoco.mj_step(self.m, self.d, nstep=max(1, int(round(seconds / self.m.opt.timestep))))

    # --- the servos ---

    def _apply(self, name: str) -> None:
        a = self._act[name]
        on = self._torque[name]
        kp = self._kp0[name] * self._p[name] / P_REFERENCE if on else 0.0
        kv = self._kv0[name] if on else 0.0
        self.m.actuator_gainprm[a, 0] = kp
        self.m.actuator_biasprm[a, 1:3] = (-kp, -kv)
        self.m.actuator_forcerange[a] = self._force0[name] * self._limit[name] / 1000

    def angle(self, name: str) -> float:
        with self.lock:
            return float(self.d.qpos[self._qpos[name]])

    def velocity(self, name: str) -> float:
        with self.lock:
            return float(self.d.qvel[self._dof[name]])

    def load(self, name: str) -> float:
        """The actuator's force as a share of its full force (-1..1)."""
        with self.lock:
            full = float(self._force0[name][1])
            return float(self.d.actuator_force[self._act[name]]) / full if full else 0.0

    def goal(self, name: str) -> float:
        with self.lock:
            return float(self.d.ctrl[self._act[name]])

    def set_goal(self, name: str, rad: float) -> None:
        with self.lock:
            lo, hi = self.m.actuator_ctrlrange[self._act[name]]
            self.d.ctrl[self._act[name]] = float(np.clip(rad, lo, hi))

    def set_torque(self, name: str, on: bool) -> None:
        with self.lock:
            if on and not self._torque[name]:
                self.d.ctrl[self._act[name]] = self.d.qpos[self._qpos[name]]  # holds where it is
            self._torque[name] = on
            self._apply(name)

    def set_p(self, name: str, p: int) -> None:
        with self.lock:
            self._p[name] = p
            self._apply(name)

    def set_torque_limit(self, name: str, limit: int) -> None:
        with self.lock:
            self._limit[name] = limit
            self._apply(name)
