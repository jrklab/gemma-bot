"""The simulated SO-101's physics: one MuJoCo world, stepped in real time on its own thread,
shared by the motor bus (bus.py) and the camera (camera.py) behind one lock.

Each joint is the model's position actuator, standing in for an STS3215 at LeRobot's P = 16
(TheRobotStudio's fit: kp 998.22, kv 2.731, +/-2.94 N m), its gain scaled to the desk's servos
(STIFFNESS). What the servo's registers change is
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
BASE_JOINTS = ("base_x", "base_y", "base_yaw")  # LeKiwi's chassis (model.py), its turn centre on the floor
P_REFERENCE = 16  # the servo P the model's gains stand for (LeRobot's SO-101 default)
# The servos' stiffness as a share of the model's fit (kp 998 N m/rad at P 16, far stiffer than the
# desk's servos): fitted to the desk's probe shortfalls (run 20261117T162352: 7.4 V, P 24 on the
# lift and elbow, I = 0) by tools/sim_servo_fit.py, Nov 17: RMS 1.1 mm over its five poses (x y z).
# The joints' friction left the model's: 0.05-0.2 N m changed the fit by under 0.05 mm. Not
# reproduced: the desk's extra shortfall arriving from below (6.3 mm z against 1.8 from above).
STIFFNESS = 0.013
MAX_CATCH_UP_S = 0.1  # a stall longer than this is dropped, not raced through
STEP_PERIOD_S = 0.002  # the physics thread wakes this often (the model's timestep)


class SimWorld:
    def __init__(self, calib_path: Path, start: dict[str, float] | None = None,
                 stiffness: float = STIFFNESS, friction_nm: float | None = None, objects: list[dict] | None = None):
        """start: joint angles (rad) by joint name, the arm placed there at rest. stiffness: the
        servos' position gain as a share of the model's (STIFFNESS); friction_nm: each joint's friction
        (N m; None: the model's 0.052). objects: the scene's ({kind, name, x, y, yaw_deg, ...},
        model.object_xml), each placed where it says."""
        self.objects = [dict(o) for o in objects or []]
        self.m = mujoco.MjModel.from_xml_string(model.world_xml(calib_path, objects=self.objects))
        if friction_nm is not None:
            for name in JOINTS:
                self.m.dof_frictionloss[self.m.jnt_dofadr[self.m.joint(name).id]] = friction_nm
        self.d = mujoco.MjData(self.m)
        self.lock = threading.RLock()
        self._act = {name: self.m.actuator(name).id for name in JOINTS}
        self._qpos = {name: self.m.jnt_qposadr[self.m.joint(name).id] for name in JOINTS}
        self._dof = {name: self.m.jnt_dofadr[self.m.joint(name).id] for name in JOINTS}
        self._kp0 = {n: stiffness * float(self.m.actuator_gainprm[a, 0]) for n, a in self._act.items()}
        # The damping with it: the model's kv/kp, its response time, kept (unscaled, the softened
        # servo was overdamped, ~14 deg behind the executor's trajectories).
        self._kv0 = {n: stiffness * float(-self.m.actuator_biasprm[a, 2]) for n, a in self._act.items()}
        self._force0 = {n: self.m.actuator_forcerange[a].copy() for n, a in self._act.items()}
        self._torque = dict.fromkeys(JOINTS, False)
        self._p = dict.fromkeys(JOINTS, P_REFERENCE)
        self._limit = dict.fromkeys(JOINTS, 1000)
        for name, q in (start or {}).items():
            self.d.qpos[self._qpos[name]] = q
        for name in JOINTS:
            self.d.ctrl[self._act[name]] = self.d.qpos[self._qpos[name]]
            self._apply(name)
        for o in self.objects:
            self.place(o["name"], o.get("x", 0.2), o.get("y", 0.0), o.get("yaw_deg", 0.0))
        mujoco.mj_forward(self.m, self.d)
        # A base (LeKiwi's chassis: model.py): its joints and actuators, and the body-frame
        # velocity it's told to move at (vx, vy m/s; w rad/s), held until told otherwise.
        self.has_base = self.m.njnt > 0 and "base_x" in [self.m.joint(i).name for i in range(self.m.njnt)]
        self._base_cmd = np.zeros(3)
        if self.has_base:
            self._base_q = [self.m.jnt_qposadr[self.m.joint(j).id] for j in BASE_JOINTS]
            self._base_v = [self.m.jnt_dofadr[self.m.joint(j).id] for j in BASE_JOINTS]
            self._base_a = [self.m.actuator(j).id for j in BASE_JOINTS]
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
                    self._drive_base()
                    mujoco.mj_step(self.m, self.d, nstep=n)
            time.sleep(STEP_PERIOD_S)

    def step(self, seconds: float) -> None:
        """Advance by hand (tests, no thread)."""
        with self.lock:
            for _ in range(max(1, int(round(seconds / self.m.opt.timestep)))):
                self._drive_base()
                mujoco.mj_step(self.m, self.d)

    # --- the base ---

    def _drive_base(self) -> None:
        """The body-frame command as the joints' world-frame velocities at the present heading."""
        if not self.has_base:
            return
        th = self.d.qpos[self._base_q[2]]
        vx, vy, w = self._base_cmd
        c, s_ = np.cos(th), np.sin(th)
        for a, v in zip(self._base_a, (c * vx - s_ * vy, s_ * vx + c * vy, w), strict=True):
            self.d.ctrl[a] = v

    def set_base_velocity(self, vx: float, vy: float, w: float) -> None:
        """Move the base at this body-frame velocity (m/s, m/s, rad/s) until told otherwise."""
        with self.lock:
            self._base_cmd = np.array([vx, vy, w], float)

    def base_velocity(self) -> np.ndarray:
        """The base's true velocity in its own frame (m/s, m/s, rad/s)."""
        with self.lock:
            if not self.has_base:
                return np.zeros(3)
            th = self.d.qpos[self._base_q[2]]
            wx, wy, w = (self.d.qvel[i] for i in self._base_v)
            c, s_ = np.cos(th), np.sin(th)
            return np.array([c * wx + s_ * wy, -s_ * wx + c * wy, w])

    def base_pose(self) -> np.ndarray:
        """Where the base is: its turn centre (x, y m) and heading (rad) in the room."""
        with self.lock:
            return np.array([self.d.qpos[i] for i in self._base_q]) if self.has_base else np.zeros(3)

    def set_base_pose(self, x: float, y: float, heading: float) -> None:
        """The base put down there (sim-only: a scene's start), still."""
        with self.lock:
            for i, v in zip(self._base_q, (x, y, heading), strict=True):
                self.d.qpos[i] = v
            for i in self._base_v:
                self.d.qvel[i] = 0.0
            self._base_cmd = np.zeros(3)
            mujoco.mj_forward(self.m, self.d)

    # --- the scene ---

    def place(self, name: str, x: float, y: float, yaw_deg: float = 0.0) -> None:
        """A scene object set down at (x, y) on the table (arm base frame), turned yaw_deg, still."""
        with self.lock:
            j = self.m.joint(model.body_name(name))
            adr, dof = self.m.jnt_qposadr[j.id], self.m.jnt_dofadr[j.id]
            obj = next(o for o in self.objects if o["name"] == name)
            z = 0.0005 + model.rest_z(obj)  # convention: 0.5 mm up, dropped
            yaw = np.radians(yaw_deg)
            self.d.qpos[adr:adr + 7] = [x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            self.d.qvel[dof:dof + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)

    def truth(self) -> dict[str, dict]:
        """Every scene object's pose: position (m, arm base frame) and its yaw (deg)."""
        out = {}
        with self.lock:
            for o in self.objects:
                b = self.m.body(model.body_name(o["name"])).id
                q = self.d.xquat[b]
                yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
                out[o["name"]] = {"kind": o["kind"], "xyz": [round(float(v), 4) for v in self.d.xpos[b]], "yaw_deg": round(float(yaw), 1)}
        return out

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
