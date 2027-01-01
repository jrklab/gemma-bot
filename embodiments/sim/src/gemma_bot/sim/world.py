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

from gemma_bot.sim import model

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
# The gripper's servo by its own measure: Present_Load per range unit of its error (the close
# drives it to 0 and stalls on the object, so the error is its position): 46.6 over 152 stalled
# grips in 40 runs of both robots (IQR 46.6-46.7, Nov 6-17, P 16). The arm's fit (STIFFNESS)
# gave it 74 (the desk) and 143 (LeKiwi): it squeezed a brick to full load, 1.5 deg further shut
# than the robot (9.1 against 10.6 units).
GRIPPER_LOAD_PER_UNIT = 46.6
# The arm joints' friction as a hard stop, not MuJoCo's soft default: at the default (solref 0.02,
# solimp 0.9-0.95) a joint held off its goal by friction creeps back to it, 0.5 N m's up/down
# split at LeKiwi's hover (2.0 against 8.6 mm in x) gone within 5 s; so the desk's fit saw friction
# change nothing. These hold it for 5 s within 0.1 mm (Nov 18).
FRICTION_SOLREF = (0.004, 1.0)  # convention: the stiffest at the 2 ms step (2 steps)
FRICTION_SOLIMP = (0.999, 0.9999, 0.0001, 0.5, 2.0)  # convention
STICK_RAD_S = 0.005  # convention: a joint slower than this is at rest (its breakaway friction holds it)
MAX_CATCH_UP_S = 0.1  # a stall longer than this is dropped, not raced through
STEP_PERIOD_S = 0.002  # the physics thread wakes this often (the model's timestep)
# A base told to move that goes under this share of its command for this long is blocked: what it
# touches is logged (the bowl run's base move timed out with no cause known, Nov 18).
BLOCKED_SHARE, BLOCKED_S = 0.3, 0.5  # convention


# The STS3215's full force in the model (TheRobotStudio's actuators' forcerange): what Present_Load's
# thousandths are of. The stock gripper's actuator has it; ParaFlex's caps lower (model.PARAFLEX_FORCE_NM).
SERVO_FULL_NM = 3.35


def gripper_gains(m) -> tuple[float, float]:
    """The gripper servo's (kp, kv) at P_REFERENCE: GRIPPER_LOAD_PER_UNIT thousandths of its full
    force per hundredth of its range (RANGE_0_100); its damping in the model's ratio to kp."""
    a, j = m.actuator("gripper").id, m.joint("gripper").id
    lo, hi = m.jnt_range[j]
    kp = GRIPPER_LOAD_PER_UNIT / 1000 * SERVO_FULL_NM / ((hi - lo) / 100)
    return kp, kp * float(-m.actuator_biasprm[a, 2]) / float(m.actuator_gainprm[a, 0])


class SimWorld:
    def __init__(self, calib_path: Path, start: dict[str, float] | None = None,
                 stiffness: float = STIFFNESS, friction_nm: float | None = None, objects: list[dict] | None = None,
                 breakaway_nm: float | None = None):
        """start: joint angles (rad) by joint name, the arm placed there at rest. stiffness: the
        servos' position gain as a share of the model's (STIFFNESS); friction_nm: each arm joint's
        friction (N m; None: the model's, soft), held as a dry friction (FRICTION_SOLREF), sliding;
        breakaway_nm: at rest (STICK_RAD_S), if more than that (None: the same). objects: the scene's ({kind, name, x, y, yaw_deg, ...},
        model.object_xml), each placed where it says."""
        self.objects = [dict(o) for o in objects or []]
        self.m = mujoco.MjModel.from_xml_string(model.world_xml(calib_path, objects=self.objects))
        self.lenses = model.lenses(calib_path)  # each camera's lens: its pinhole render and remap (camera.py)
        self.sensors: dict = {}  # each camera's camera.Sensor, where the robot has one (robot.py)
        if friction_nm is not None:
            for name in JOINTS[:5]:
                dof = self.m.jnt_dofadr[self.m.joint(name).id]
                self.m.dof_frictionloss[dof] = friction_nm
                self.m.dof_solref[dof], self.m.dof_solimp[dof] = FRICTION_SOLREF, FRICTION_SOLIMP
        self._stick = None  # (the arm's dofs, sliding, breakaway): switched each step (_step)
        if friction_nm is not None and breakaway_nm is not None and breakaway_nm != friction_nm:
            self._stick = (np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in JOINTS[:5]]), friction_nm, breakaway_nm)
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
        self._kp0["gripper"], self._kv0["gripper"] = gripper_gains(self.m)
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
        self._blocked_since: float | None = None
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
                    self._step(n)
                    self._watch_blocked()
            time.sleep(STEP_PERIOD_S)

    def _step(self, n: int) -> None:
        """n physics steps; with a breakaway friction, each joint's friction set for its speed."""
        if self._stick is None:
            mujoco.mj_step(self.m, self.d, nstep=n)
            return
        dofs, sliding, breakaway = self._stick
        for _ in range(n):
            self.m.dof_frictionloss[dofs] = np.where(np.abs(self.d.qvel[dofs]) < STICK_RAD_S, breakaway, sliding)
            mujoco.mj_step(self.m, self.d)

    def _watch_blocked(self) -> None:
        """Log, once per stall, what a base that doesn't follow its command is touching."""
        if not self.has_base or not np.any(self._base_cmd):
            self._blocked_since = None
            return
        cmd, v = self._base_cmd, self.base_velocity()
        if np.linalg.norm(v[:2]) + 0.1 * abs(v[2]) >= BLOCKED_SHARE * (np.linalg.norm(cmd[:2]) + 0.1 * abs(cmd[2])):  # convention: 10 cm per rad
            self._blocked_since = None
            return
        if self._blocked_since is None:
            self._blocked_since = self.d.time
        elif self.d.time - self._blocked_since > BLOCKED_S:
            logger.warning("the base is blocked: commanded %s, moving %s; touching %s", np.round(cmd, 3), np.round(v, 3),
                           self.robot_contacts() or "nothing")
            self._blocked_since = float("inf")  # once per stall

    def robot_contacts(self) -> list[str]:
        """The robot's contacts with anything not the robot ("its geom/body -> other body", the
        force's normal in N), the floor included."""
        root = self.m.body_rootid[self.m.body("base").id]  # the chassis, or the desk arm's base
        robot = {b for b in range(self.m.nbody) if self.m.body_rootid[b] == root}
        out = []
        f = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if (b1 in robot) == (b2 in robot):
                continue
            mine, other = (c.geom1, b2) if b1 in robot else (c.geom2, b1)
            mujoco.mj_contactForce(self.m, self.d, i, f)
            name = self.m.geom(mine).name or self.m.body(self.m.geom_bodyid[mine]).name
            out.append(f"{name} -> {self.m.body(other).name or 'world'} ({f[0]:.1f} N)")
        return out

    def step(self, seconds: float) -> None:
        """Advance by hand (tests, no thread)."""
        with self.lock:
            for _ in range(max(1, int(round(seconds / self.m.opt.timestep)))):
                self._drive_base()
                self._step(1)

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
            yaw, roll = np.radians(yaw_deg), np.radians(obj.get("roll_deg", 0.0))
            # turned yaw about the vertical, after roll about its own long (x) axis: q_yaw * q_roll
            cy, sy, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(roll / 2), np.sin(roll / 2)
            self.d.qpos[adr:adr + 7] = [x, y, z, cy * cr, cy * sr, sy * sr, sy * cr]
            self.d.qvel[dof:dof + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)

    def truth(self) -> dict[str, dict]:
        """Every scene object's pose: position (m, arm base frame), its yaw (deg) and its tilt (deg:
        its own up axis from the vertical; a brick on its side reads 90)."""
        out = {}
        with self.lock:
            for o in self.objects:
                b = self.m.body(model.body_name(o["name"])).id
                q = self.d.xquat[b]
                yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
                out[o["name"]] = {"kind": o["kind"], "xyz": [round(float(v), 4) for v in self.d.xpos[b]], "yaw_deg": round(float(yaw), 1),
                                   "tilt_deg": round(float(np.degrees(np.arccos(np.clip(self.d.xmat[b][8], -1, 1)))), 1)}
        return out

    def jaws(self) -> dict[str, list[float]]:
        """The gripper's TCP (the model's gripperframe site) and each jaw's tip (its mesh's lowest
        point), m in the world's frame: to judge a grasp against the object's truth. ParaFlex's:
        each fin's lowest point (left_tip, right_tip)."""
        with self.lock:
            out = {"tcp": [round(float(v), 4) for v in self.d.site_xpos[self.m.site("gripperframe").id]]}
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "paraflex_left_jaw") >= 0:
                for side in ("left", "right"):
                    pts = [self._geom_points(g) for g in range(self.m.ngeom)
                           if self.m.body(self.m.geom_bodyid[g]).name.startswith(f"paraflex_{side}_fin")]
                    v = np.vstack(pts)
                    out[f"{side}_tip"] = [round(float(x), 4) for x in v[np.argmin(v[:, 2])]]
                return out
            for key, body, mesh in (("fixed_tip", "gripper", "wrist_roll_follower_so101_v1"),
                                    ("moving_tip", "moving_jaw_so101_v1", "moving_jaw_so101_v1")):
                b = self.m.body(body).id
                g = next(i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] == b and self.m.geom_dataid[i] >= 0
                         and self.m.mesh(self.m.geom_dataid[i]).name == mesh)
                adr, n = self.m.mesh_vertadr[self.m.geom_dataid[g]], self.m.mesh_vertnum[self.m.geom_dataid[g]]
                v = self.m.mesh_vert[adr:adr + n] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                out[key] = [round(float(x), 4) for x in v[np.argmin(v[:, 2])]]
            return out

    def _geom_points(self, g: int) -> np.ndarray:
        """A geom's points in the world's frame: its mesh's vertices, or its centre."""
        if self.m.geom_dataid[g] < 0 or self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            return self.d.geom_xpos[g][None]
        adr, n = self.m.mesh_vertadr[self.m.geom_dataid[g]], self.m.mesh_vertnum[self.m.geom_dataid[g]]
        return self.m.mesh_vert[adr:adr + n] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def lighting(self) -> dict:
        """The room's lights (model.ROOM_LIGHT_GRID: each one's x, y), their diffuse share all
        together, the ambient share, and each camera's exposure target (camera.Sensor mean_l)."""
        with self.lock:
            ids = [i for i in range(self.m.nlight) if self.m.light(i).name.startswith("room_light")]
            return {"xy": [[round(float(v), 3) for v in self.m.light_pos[i][:2]] for i in ids],
                    "diffuse": round(float(sum(self.m.light_diffuse[i][0] for i in ids)), 4),
                    "ambient": round(float(self.m.vis.headlight.ambient[0]), 4),
                    "mean_l": {k: s.mean_l for k, s in self.sensors.items()}}

    def set_lighting(self, xy=None, diffuse: float | None = None, ambient: float | None = None,
                     mean_l: dict | None = None) -> dict:
        """Change the room's light for a trial (lighting()'s fields; those not given stay)."""
        import dataclasses

        with self.lock:
            ids = [i for i in range(self.m.nlight) if self.m.light(i).name.startswith("room_light")]
            if xy is not None:
                if len(xy) != len(ids):
                    raise ValueError(f"the room has {len(ids)} lights, {len(xy)} positions given")
                for i, p in zip(ids, xy, strict=True):
                    self.m.light_pos[i][:2] = p
            if diffuse is not None:
                for i in ids:
                    self.m.light_diffuse[i][:] = diffuse / len(ids)
            if ambient is not None:
                self.m.vis.headlight.ambient[:] = ambient
            for k, v in (mean_l or {}).items():
                self.sensors[k] = dataclasses.replace(self.sensors[k], mean_l=float(v))
            mujoco.mj_forward(self.m, self.d)
        return self.lighting()

    def cameras(self) -> dict[str, dict]:
        """Each camera's pose in the world's frame, OpenCV's way (z along the view, y down): its
        position (m) and the rotation from the camera's axes to the world's, to cast a real
        frame's pixel from where the simulated camera is (tools/sim_replay.py)."""
        flip = np.diag([1.0, -1.0, -1.0])  # MuJoCo's camera looks along -z with y up
        with self.lock:
            return {self.m.camera(i).name: {"pos": [round(float(v), 5) for v in self.d.cam_xpos[i]],
                                            "R": (self.d.cam_xmat[i].reshape(3, 3) @ flip).round(6).tolist()}
                    for i in range(self.m.ncam)}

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
