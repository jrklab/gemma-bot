"""The simulated PiPER: one MuJoCo world (piper_model.py) stepped in real time on its own thread,
and the two interfaces the PiPER's bridge (gemma_bot.piper.bridge) drives a robot through:
SimPiperIO for the arm and SimD405 for the wrist camera, colour and depth. The executor above them
is the real arm's.

The arm's joints are position servos set from the real arm's bench (piper_model.JOINT_KP: within
0.08 deg of their target at rest, 1.4 deg behind a 0.25 rad/s move; the real arm 0.02-0.054 and
1.2-1.6, dual-piper-teleop bench-results.md), its links weightless to them (gravcomp), as the real
arm holds itself. Not modelled: the real arm's own trajectory smoothing (MotionCtrl_2's speed percent).
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from gemma_bot.piper.io import JOINTS, Frame, Reading
from gemma_bot.so101_sim import model, piper_model

logger = logging.getLogger(__name__)

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))  # the model's names for JOINTS
MAX_CATCH_UP_S = 0.1  # a stall longer than this is dropped, not raced through
STEP_PERIOD_S = 0.002
# The D405's depth as it gives it (dual-piper-teleop: 7-50 cm good, no IR projector, noisy beyond
# and on plain surfaces): none outside its range, the error growing with the square of the
# distance, as a stereo pair's does. The 50 cm point's spread: the 8 mm measured at 467 mm
# (bench-results.md "D405 sanity", centre distance 467 mm, spread 8 mm).
DEPTH_MIN_M, DEPTH_MAX_M = 0.07, 0.50
DEPTH_SD_AT_M = (0.008 / 2, 0.467)  # one sd (the spread's half) at that distance
FPS = 30


class PiperWorld:
    def __init__(self, calib_path: Path, objects: list[dict] | None = None, start_deg: dict[str, float] | None = None):
        """objects: the scene's ({kind, name, x, y, yaw_deg, ...}, model.object_xml), each set
        down where it says (x, y in the arm's frame: the table's are the same). start_deg: the
        arm's joints (JOINTS) where it starts, at rest (the folded zero pose without)."""
        self.objects = [dict(o) for o in objects or []]
        self.m = mujoco.MjModel.from_xml_string(piper_model.world_xml(calib_path, objects=self.objects))
        self.lenses = piper_model.lenses(calib_path)
        self.d = mujoco.MjData(self.m)
        self.lock = threading.RLock()
        self._q = [self.m.jnt_qposadr[self.m.joint(n).id] for n in ARM_JOINTS]
        self._v = [self.m.jnt_dofadr[self.m.joint(n).id] for n in ARM_JOINTS]
        self._a = [self.m.actuator(n).id for n in ARM_JOINTS]
        self._grip_a = [self.m.actuator(f"{piper_model.GRIPPER}_{side}").id for side in ("left", "right")]
        self._grip_q = [self.m.jnt_qposadr[self.m.joint(f"finger_{side}").id] for side in ("left", "right")]
        for i, n in enumerate(JOINTS):
            q = np.radians((start_deg or {}).get(n, 0.0))
            self.d.qpos[self._q[i]] = q
            self.d.ctrl[self._a[i]] = q
        for o in self.objects:
            self.place(o["name"], o.get("x", 0.25), o.get("y", 0.0), o.get("yaw_deg", 0.0))
        mujoco.mj_forward(self.m, self.d)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- the thread ---

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="piper_physics", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self) -> None:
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
        """Advance by this much at once (tests: no thread)."""
        with self.lock:
            mujoco.mj_step(self.m, self.d, nstep=max(1, round(seconds / self.m.opt.timestep)))

    # --- the arm ---

    def joints_deg(self) -> dict[str, float]:
        with self.lock:
            return {n: float(np.degrees(self.d.qpos[self._q[i]])) for i, n in enumerate(JOINTS)}

    def gripper_mm(self) -> float:
        with self.lock:
            return float(1000.0 * sum(self.d.qpos[q] for q in self._grip_q))  # the gap between them

    def gripper_effort(self) -> float:
        """Its force as a share of its limit: 1 when it pushes as hard as it can (on something)."""
        with self.lock:
            return float(np.mean([abs(self.d.actuator_force[a]) for a in self._grip_a]) / piper_model.FINGER_FORCE_N)

    def set_targets(self, joints_deg: dict[str, float], gripper_mm: float) -> None:
        with self.lock:
            for i, n in enumerate(JOINTS):
                self.d.ctrl[self._a[i]] = np.radians(joints_deg[n])
            for a in self._grip_a:
                self.d.ctrl[a] = float(np.clip(gripper_mm / 2000.0, 0.0, piper_model.FINGER_STROKE_M))

    # --- the scene ---

    def place(self, name: str, x: float, y: float, yaw_deg: float = 0.0) -> None:
        """A scene object set down at (x, y) on the table, turned yaw_deg, still."""
        with self.lock:
            j = self.m.joint(model.body_name(name))
            adr, dof = self.m.jnt_qposadr[j.id], self.m.jnt_dofadr[j.id]
            obj = next(o for o in self.objects if o["name"] == name)
            z = 0.0005 + model.rest_z(obj)  # convention: 0.5 mm up, dropped
            yaw = np.radians(yaw_deg)
            self.d.qpos[adr:adr + 7] = [x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            self.d.qvel[dof:dof + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)

    def truth(self) -> dict:
        """Every object's pose and the TCP's, in the arm's frame (m; yaw in degrees)."""
        out = {}
        lift = np.array([0.0, 0.0, piper_model.BASE_HEIGHT_M])
        with self.lock:
            for o in self.objects:
                b = self.m.body(model.body_name(o["name"])).id
                q = self.d.xquat[b]
                yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
                out[o["name"]] = {"kind": o["kind"], "xyz": [round(float(v), 4) for v in self.d.xpos[b] - lift],
                                  "yaw_deg": round(float(yaw), 1),
                                  "tilt_deg": round(float(np.degrees(np.arccos(np.clip(self.d.xmat[b][8], -1, 1)))), 1)}
            tcp = self.d.site_xpos[self.m.site("tcp").id] - lift
        return {"objects": out, "tcp": [round(float(v), 4) for v in tcp], "gripper_mm": round(self.gripper_mm(), 1)}


class SimPiperIO:
    """io.PiperIO on the simulated arm: the target goes straight to its servos."""

    def __init__(self, world: PiperWorld):
        self.world = world

    def enable(self) -> None:
        self.world.start()

    def read(self) -> Reading:
        w = self.world
        return Reading(w.joints_deg(), w.gripper_mm(), w.gripper_effort())

    def send(self, joints_deg: dict[str, float], gripper_mm: float) -> None:
        self.world.set_targets(joints_deg, gripper_mm)

    def close(self) -> None:
        self.world.stop()


class SimD405:
    """io.CameraSource: the wrist camera rendered at FPS on its own thread (an OpenGL context
    belongs to the thread that made it), colour and depth from the same render, the depth as the
    D405 gives it."""

    def __init__(self, world: PiperWorld, name: str = "wrist"):
        self.world, self.name = world, name
        self._latest: Frame | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"sim_d405_{name}", daemon=True)
        self._thread.start()
        if not self._ready.wait(10.0):
            raise ConnectionError(f"the simulated {name} camera rendered nothing in 10 s")

    def _run(self) -> None:
        lens = self.world.lenses[self.name]
        w, h = lens["size"]
        rgb_r, depth_r = mujoco.Renderer(self.world.m, h, w), mujoco.Renderer(self.world.m, h, w)
        depth_r.enable_depth_rendering()
        rng = np.random.default_rng()
        try:
            while not self._stop.is_set():
                t = time.monotonic()
                with self.world.lock:
                    rgb_r.update_scene(self.world.d, camera=self.name)
                    depth_r.update_scene(self.world.d, camera=self.name)
                rgb = model.frame(rgb_r.render(), lens).copy()
                self._latest = Frame(rgb, depth_mm(model.frame(depth_r.render(), lens), rng), time.time())
                self._ready.set()
                self._stop.wait(max(0.0, 1.0 / FPS - (time.monotonic() - t)))
        except Exception:
            logger.exception("the simulated %s camera stopped", self.name)
        finally:
            rgb_r.close()
            depth_r.close()

    def latest(self) -> Frame | None:
        return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def depth_mm(distance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """MuJoCo's depth render (its distance along the view axis, m) as the D405's depth image: z in
    mm, 0 outside DEPTH_MIN_M..DEPTH_MAX_M, a noise growing with z squared."""
    z = np.asarray(distance, np.float32)
    sd_m, at_m = DEPTH_SD_AT_M
    z = z + rng.standard_normal(z.shape, dtype=np.float32) * sd_m * (z / at_m) ** 2
    out = np.where((z >= DEPTH_MIN_M) & (z <= DEPTH_MAX_M), z * 1000.0, 0.0)
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16)
