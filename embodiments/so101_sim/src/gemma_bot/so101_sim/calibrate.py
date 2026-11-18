"""The simulated arm's own gripper calibration, measured in its physics as calibrate_gripper.py
measures the desk arm's: the jaws closed by their servo on objects of known width until they
stall, the angle recorded (degrees open from the closed end, as the executor reports it).

    uv run python -m gemma_bot.so101_sim.calibrate [--write]

--write stores the curve as "gripper_opening" in configs/so101_sim/calib.json.

Each width is a box held still against the fixed jaw's inner face, at the jaw tips, its width
along the moving jaw's closing direction; "nothing" closes on the other jaw, as on the desk.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math

import mujoco
import numpy as np

from gemma_bot.models import so101_kinematics as kin
from gemma_bot.so101_sim import model
from gemma_bot.so101_sim.robot import CAMERA_CALIB, REPO
from gemma_bot.so101_sim.world import JOINTS

SIM_CALIB = REPO / "configs" / "so101_sim" / "calib.json"
# What the desk's curve was measured on (calibrate_gripper.py, calib.json): nothing, a 2x4 brick
# on its side (11.4), across (15.8) and along (31.8), a 2x6's length (47.8), and wider.
# To 70: LeKiwi's tennis ball needs 66 mm. An 81.1 mm box (LeKiwi's widest point) stalled at the
# 70 mm box's angle (49.6 deg, Nov 18): it caught on the gripper's body before the jaw, so it
# isn't measured here.
WIDTHS_MM = (0.0, 11.4, 15.8, 31.8, 47.8, 61.9, 70.0)
CLOSE_S = 3.0  # the servo's close, then still


def _pose(m, d) -> None:
    """The jaws pointing straight down at the reach point, 3 cm over the table, wide open."""
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = kin.tool_orientation(0.2, 0.0, 90.0, 0.0), [0.2, 0.0, 0.03]
    q = np.radians([0, -20, 40, 70, 0])  # convention: an elbow-up seed
    for _ in range(20):
        q = kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)
    for j, v in zip(JOINTS[:5], q, strict=True):
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    d.qpos[m.jnt_qposadr[m.joint("gripper").id]] = m.jnt_range[m.joint("gripper").id][1]
    mujoco.mj_forward(m, d)


def _mesh_geom(m, body: str, mesh: str) -> int:
    """A geom of `mesh` on `body` (its shape, for its vertices)."""
    b = m.body(body).id
    return next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0
                and m.mesh(m.geom_dataid[g]).name == mesh)


def _slices(m, mesh: str) -> list[int]:
    """The jaw's colliding slices (model.JAWS)."""
    return [g for g in range(m.ngeom) if m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name.startswith(mesh + "_slice")]


def _distance(m, d, g: int, others: list[int]) -> float:
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(m, d, g, o, 0.01, fromto) for o in others)


def _lowest_vertex(m, d, g: int) -> np.ndarray:
    adr, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
    v = m.mesh_vert[adr:adr + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return v[np.argmin(v[:, 2])]


def _stall_deg(width_mm: float) -> float:
    """Close on a box of this width (0: on nothing) and return the gripper's angle when still."""
    extra = "" if width_mm == 0 else (
        f'<body name="probe" mocap="true" pos="0.2 0 0.05"><geom name="probe" type="box" '
        f'size="{width_mm / 2000:.5f} 0.02 0.004" rgba="0 0 1 1"/></body>')
    m = mujoco.MjModel.from_xml_string(model.world_xml(CAMERA_CALIB).replace('<geom name="table"', extra + '\n    <geom name="table"', 1))
    d = mujoco.MjData(m)
    _pose(m, d)
    grip, act = m.joint("gripper").id, m.actuator("gripper").id
    lo, hi = m.jnt_range[grip]
    fixed_g = _mesh_geom(m, "gripper", "wrist_roll_follower_so101_v1")
    moving_g = _mesh_geom(m, "moving_jaw_so101_v1", "moving_jaw_so101_v1")
    if width_mm > 0:
        # The closing direction at the tips: how the moving jaw's tip moves as it starts to close.
        tip0 = _lowest_vertex(m, d, moving_g)
        d.qpos[m.jnt_qposadr[grip]] = hi - 0.05
        mujoco.mj_forward(m, d)
        close_dir = _lowest_vertex(m, d, moving_g) - tip0
        close_dir[2] = 0.0
        close_dir /= np.linalg.norm(close_dir)
        d.qpos[m.jnt_qposadr[grip]] = hi
        mujoco.mj_forward(m, d)
        yaw = math.atan2(close_dir[1], close_dir[0])
        quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        # At the tips (4 mm above the fixed jaw's), slid along the closing direction from the
        # fixed jaw's side until it no longer touches the fixed jaw's inner face.
        centre = _lowest_vertex(m, d, fixed_g) + np.array([0, 0, 0.004 + 0.004])  # convention: held just inside the tips
        fixed = _slices(m, "wrist_roll_follower_so101_v1")
        inside = False
        for s in np.linspace(0.06, -0.06, 2401):  # from beyond the fixed jaw, towards the moving one
            d.mocap_pos[0], d.mocap_quat[0] = centre + s * close_dir, quat
            mujoco.mj_forward(m, d)
            touching = _distance(m, d, m.geom("probe").id, fixed) <= 0
            if touching:
                inside = True
            elif inside:
                break  # just clear of its inner face
    # The servo closes it, the arm held where it is.
    for j in JOINTS[:5]:
        d.ctrl[m.actuator(j).id] = d.qpos[m.jnt_qposadr[m.joint(j).id]]
    d.ctrl[act] = lo
    for _ in range(int(CLOSE_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return math.degrees(d.qpos[m.jnt_qposadr[grip]] - lo)


def gripper_curve() -> list[list[float]]:
    return [[round(_stall_deg(w), 2), w] for w in WIDTHS_MM]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    curve = gripper_curve()
    for deg, mm in curve:
        print(f"  {mm:5.1f} mm  stalls at {deg:6.2f} deg")
    if ap.parse_args().write:
        calib = json.loads(SIM_CALIB.read_text())
        calib["gripper_opening"] = {
            "value": {"curve": sorted(curve)},
            "meaning": "jaw opening (mm, at the tips) against the gripper angle (deg open from its closed end): straight between these [deg, mm] points; beyond the last, its last segment's slope",
            "method": "so101_sim/calibrate.py: in the sim's physics, the jaws closed by their servo on a box of each width held against the fixed jaw at the tips, the angle where they stalled",
            "date": datetime.date.today().isoformat(),
        }
        SIM_CALIB.write_text(json.dumps(calib, indent=1) + "\n")
        print("wrote", SIM_CALIB)


if __name__ == "__main__":
    main()
