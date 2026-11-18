"""The simulated arm's own gripper calibration, measured in its physics as calibrate_gripper.py
measures the desk arm's: the jaws closed by their servo on objects of known width until they
stall, the angle recorded (degrees open from the closed end, as the executor reports it).

    uv run python -m gemma_bot.so101_sim.calibrate [--write]

--write stores the curve as "gripper_opening" in configs/so101_sim/calib.json.

Each width is a box held still against the fixed jaw's inner face, at the jaw tips, its width
along the moving jaw's closing direction; "nothing" closes on the other jaw, as on the desk. The
widths only round things need (ROUND_WIDTHS_MM) are spheres held as the pick holds the tennis ball.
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
from gemma_bot.so101_sim.bus import GRIPPER_TORQUE_LIMIT
from gemma_bot.so101_sim.robot import CAMERA_CALIB, REPO
from gemma_bot.so101_sim.world import JOINTS, gripper_gains

SIM_CALIB = REPO / "configs" / "so101_sim" / "calib.json"
# What the desk's curve was measured on (calibrate_gripper.py, calib.json): nothing, a 2x4 brick
# on its side (11.4), across (15.8) and along (31.8), a 2x6's length (47.8), and wider.
WIDTHS_MM = (0.0, 11.4, 15.8, 31.8, 47.8)
# And wider, to LeKiwi's widest (81.1 mm, its calib.json): spheres, centred ROUND_CLOSE_BELOW_M
# (params.py, 7.5 mm) over the jaw tips. Boxes this wide reach under the moving jaw's arc and it
# lands on their top: 75 and 81.1 mm both stalled at 50.9 deg (Nov 18). Up to 62 mm the two agree
# within a degree (61.9 mm: the box 45.1, the sphere 45.9). With the curve stopping at 70, the
# brain opened the sim's jaws 70 mm for the 64.5 mm ball (the robot: 81.1), a jaw landed on the
# ball, and it was carried on the jaw's edge until it fell (Nov 18, run 20261118T074747).
ROUND_WIDTHS_MM = (61.9, 70.0, 81.1)
ROUND_CENTRE_ABOVE_TIPS_M = 0.0075  # params.ROUND_CLOSE_BELOW_M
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


def _stall_deg(width_mm: float, round_: bool = False) -> float:
    """Close on a box of this width (0: on nothing; round_: a sphere) and return the gripper's
    angle when still."""
    shape = f'type="sphere" size="{width_mm / 2000:.5f}"' if round_ else f'type="box" size="{width_mm / 2000:.5f} 0.02 0.004"'
    extra = "" if width_mm == 0 else (
        f'<body name="probe" mocap="true" pos="0.2 0 0.05"><geom name="probe" {shape} rgba="0 0 1 1"/></body>')
    m = mujoco.MjModel.from_xml_string(model.world_xml(CAMERA_CALIB).replace('<geom name="table"', extra + '\n    <geom name="table"', 1))
    d = mujoco.MjData(m)
    _pose(m, d)
    grip, act = m.joint("gripper").id, m.actuator("gripper").id
    lo, hi = m.jnt_range[grip]
    # The gripper's servo as the world runs it (world.gripper_gains, bus.GRIPPER_TORQUE_LIMIT): the
    # robot's own calibration closes its servo as it holds things.
    kp, kv = gripper_gains(m)
    m.actuator_gainprm[act, 0], m.actuator_biasprm[act, 1:3] = kp, (-kp, -kv)
    m.actuator_forcerange[act] *= GRIPPER_TORQUE_LIMIT / 1000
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
        above = ROUND_CENTRE_ABOVE_TIPS_M if round_ else 0.004 + 0.004  # convention: a box held just inside the tips
        centre = _lowest_vertex(m, d, fixed_g) + np.array([0, 0, above])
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
    return [[round(_stall_deg(w), 2), w] for w in WIDTHS_MM] + [[round(_stall_deg(w, round_=True), 2), w] for w in ROUND_WIDTHS_MM]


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
            "method": "so101_sim/calibrate.py: in the sim's physics, the jaws closed by their servo (the gripper's own gain, half torque) on a box of each width held against the fixed jaw at the tips (from 61.9 mm: a sphere held as the pick holds a ball), the angle where they stalled",
            "date": datetime.date.today().isoformat(),
        }
        SIM_CALIB.write_text(json.dumps(calib, indent=1) + "\n")
        print("wrote", SIM_CALIB)


if __name__ == "__main__":
    main()
