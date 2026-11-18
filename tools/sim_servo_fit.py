"""Fit the simulated servos (so101_sim/world.py) to the desk arm: their stiffness and the joints'
friction, from the shortfalls the desk's probe measured (tools/i_gain_trials.py probe, I = 0,
7.4 V, P 24 on the shoulder lift and elbow: run 20261117T162352). Not a robot script: it runs
the physics alone, no executor.

    uv run python tools/sim_servo_fit.py [--robot lekiwi]

The probe's sequence on the sim: from the desk's rest, its five poses in order, each reached by
a 1.5 s joint-space move (as the executor's trajectories), the shortfall (measured TCP less the
commanded, mm) read after 4 s. A grid over the two parameters; the best by the RMS over all
15 numbers.
"""

from __future__ import annotations

import itertools

import numpy as np

from gemma_bot.models import so101_kinematics as kin
from gemma_bot.so101_sim.robot import CAMERA_CALIB, LEKIWI_CALIB, LEKIWI_REST_DEG, rest_pose
from gemma_bot.so101_sim.world import JOINTS, SimWorld

HOVER, LOW, BELOW = 0.07, 0.03, 0.015  # the probe's heights (i_gain_trials.probe)
# (tag, xy, height, from height), and the desk's shortfall at its end (mm, x y z).
PROBE = [
    ("centre hover, from above", (0.2, 0.0), HOVER, None, (-4.0, 0.0, -4.3)),
    ("centre low, from above", (0.2, 0.0), LOW, None, (-2.8, 0.0, -1.8)),
    ("centre low, from below", (0.2, 0.0), LOW, BELOW, (-6.7, 0.2, -6.3)),
    ("left low, sideways", (0.17, 0.09), LOW, None, (-2.8, -2.8, -3.4)),
    ("right low, sideways", (0.17, -0.09), LOW, None, (-4.4, 3.9, -3.2)),
]
P = {"shoulder_lift": 24, "elbow_flex": 24}  # the desk's (SO101DeskConfig.p_coefficient); others 16
# LeKiwi: its centring looks' shortfall (mm, x y z: the servo events' measured TCP less the
# commanded, 561 looks over 15 runs Nov 15-17), at the reach point at three heights (the arm's
# frame; the floor at -0.108), each arrived at from above. Its 12 V servos, all at P 16.
LEKIWI_PROBE = [
    ("hover, 10 cm over the floor (307 looks)", (0.25, 0.0), 0.0, None, (-5.5, 0.7, -4.9)),
    ("mid, 6 cm (10 looks)", (0.25, 0.0), -0.04, None, (-5.1, 1.2, -4.5)),
    ("low, 2 cm (20 looks)", (0.253, 0.0), -0.08, None, (-6.9, 0.6, -4.1)),
]
# And how LeKiwi's arm follows a move and stops (its runs Nov 5-17 only, P 16; the sim run as the
# executor runs them: straight lines at the planner's speeds and 0.15 m/s^2):
# - a landing's last centimetres down at 2 cm/s, from rest: the Pi's contact watch logs when the
#   TCP starts following (2 mm down) and the gap after (measured less commanded z): 0.46 s, then
#   +4.7 mm 0.3 s on (45 landings; the sim at the model's friction: 0.24 s, -3.5 mm);
# - the lift from the floor and the rise to the hover, read at the executor's "done" (every joint
#   within 3 deg) as the carry's sag is: 12.4 mm low (48 carries; the 2 g brick and the 57 g ball
#   alike), as run 20261115T131504-plan moved;
# - the hover then raised by that sag, read settled (24 front approaches): x -2.2, z -4.6 mm;
# - an empty 5 mm raise at the hover, read settled (8): x -4.6, z -7.3 mm.
FLOOR_Z = -0.1014  # LeKiwi's floor in the arm's frame (calib.json floor_tcp_z_m)
FREE_MPS, NEAR_MPS, ACCEL = 0.08, 0.02, 0.15  # robot.toml free_speed_mps, near_speed_mps; arm.EE_ACCEL_MPS2
LAND = ((0.25, 0.0), -0.055, -0.08)  # the last centimetres, in the arm's frame
LAND_FOLLOW = (0.46, 4.7)  # s, mm
LIFT = [((0.2509, -0.0102), FLOOR_Z + 0.0035, NEAR_MPS), ((0.2509, -0.0102), -0.0751, NEAR_MPS),
        ((0.2509, -0.0102), 0.0014, FREE_MPS), ((0.25, 0.0), -0.0014, FREE_MPS)]
LIFT_SAG_Z = -12.4  # mm
RAISED = (-2.2, -4.6)  # mm, x z
SMALL_UP = ((0.25, 0.0), -0.001, 0.004, (-4.6, -7.3))  # from z, to z, its shortfall (x z)
DONE_DEG = 3.0  # auto_control.SETTLED_DEG
SETTLE_READ_S = 1.0  # convention: the reads ~1 s after the move ends (the runs' look and sag timing)
MOVE_S, HOLD_S = 1.5, 4.0


def ik(xy, height) -> np.ndarray:
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = kin.tool_orientation(xy[0], xy[1], 90.0, 0.0), [xy[0], xy[1], height]
    q = np.radians([0, -20, 40, 70, 0])  # convention: an elbow-up seed
    for _ in range(20):
        q = kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)
    return q


def move(world: SimWorld, q_to: np.ndarray) -> None:
    q_from = np.array([world.goal(j) for j in JOINTS[:5]])
    steps = int(MOVE_S / 0.02)
    for k in range(1, steps + 1):
        for j, v in zip(JOINTS[:5], q_from + (q_to - q_from) * k / steps, strict=True):
            world.set_goal(j, float(v))
        world.step(0.02)


def shortfalls(stiffness: float, friction: float | None, robot: str = "desk", breakaway: float | None = None) -> np.ndarray:
    if robot == "lekiwi":
        world = SimWorld(LEKIWI_CALIB, start={k: np.radians(v) for k, v in LEKIWI_REST_DEG.items()},
                         stiffness=stiffness, friction_nm=friction, breakaway_nm=breakaway)
        p_coef, probe = {}, LEKIWI_PROBE
    else:
        world = SimWorld(CAMERA_CALIB, start=rest_pose(), stiffness=stiffness, friction_nm=friction)
        p_coef, probe = P, PROBE
    for j in JOINTS:
        world.set_p(j, p_coef.get(j, 16))
        world.set_torque(j, True)
    out = []
    for _, xy, h, start, _ in probe:
        if start is not None:
            move(world, ik(xy, start))
            world.step(1.0)
        q = ik(xy, h)
        move(world, q)
        world.step(HOLD_S)
        meas = kin.forward_kinematics(np.array([world.angle(j) for j in JOINTS[:5]]))[:3, 3]
        out.append(1000 * (meas - kin.forward_kinematics(q)[:3, 3]))
    return np.array(out)


def tcp_err(world: SimWorld, q: np.ndarray) -> np.ndarray:
    meas = kin.forward_kinematics(np.array([world.angle(j) for j in JOINTS[:5]]))[:3, 3]
    return 1000 * (meas - kin.forward_kinematics(q)[:3, 3])


def lekiwi_world(stiffness: float, friction: float | None, breakaway: float | None) -> SimWorld:
    world = SimWorld(LEKIWI_CALIB, start={k: np.radians(v) for k, v in LEKIWI_REST_DEG.items()},
                     stiffness=stiffness, friction_nm=friction, breakaway_nm=breakaway)
    for j in JOINTS:
        world.set_torque(j, True)
    return world


def line(world: SimWorld, xy, z: float, speed: float, trace: list | None = None) -> np.ndarray:
    """A straight line from the commanded TCP to (xy, z) on a trapezoid, the goals every 20 ms
    (the executor's ticks are 33 ms); trace: (t, commanded z, measured z) appended."""
    q = np.array([world.goal(j) for j in JOINTS[:5]])
    p0, p1 = kin.forward_kinematics(q)[:3, 3], np.array([xy[0], xy[1], z])
    length = float(np.linalg.norm(p1 - p0))
    t_acc = min(speed / ACCEL, (length / ACCEL) ** 0.5)
    v = ACCEL * t_acc
    total = 2 * t_acc + max(0.0, length - ACCEL * t_acc ** 2) / v
    t = 0.0
    while t < total:
        t = min(total, t + 0.02)
        s_ = 0.5 * ACCEL * min(t, t_acc) ** 2 + v * max(0.0, min(t, total - t_acc) - t_acc)
        if t > total - t_acc:
            s_ += v * (t - (total - t_acc)) - 0.5 * ACCEL * (t - (total - t_acc)) ** 2
        p = p0 + (p1 - p0) * min(1.0, s_ / max(length, 1e-9))
        q = ik_from(q, p)
        for j, a in zip(JOINTS[:5], q, strict=True):
            world.set_goal(j, float(a))
        world.step(0.02)
        if trace is not None:
            trace.append((t, p[2], kin.forward_kinematics(np.array([world.angle(j) for j in JOINTS[:5]]))[2, 3]))
    return q


def ik_from(q: np.ndarray, p) -> np.ndarray:
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = kin.tool_orientation(p[0], p[1], 90.0, 0.0), p
    return kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)


def until_done(world: SimWorld, q: np.ndarray) -> None:
    """Step until every joint is within DONE_DEG of its goal, or 1 s (the executor's done)."""
    for _ in range(50):
        if max(abs(world.angle(j) - a) for j, a in zip(JOINTS[:5], q, strict=True)) < np.radians(DONE_DEG):
            return
        world.step(0.02)


def lekiwi_moves(stiffness: float, friction: float | None, breakaway: float | None = None) -> list[tuple]:
    """(tag, the robot's numbers, the sim's)."""
    out = []
    got = shortfalls(stiffness, friction, "lekiwi", breakaway)
    for (tag, *_, real), g in zip(LEKIWI_PROBE, got, strict=True):
        out.append((tag, np.array(real)[[0, 2]], g[[0, 2]]))
    # the landing's last centimetres
    world = lekiwi_world(stiffness, friction, breakaway)
    (xy, z0, z1) = LAND
    move(world, ik(xy, 0.0))
    world.step(1.0)
    line(world, xy, z0, FREE_MPS)
    world.step(1.0)
    tr: list = []
    line(world, xy, z1, NEAR_MPS, tr)
    zm0 = tr[0][2]
    k = next((i for i, (_, _, zm) in enumerate(tr) if zm0 - zm >= 0.002), len(tr) - 1)
    t0 = tr[k][0]
    gap = next(1000 * (zm - zc) for t, zc, zm in tr if t >= t0 + 0.3 or t == tr[-1][0])
    out.append(("landing: starts following (s x 10), gap 0.3 s on", np.array([10 * LAND_FOLLOW[0], LAND_FOLLOW[1]]),
                np.array([10 * t0, gap])))
    # the lift and the rise, read at done; then raised by the sag, read settled
    world = lekiwi_world(stiffness, friction, breakaway)
    move(world, ik(LIFT[0][0], 0.0))
    world.step(1.0)
    line(world, LIFT[0][0], -0.06, FREE_MPS)
    for xy, z, v in LIFT:
        q = line(world, xy, z, v)
    until_done(world, q)
    e = tcp_err(world, q)
    out.append(("the lift's first hover, at done (z)", np.array([LIFT_SAG_Z]), e[[2]]))
    xy, z = LIFT[-1][0], LIFT[-1][1] - e[2] / 1000
    q = line(world, xy, z, FREE_MPS)
    world.step(SETTLE_READ_S)
    out.append(("raised by its sag, settled", np.array(RAISED), tcp_err(world, q)[[0, 2]]))
    # a small raise at the hover
    xy, z0, z1, real = SMALL_UP
    world = lekiwi_world(stiffness, friction, breakaway)
    move(world, ik(xy, z0 + 0.02))
    world.step(1.0)
    line(world, xy, z0, FREE_MPS)
    world.step(SETTLE_READ_S)
    q = line(world, xy, z1, FREE_MPS)
    world.step(SETTLE_READ_S)
    out.append(("5 mm raise at the hover, settled", np.array(real), tcp_err(world, q)[[0, 2]]))
    return out


def fit_lekiwi(grid) -> None:
    rows = []
    for s_, f, b in grid:
        if b is not None and f is not None and b < f:
            continue
        got = lekiwi_moves(s_, f, b)
        err = np.concatenate([g - r for _, r, g in got])
        rows.append((float(np.sqrt(np.mean(err ** 2))), s_, f, b, got))
        print(f"stiffness {s_:.4f} friction {f} breakaway {b}: RMS {rows[-1][0]:.2f}", flush=True)
    rows.sort(key=lambda r: r[0])
    for rms, s_, f, b, got in rows[:3]:  # the best three
        print(f"\nstiffness {s_} of the model's, friction {f} N m sliding, {b} at rest: RMS {rms:.2f}")
        for tag, r, g in got:
            print(f"  {tag:52s} robot {np.round(r, 1)}  sim {np.round(g, 1)}")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=["desk", "lekiwi"], default="desk")
    robot = ap.parse_args().robot
    if robot == "lekiwi":
        fit_lekiwi(itertools.product([0.02, 0.025, 0.03, 0.04], [None, 0.05, 0.1, 0.2], [None, 0.2, 0.35, 0.5, 0.8]))
        return
    probe = LEKIWI_PROBE if robot == "lekiwi" else PROBE
    desk = np.array([p[4] for p in probe])
    rows = []
    grid = itertools.product([0.013, 0.016, 0.02, 0.025, 0.03], [None]) if robot == "lekiwi" else \
        itertools.product([0.011, 0.013, 0.015], [0.052, 0.1, 0.2])
    for s, f in grid:
        got = shortfalls(s, f, robot)
        rows.append((float(np.sqrt(np.mean((got - desk) ** 2))), s, f, got))
        print(f"stiffness {s:.3f} friction {f if f is not None else 'model'} N m: RMS {rows[-1][0]:.2f} mm", flush=True)
    rows.sort(key=lambda r: r[0])
    rms, s, f, got = rows[0]
    print(f"\nbest: stiffness {s} of the model's, friction {f} N m, RMS {rms:.2f} mm")
    for (tag, *_, d), g in zip(probe, got, strict=True):
        print(f"  {tag:26s} desk {np.round(d, 1)}  sim {np.round(g, 1)}")


if __name__ == "__main__":
    main()
