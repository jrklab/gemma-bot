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


def shortfalls(stiffness: float, friction: float | None, robot: str = "desk") -> np.ndarray:
    if robot == "lekiwi":
        world = SimWorld(LEKIWI_CALIB, start={k: np.radians(v) for k, v in LEKIWI_REST_DEG.items()},
                         stiffness=stiffness, friction_nm=friction)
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


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=["desk", "lekiwi"], default="desk")
    robot = ap.parse_args().robot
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
