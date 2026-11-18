"""Fit the simulated servos (so101_sim/world.py) to the desk arm: their stiffness and the joints'
friction, from the shortfalls the desk's probe measured (tools/i_gain_trials.py probe, I = 0,
7.4 V, P 24 on the shoulder lift and elbow: run 20261117T162352). Not a robot script: it runs
the physics alone, no executor.

    uv run python tools/sim_servo_fit.py

The probe's sequence on the sim: from the desk's rest, its five poses in order, each reached by
a 1.5 s joint-space move (as the executor's trajectories), the shortfall (measured TCP less the
commanded, mm) read after 4 s. A grid over the two parameters; the best by the RMS over all
15 numbers.
"""

from __future__ import annotations

import itertools

import numpy as np

from gemma_bot.models import so101_kinematics as kin
from gemma_bot.so101_sim.robot import CAMERA_CALIB, rest_pose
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


def shortfalls(stiffness: float, friction: float) -> np.ndarray:
    world = SimWorld(CAMERA_CALIB, start=rest_pose(), stiffness=stiffness, friction_nm=friction)
    for j in JOINTS:
        world.set_p(j, P.get(j, 16))
        world.set_torque(j, True)
    out = []
    for _, xy, h, start, _ in PROBE:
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
    desk = np.array([p[4] for p in PROBE])
    rows = []
    for s, f in itertools.product([0.011, 0.013, 0.015], [0.052, 0.1, 0.2]):
        got = shortfalls(s, f)
        rows.append((float(np.sqrt(np.mean((got - desk) ** 2))), s, f, got))
        print(f"stiffness {s:.2f} friction {f:.2f} N m: RMS {rows[-1][0]:.2f} mm", flush=True)
    rows.sort(key=lambda r: r[0])
    rms, s, f, got = rows[0]
    print(f"\nbest: stiffness {s} of the model's, friction {f} N m, RMS {rms:.2f} mm")
    for (tag, *_, d), g in zip(PROBE, got, strict=True):
        print(f"  {tag:26s} desk {np.round(d, 1)}  sim {np.round(g, 1)}")


if __name__ == "__main__":
    main()
