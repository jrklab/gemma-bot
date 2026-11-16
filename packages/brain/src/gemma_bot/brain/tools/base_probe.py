# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""How far the base really goes on short drives, measured against the box's marker (LeKiwi open
issue: the wrist line-up's 1-3 cm base corrections moved the ball ~2.4x what the servo expected,
so it overshot every look). The marker's pose comes from its corners (markers.find_markers), not
from the floor, so it measures the base's true displacement and turn independently of odometry.

Face the box with its marker in the front camera's view, ~40-70 cm away, nothing between. Each
move goes out and back (the base ends where it started); for each, the marker is measured before
and after (two looks each), and printed: the move asked for, what was sent to the Pi (the base's
stop-short added, as every base move has it), what odometry says, and what the marker says.

    uv run python -m gemma_bot.brain.tools.base_probe --sizes 0.01 0.02 --n 2

Results: runs/<time>-base-probe/ (log.jsonl, probe.jsonl: one row per move).
"""

import argparse
import datetime
import json
import math
import sys

import numpy as np

from gemma_bot.brain import actions, body, paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.common.runlog import Log
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Skills

DIRECTIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "forward": (1.0, 0.0), "back": (-1.0, 0.0)}


def marker(sk: Skills):
    """The box marker's centre (arm frame, xy) and heading (deg), the mean of two looks; None if
    a look missed it."""
    looks = [actions.find_marker(sk, "box") for _ in range(2)]
    if any(m is None for m in looks):
        return None
    return np.mean([m.centre[:2] for m in looks], axis=0), float(np.mean([m.heading_deg() for m in looks]))


def displacement(before, after) -> tuple[np.ndarray, float]:
    """The base's own move (its frame at the start, m) and turn (deg, left +) from a fixed
    marker seen before and after: the marker moves the other way in the base's frame."""
    (c0, h0), (c1, h1) = before, after
    turn = h0 - h1  # the marker's heading turns opposite the base
    t = math.radians(turn)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return c0 - rot @ c1, turn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.01, 0.02], help="move sizes, m")
    ap.add_argument("--directions", nargs="+", default=["left", "right", "forward", "back"], choices=list(DIRECTIONS))
    ap.add_argument("--n", type=int, default=2, help="repeats of each")
    ap.add_argument("--robot", default=None)
    args = ap.parse_args()
    out = paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-base-probe")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    robot = Robot(args.robot)
    with robot:
        sk = Skills(robot, Arm(robot), Geometry.load(), log)
        tol = body.base_limits(robot).pos_tol_m
        for size in args.sizes:
            for name in args.directions:
                for k in range(args.n):
                    for sign in (1.0, -1.0):  # out, then back
                        d = np.array(DIRECTIONS[name]) * size * sign
                        before = marker(sk)
                        r = sk.move("base", delta=(float(d[0]), float(d[1])))
                        after = marker(sk)
                        if before is None or after is None or not r.ok:
                            print(f"{name} {size * 100:.0f} cm #{k + 1}: skipped ({'marker not seen' if r.ok else r.reason})")
                            continue
                        real, turn = displacement(before, after)
                        moved = r.data.get("moved") or [None, None, None]
                        sent = d * (size + tol) / size
                        row = {"direction": name, "size_m": size, "sign": sign, "asked": d.round(4).tolist(),
                               "sent": sent.round(4).tolist(), "odometry": moved, "marker": real.round(4).tolist(),
                               "marker_turn_deg": round(turn, 2)}
                        with open(out / "probe.jsonl", "a") as f:
                            f.write(json.dumps(row) + "\n")
                        along = float(real @ (d / size)) if size else 0.0
                        print(f"{name if sign > 0 else 'back from ' + name} {size * 100:.0f} cm #{k + 1}: asked {100 * size:.1f}, "
                              f"sent {100 * (size + tol):.1f}, marker says {100 * along:.1f} cm along "
                              f"({100 * float(np.linalg.norm(real - along * d / size)):.1f} cm across), turn {turn:+.1f} deg")
    print(f"log: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
