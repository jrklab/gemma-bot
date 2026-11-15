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

"""Contact-stop descents in free air: does the Pi's contact watch call "held up" with nothing
under the gripper? (LeKiwi open issue 16: tennis-ball landings stopped at 5-6 cm at 8 cm/s, the
jaws nowhere near the ball.) Over the reach point, the gripper straight down, each descent goes
from --top to --bottom (jaw tips above the floor) at each --speeds, stopping on contact; the Pi
returns its watch record (the measured TCP's height above the commanded one, each tick, and the
free gap it learnt), logged with the move.

Nothing may be under the gripper at the reach point (~25 cm in front of the arm): the descents
stop --bottom above the floor, and a contact there is a real one. Run (the robot ready to move
its arm; the base doesn't move):

    uv run python -m gemma_bot.brain.tools.contact_probe --speeds 0.08 0.04 --n 3

Results: runs/<time>-contact-probe/ (log.jsonl: each move with its gap_trace), and a line per
descent: contact or not, when, the free gap and the largest rise above it after it was learnt.
"""

import argparse
import datetime
import sys

from gemma_bot.brain import actions, paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.common.runlog import Log
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Skills


def rise(data: dict) -> float | None:
    """The largest rise of the gap above the free gap the Pi learnt (mm), after it learnt it."""
    trace, free = data.get("gap_trace") or [], data.get("free_gap_mm")
    if free is None:  # no contact: the Pi didn't return it; learn it as the Pi does (median, 0.15-0.35 s)
        window = [g for t, g in trace if 0.15 <= t < 0.35]
        free = sorted(window)[len(window) // 2] if window else None
    after = [g for t, g in trace if t >= 0.35]
    return None if free is None or not after else round(max(after) - free, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.08, 0.04], help="descent speeds, m/s")
    ap.add_argument("--n", type=int, default=3, help="descents per speed")
    ap.add_argument("--top", type=float, default=0.10, help="start: jaw tips above the floor (m)")
    ap.add_argument("--bottom", type=float, default=0.03, help="end: jaw tips above the floor (m)")
    ap.add_argument("--robot", default=None)
    args = ap.parse_args()
    out = paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-contact-probe")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    robot = Robot(args.robot)
    with robot:
        arm = Arm(robot)
        sk = Skills(robot, arm, Geometry.load(), log)
        try:
            for v in args.speeds:
                for k in range(args.n):
                    r = actions.hover_at(sk, args.top)
                    if not r.ok:
                        sys.exit(f"couldn't go to the hover: {r.reason}")
                    r = sk.move("arm", height=args.bottom, until_contact=True, speed=v)
                    d = r.data
                    print(f"{v * 100:.0f} cm/s #{k + 1}: "
                          + (f"CONTACT at t {d.get('contact_t')} s ({d.get('detector')}), "
                             f"{100 * (d['contact_z'] - d['floor']):.1f} cm up" if d.get("contact") else "no contact")
                          + f"; following from {d.get('moving_since')} s, free gap {d.get('free_gap_mm')} mm, "
                          f"largest rise above it {rise(d)} mm" + ("" if r.ok else f"; refused: {r.reason}"))
        finally:
            arm.reset()
    print(f"log: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
