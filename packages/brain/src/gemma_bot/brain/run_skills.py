#!/usr/bin/env python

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

# ruff: noqa: E402

"""Robot runs of the skills, one at a time (each needs the owner's OK).

    uv run run-skills land                 hover at the reach point, land, back up, fold
    uv run run-skills reach ["red block"]  without a base (the desk arm): find it from the hover
                         and carry the gripper over it (actions.reach), the jaws as they are
    uv run run-skills pick ["red block"]   the pick chain (approach first)
    uv run run-skills pick --no-drive      the brick already near the reach point
    uv run run-skills place-in "red block" --to "paper cup"     (holding the brick)
    uv run run-skills next-to "red block" --to "green block"    (holding the brick)
    uv run run-skills trials --n 5 --back 0.40   driven picks in a row: after each the
                         brick goes back on the floor, the arm folds and the base backs up
    uv run run-skills trials "green brick" --n 5 --put-rolls 60,-45,80,-70,30   the desk arm
                         (no base: nothing backs up): each brick put back down turned to the
                         next wrist roll (deg), so the next pick finds it at another angle

Logs and frames under runs/<time>-skills-<what>/. The arm folds at the end, holding or not.
"""

import argparse
import os
import subprocess
import sys
import time

from gemma_bot.brain import actions, body, chains, params as prm, paths
from gemma_bot.brain.arm import Arm
from gemma_bot.brain.client import Robot
from gemma_bot.brain.gemma import LlamaCpp, require_servers
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.plan_brain import SMALL_HELP
from gemma_bot.brain.primitives import Skills
from gemma_bot.brain.runlog import Log, run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["land", "reach", "pick", "place-in", "next-to", "trials"])
    ap.add_argument("--n", type=int, default=5, help="trials: how many picks")
    ap.add_argument("--back", type=float, default=0.40, help="trials: base backs up this far (m) between picks")
    ap.add_argument("--put-rolls", default="",
                    help="trials: wrist rolls (deg, comma-separated, used in turn) to put each brick down at; "
                    "default roll 0, where the jaws are square to the arm; a list starting negative needs '=': --put-rolls=-30,60")
    ap.add_argument("obj", nargs="?", default="red block")
    ap.add_argument("--to", default="paper cup", help="the container (place-in) or the reference object (next-to)")
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--main-url", default="http://127.0.0.1:8081")
    ap.add_argument("--fast-url", default="http://127.0.0.1:8082")
    ap.add_argument("--small", action="store_true", help=SMALL_HELP)
    args = ap.parse_args()
    if args.small:
        args.main_url = args.fast_url
    require_servers(args.main_url, *([args.fast_url] if args.fast_url else []))
    if sys.platform == "darwin":
        # Keep the Mac from idle-sleeping while this process runs: on Oct 27 it slept 282 s
        # mid-pick (on battery), the heartbeats stopped and the Pi aborted the move.
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    log = Log(run_dir(paths.RUNS, f"skills-{args.what}"))
    robot = Robot()
    with robot:
        arm = Arm(robot)
        sk = Skills(robot, arm, Geometry.load(), log, main=LlamaCpp(args.main_url),
                     fast=LlamaCpp(args.fast_url, "gemma4-e2b") if args.fast_url else None)
        try:
            if args.what == "trials":
                results = []
                rolls = [float(v) for v in args.put_rolls.split(",") if v.strip()]
                has_base = body.has_base(robot)

                def empty_hands(roll: float | None = None) -> bool:
                    """Put down anything held, turned to `roll` (a retry after folding if the
                    first try fails); False if something is still held: the next pick's hover
                    would drop it."""
                    for _ in range(2):  # a try and a retry
                        if not sk.held():
                            return True
                        actions.put_down(sk, roll)
                        arm.reset()
                        sk.roll = 0.0
                    return not sk.held()

                if sk.held():  # left holding by an earlier run: put it down and back off first
                    if not empty_hands():
                        print("still holding after two put-downs: stopping")
                        return
                    if has_base:
                        sk.move("base", delta=(-args.back, 0.0))
                for k in range(args.n):
                    t0 = time.time()
                    r = chains.pick(sk, args.obj, drive=True)
                    was_held = sk.held()
                    roll = rolls[k % len(rolls)] if rolls else None
                    put = empty_hands(roll) if was_held else None
                    arm.reset()
                    sk.roll = 0.0
                    sk.seen.clear()  # the base moves: last frame's boxes don't track
                    back = sk.move("base", delta=(-args.back, 0.0)) if has_base else chains.Result(True)
                    row = {"trial": k + 1, "ok": r.ok, "failed": r.data.get("failed"), "reason": r.reason,
                           "s": round(time.time() - t0), "put_down": put, "put_roll": roll, "backed": back.ok}
                    results.append(row)
                    log.ev("trial", **row)
                    print(f"trial {k + 1}: {'OK' if r.ok else 'FAILED at ' + str(r.data.get('failed'))} "
                          f"({row['s']} s) {r.reason}", flush=True)
                    if not back.ok:
                        break
                    if put is False:
                        print("still holding after two put-downs: stopping the trials")
                        break
                ok = sum(x["ok"] for x in results)
                r = chains.Result(ok == len(results), f"{ok} of {len(results)} picks", {"trials": results})
                print(f"trials: {r.reason}")
            elif args.what == "land":
                r = chains.run([("hover", lambda: actions.hover(sk)), ("land", lambda: actions.land(sk))])
                print(f"land: {r}; jaw tips {1000 * sk.height():.1f} mm above the predicted floor")
            elif args.what == "reach":
                r = chains.run([
                    ("hover", lambda: sk.move("arm", xy=(prm.REACH_POINT_X_M.value, 0.0), height=prm.HOVER_HEIGHT_M.value, roll=0.0)),
                    ("reach", lambda: actions.reach(sk, args.obj)),
                ])
                print(f"reach: {r}; TCP over {[round(float(v), 3) for v in sk.cmd_tcp()[:2]]} m")
            elif args.what == "pick":
                r = chains.pick(sk, args.obj, drive=not args.no_drive)
                print(f"pick: {r}")
            else:
                place = chains.place_in if args.what == "place-in" else chains.place_next_to
                r = place(sk, args.obj, args.to, drive=not args.no_drive)
                print(f"{args.what}: {r}")
            log.ev("result", ok=r.ok, reason=r.reason, data=r.data)
        finally:
            arm.reset()
    print("log", log.out)


if __name__ == "__main__":
    main()
