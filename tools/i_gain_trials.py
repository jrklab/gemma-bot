"""The desk arm's integral-gain experiment (branch desk-i-gain, Nov 17). A robot script, not a test.

The executor sets the gain at start-up, so each value is its own executor run, in the owner's
Terminal (the arm lying at rest):

    uv run so101-desk-server --allow-uncalibrated --i-coefficient 4

Then, with the brain's tools:

    GEMMA_BOT_ROBOT=so101_desk uv run python tools/i_gain_trials.py probe   --i 4
    GEMMA_BOT_ROBOT=so101_desk uv run python tools/i_gain_trials.py contact --i 4
    GEMMA_BOT_ROBOT=so101_desk uv run python tools/i_gain_trials.py trials  --i 4 --n 10

- probe: the arm at five poses; at each, the measured TCP against the commanded one (mm) at
  10 Hz for 4 s after the move: the steady shortfall, how fast the integral term takes it out,
  and any overshoot (the error changing sign). Then 60 s lying at rest: the shoulder lift's and
  elbow's loads and temperatures (an integral term winds up against the table).
- contact: three landings with empty jaws on the table at the reach point: the contact watch
  reads the command-encoder gap, which the integral term changes. Each must stop at the table.
- trials: N picks of the dark green brick, each placed at a random spot in the ring (16-21 cm,
  +/-30 deg; the same seeded spots for every gain), the arm folded between.

--i is only the label (the executor holds the real value). Everything goes to runs/<time>-igain-<mode>-i<N>.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import random
import time

import cv2
import numpy as np

from gemma_bot.brain import actions, chains, params as prm, paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.gemma import LlamaCpp
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.common.runlog import Log
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Result, Skills

OBJ = "dark green block"
HEAVY = ("arm_shoulder_lift", "arm_elbow_flex")
SEED = 1117


def lag_mm(sk: Skills) -> list[float]:
    st = sk.robot.status()
    meas, cmd = sk.arm.calib.fk(st["joints"])[:3, 3], sk.arm.calib.fk(st.get("targets") or st["joints"])[:3, 3]
    return [round(1000 * float(v), 1) for v in meas - cmd]


def watch(sk: Skills, seconds: float = 4.0, hz: float = 10.0) -> dict:
    """The lag after a move, sampled: first, at 1 s, at the end, and the worst overshoot (the
    error past zero on the other side of where it started)."""
    t0, series = time.time(), []
    while time.time() - t0 < seconds:
        series.append((round(time.time() - t0, 2), lag_mm(sk)))
        time.sleep(1 / hz)
    first = np.array(series[0][1])
    at1 = next((np.array(v) for t, v in series if t >= 1.0), np.array(series[-1][1]))
    over = [max(0.0, float(-np.sign(first[i]) * v[i])) for _, v in series for i in range(3) if abs(first[i]) > 1.0]
    return {"first": first.tolist(), "at_1s": at1.tolist(), "end": series[-1][1],
            "overshoot_mm": round(max(over, default=0.0), 1), "series": series}


def heavy(sk: Skills) -> dict:
    st = sk.robot.status()
    return {j: {"load": st.get("loads", {}).get(j), "temp": st.get("temps", {}).get(j)} for j in HEAVY}


def probe(sk: Skills, log: Log) -> None:
    hover, low, below = prm.HOVER_HEIGHT_M.value, 0.03, 0.015  # convention: probe heights (m above the table)
    poses = [  # (tag, xy, height, from height): the descent probe's cases, Nov 16
        ("centre hover, from above", (0.2, 0.0), hover, None),
        ("centre low, from above", (0.2, 0.0), low, None),
        ("centre low, from below", (0.2, 0.0), low, below),
        ("left low, sideways", (0.17, 0.09), low, None),
        ("right low, sideways", (0.17, -0.09), low, None),
    ]
    for tag, xy, h, start in poses:
        if start is not None:
            sk.move("arm", xy=xy, height=start)
        r = sk.move("arm", xy=xy, height=h)
        if not r.ok:
            log.ev("probe", tag=tag, refused=r.reason)
            print(tag, "refused:", r.reason)
            continue
        w = watch(sk)
        log.ev("probe", tag=tag, **w)
        print(f"{tag:28s} first {w['first']}  1 s {w['at_1s']}  end {w['end']}  overshoot {w['overshoot_mm']} mm", flush=True)
    sk.arm.reset()
    first = heavy(sk)
    time.sleep(60)
    rest = {"start": first, "after_60s": heavy(sk)}
    log.ev("rest", **rest)
    print("at rest:", json.dumps(rest))


def contact(sk: Skills, log: Log) -> None:
    for k in range(3):
        r = chains.run([("hover", lambda: actions.hover(sk)), ("land", lambda: actions.land(sk))])
        tips = sk.height()
        log.ev("contact_check", k=k, ok=r.ok, reason=r.reason, tips_mm=round(1000 * tips, 1))
        print(f"landing {k + 1}: {'ok' if r.ok else r.reason}; jaw tips {1000 * tips:.1f} mm above the table", flush=True)
        sk.arm.reset()
        if not r.ok:
            break


def events(log: Log, since: float) -> list[dict]:
    lines = (log.out / "log.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e.get("t", 0) >= since]


def pre_close(sk: Skills, out, before) -> dict:
    """The brick's place between the jaws in the last pre-close frame: across (image u of its
    right edge from the taught one) and along (mm of its middle from the taught spot)."""
    files = sorted(f for f in glob.glob(str(out / "*_wrist_pre_close.jpg")) if f not in before)
    if not files:
        return {}
    img = cv2.imread(files[-1])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 80)).astype(np.uint8)  # convention: green
    n, _, st, _ = cv2.connectedComponentsWithStats(green)
    if n < 2:
        return {}
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h = st[i][:4]
    rows, cols = img.shape[:2]
    b = [x / cols, y / rows, (x + w) / cols, (y + h) / rows]
    g = sk.geom.grasp_box
    return {"across_u": round(b[2] - g[2], 3),
            "along_mm": round(31.8 * ((b[1] + b[3]) / 2 - (g[1] + g[3]) / 2) / (b[3] - b[1]), 1)}  # convention: the brick's 31.8 mm


def place_at(sk: Skills, xy) -> Result:
    """The desk put-down (actions.put_down) over a given spot."""
    let_go = actions.hang(sk) + prm.PLACE_CLEARANCE_M.value
    for step in (lambda: sk.move("arm", xy=xy, height=prm.HOVER_HEIGHT_M.value),
                 lambda: sk.move("arm", height=let_go + prm.PUT_DOWN_FREE_M.value),
                 lambda: sk.move("arm", height=let_go, until_contact=True),
                 lambda: actions.release(sk),
                 lambda: sk.move("arm", height=prm.HOVER_HEIGHT_M.value)):
        r = step()
        if not r.ok:
            return r
    return Result(True)


def trials(sk: Skills, log: Log, n: int, ring=(0.16, 0.21)) -> None:
    rng = random.Random(SEED)
    spots = [(rng.uniform(*ring), math.radians(rng.uniform(-30, 30))) for _ in range(n)]  # convention: the ring's angles
    rows = []
    for k, (rad, a) in enumerate(spots):
        before = set(glob.glob(str(log.out / "*_wrist_pre_close.jpg")))
        t0 = time.time()
        r = chains.pick(sk, OBJ)
        evs = events(log, t0)
        servo = [e for e in evs if e.get("ev") == "servo"]
        last = servo[-1] if servo else {}
        short = (np.array(last["tcp_meas"]) - np.array(last["tcp_cmd"])) * 1000 if last.get("tcp_meas") else None
        row = {"trial": k + 1, "ok": r.ok, "failed": r.data.get("failed"), "reason": r.reason,
               "s": round(time.time() - t0), "looks": len(servo),
               "last_look_short_mm": None if short is None else [round(float(v), 1) for v in short],
               "contacts": [e.get("above_floor_m") for e in evs if e.get("ev") == "land_contact"],
               **pre_close(sk, log.out, before)}
        if sk.held():
            spot = (rad * math.cos(a), rad * math.sin(a))
            p = place_at(sk, spot)
            row.update(placed_at=[round(v, 3) for v in spot], placed=p.ok or p.reason)
            if not p.ok:
                sk.robot.gripper(30.0)  # convention: open
        sk.arm.reset()
        sk.roll, sk.grasp_plan = 0.0, None
        sk.seen.clear()
        row["heavy"] = heavy(sk)
        rows.append(row)
        log.ev("trial", **row)
        print(json.dumps(row), flush=True)
        if not r.ok and r.data.get("failed") in ("hover", "reach") and "no " in r.reason:
            print("the brick isn't in view: stopping")
            break
    (log.out / "trials.json").write_text(json.dumps(rows, indent=1))
    print(f"{sum(x['ok'] for x in rows)} of {len(rows)} picks held; log {log.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["probe", "contact", "trials"])
    ap.add_argument("--i", type=int, required=True, help="the executor's --i-coefficient (a label)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ring", type=float, nargs=2, default=[0.16, 0.21], help="the put-down spots' reach (m)")
    args = ap.parse_args()
    log = Log(paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + f"-igain-{args.mode}-i{args.i}"))
    log.ev("experiment", mode=args.mode, i_coefficient=args.i, joints=list(HEAVY))
    with Robot() as robot:
        arm = Arm(robot)
        sk = Skills(robot, arm, Geometry.load(), log, main=LlamaCpp("http://127.0.0.1:8081"),
                    fast=LlamaCpp("http://127.0.0.1:8082", "gemma4-e2b"))
        try:
            {"probe": lambda: probe(sk, log), "contact": lambda: contact(sk, log),
             "trials": lambda: trials(sk, log, args.n, tuple(args.ring))}[args.mode]()
        finally:
            arm.reset()
    print("log", log.out)
