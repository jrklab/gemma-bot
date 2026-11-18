"""The desk arm's landing limit (Nov 17): empty-jaw landings straight ahead at increasing reach,
as actions.land does them (freely down to the last look height, then the contact-watched descent
to GRASP_LIFT_M), each recorded with the watch's gap trace. A robot script, not a test.

    GEMMA_BOT_ROBOT=so101_desk uv run python tools/far_landings.py look
    GEMMA_BOT_ROBOT=so101_desk uv run python tools/far_landings.py land --label i0 [--radii 0.21 0.22 0.23 0.24] [--n 2]

look: the hover over the middle of the strip, one wrist frame (check the table is clear).
The executor holds the integral gain (so101-desk-server --i-coefficient); --label only names the run.
"""

from __future__ import annotations

import argparse
import datetime
import threading
import time

import numpy as np

from gemma_bot.brain import params as prm, paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.common.runlog import Log
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Skills

OBJ = "dark green block"  # its height sets the last look height, as in a pick


def slope(trace) -> float | None:
    """The gap's drift (mm/s) over the trace's middle half: flat for a free descent."""
    if not trace or len(trace) < 4:
        return None
    a, b = trace[len(trace) // 4], trace[3 * len(trace) // 4]
    return round((b[1] - a[1]) / ((b[0] - a[0]) or 1), 1)


JOINTS = ("arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex")


def lags(sk: Skills) -> dict:
    """Each joint's measured angle less its commanded one (deg)."""
    st = sk.robot.status()
    t = st.get("targets") or {}
    return {j: round(st["joints"][j] - t[j], 2) for j in JOINTS if j in t}


def sampled(sk: Skills, fn, hz: float = 20.0):
    """fn() while the joints' lags are sampled: (fn's result, [(s, lags)])."""
    out, stop, t0 = [], threading.Event(), time.time()

    def poll():
        while not stop.is_set():
            out.append((round(time.time() - t0, 2), lags(sk)))
            time.sleep(1 / hz)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    try:
        return fn(), out
    finally:
        stop.set()
        th.join()


def land_at(sk: Skills, log: Log, r: float, k: int, seq: list[str]) -> dict:
    row = {"r": r, "k": k, "steps": seq}
    steps = [lambda: sk.move("arm", xy=(r, 0.0), height=prm.HOVER_HEIGHT_M.value, roll=0.0),
             lambda: sk.move("arm", height=sk.final_look_height(OBJ))]
    for tok in seq:
        # m<mm>: a move_measured step along the heading; d<mm>: a plain one (the pick's last
        # look, runs 20261117T090939, T091138: "m7,d-5", a centring step then the room step)
        mm = float(tok[1:]) / 1000
        steps.append((lambda v=mm: sk.move_measured((v, 0.0))) if tok[0] == "m" else (lambda v=mm: sk.move("arm", delta=(v, 0.0, 0.0))))
    for step in steps:
        res = step()
        if not res.ok:
            return {**row, "refused": res.reason}
    start_sag = round(1000 * (sk.tcp()[2] - sk.cmd_tcp()[2]), 1)  # measured below commanded: negative
    before = lags(sk)
    res, series = sampled(sk, lambda: sk.move("arm", height=prm.GRASP_LIFT_M.value, until_contact=True))
    d = res.data or {}
    row["joint_lag_before"] = before
    row["joint_lag_series"] = series
    tips = sk.height()
    row.update(ok=res.ok, contact=d.get("contact"), detector=d.get("detector"),
               contact_above_mm=None if not d.get("contact") else round(1000 * (d["contact_z"] - d["floor"]), 1),
               tips_mm=round(1000 * tips, 1), start_sag_mm=start_sag, free_gap_mm=d.get("free_gap_mm"),
               gap_first=d["gap_trace"][0][1] if d.get("gap_trace") else None,
               gap_last=d["gap_trace"][-1][1] if d.get("gap_trace") else None,
               drift_mm_s=slope(d.get("gap_trace")))
    clean = res.ok and not d.get("contact") or (d.get("contact") and row["contact_above_mm"] < 1000 * prm.GRASP_LIFT_M.value + 3)  # convention: within 3 mm of the target is the table
    row["clean"] = bool(clean)
    sk.move("arm", height=prm.HOVER_HEIGHT_M.value)
    log.ev("far_landing", **row)
    print({k: v for k, v in row.items() if k != "joint_lag_series"}, flush=True)
    if series:
        first, last = series[0][1], series[-1][1]
        print("   joint lag (deg) start -> end:", {j: (first.get(j), last.get(j)) for j in JOINTS}, flush=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["look", "land"])
    ap.add_argument("--label", default="i0")
    ap.add_argument("--radii", type=float, nargs="+", default=[0.21, 0.22, 0.23, 0.24])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--steps", default="", help="steps at the look height before the descent, e.g. m7,d-5 (the pick's)")
    args = ap.parse_args()
    log = Log(paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + f"-far-landings-{args.mode}-{args.label}"))
    with Robot() as robot:
        arm = Arm(robot)
        sk = Skills(robot, arm, Geometry.load(), log, main=None, fast=None)
        try:
            if args.mode == "look":
                mid = float(np.mean(args.radii))
                sk.move("arm", xy=(mid, 0.0), height=prm.HOVER_HEIGHT_M.value, roll=0.0)
                sk.frame("wrist", "strip")  # saved in the run's folder
            else:
                seq = [t for t in args.steps.split(",") if t]
                rows = [land_at(sk, log, r, k, seq) for r in args.radii for k in range(args.n)]
                for r in args.radii:
                    rs = [x for x in rows if x["r"] == r]
                    print(f"{100 * r:.0f} cm: {sum(x.get('clean', False) for x in rs)}/{len(rs)} clean; "
                          f"start sag {[x.get('start_sag_mm') for x in rs]} mm; drift {[x.get('drift_mm_s') for x in rs]} mm/s; stopped {[x.get('contact_above_mm') or x.get('tips_mm') for x in rs]} mm up")
        finally:
            arm.reset()
    print("log", log.out)
