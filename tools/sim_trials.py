"""Phase 5 of docs/simulation.md: the whole task on seeded scenes, judged by the truth. Against a
sim executor of its own, so the page's driving doesn't move its arm:

    uv run so101-sim-server --port 8003 --no-recording          # one terminal
    GEMMA_BOT_ROBOT=so101_sim uv run python tools/sim_trials.py --n 30 [--seed 1117] [--url http://127.0.0.1:8003]

Each trial: the brick and the bowl set down at seeded spots in reach (the brick 15-23 cm out
within +/-35 deg, turned at random; the bowl 15-21 cm out within +/-40 deg, its rim clear of the
brick), then the owner's command, exactly as on the desk:

    plan-brain "put the dark green block in the grey paper bowl" --height "grey paper bowl=0.025" --robot <url>

Judged by GET /v1/sim/truth, not by the brain: placed when the brick's centre ends inside the
bowl's rim and below it (flat on its floor, or leaning on its wall). Also: how far the pick pushed the brick before it left the table (the truth
polled through the run), the step that failed and why, the pick's landings, the place's
centring looks, the time. Everything goes to runs/<time>-sim-trials (trials.json, a table in
summary.md); each trial's own run log is named there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from gemma_bot.brain.common.runlog import run_dir

REPO = Path(__file__).resolve().parents[1]
TASK = "put the dark green block in the grey paper bowl"
HEIGHT = "grey paper bowl=0.025"  # the owner's (Nov 17)
BRICK, BOWL = "dark green brick", "grey paper bowl"  # their names in the scene
BOWL_RADIUS_M = 0.055  # so101_sim/model.py BOWL (11 cm across)
TABLE_Z_M = 0.008  # convention: the brick's centre this low is on the table (lying: 4.8 mm)
RIM_Z_M = 0.025  # the bowl's height: a brick in it, flat or leaning on its wall, has its centre below
TRIAL_TIMEOUT_S = 420


def call(url: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def layout(rng: random.Random) -> dict:
    """A seeded scene within the desk arm's reach, the bowl's rim clear of the brick."""
    def at(r_lo, r_hi, half_deg):
        r, a = rng.uniform(r_lo, r_hi), math.radians(rng.uniform(-half_deg, half_deg))
        return r * math.cos(a), r * math.sin(a)
    while True:
        bx, by = at(0.15, 0.23, 35)  # convention: the desk's pick ring
        wx, wy = at(0.15, 0.21, 40)  # convention: the bowl's centre within the place's reach (~22 cm)
        if math.hypot(bx - wx, by - wy) > BOWL_RADIUS_M + 0.03:  # convention: the rim clear of the brick
            return {"brick": [round(bx, 3), round(by, 3), round(rng.uniform(-90, 90))], "bowl": [round(wx, 3), round(wy, 3)]}


class Watch:
    """The brick's truth polled through a trial: how far it moved on the table before it rose."""

    def __init__(self, url: str, start_xy):
        self.url, self.start = url, start_xy
        self.pushed_m, self.lifted = 0.0, False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(0.2):
            try:
                b = call(self.url, "/v1/sim/truth")["objects"][BRICK]["xyz"]
            except OSError:
                continue
            if b[2] > TABLE_Z_M:
                self.lifted = True
            elif not self.lifted:
                self.pushed_m = max(self.pushed_m, math.hypot(b[0] - self.start[0], b[1] - self.start[1]))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


def details(run_dir: Path) -> dict:
    """From the trial's own run log: the failed step and its reason, landings, centring looks."""
    ev = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    failed = next((e for e in ev if e.get("ev") == "step_result" and not e.get("ok")), None)
    plan = next((e for e in ev if e.get("ev") == "plan"), {})
    return {"plan": plan.get("steps"), "failed_step": failed and failed.get("step"), "reason": failed and failed.get("reason"),
            "landings": sum(e.get("ev") == "land_start" for e in ev),
            "held": any(e.get("ev") == "grip" and e.get("held") for e in ev),
            "place_looks": sum(e.get("ev") == "over_container" for e in ev),
            "s": round(ev[-1]["t"] - ev[0]["t"]) if ev else None}


def trial(url: str, k: int, scene: dict, env: dict, small: bool = False) -> dict:
    call(url, "/v1/sim/place", {"name": BOWL, "x": scene["bowl"][0], "y": scene["bowl"][1]})
    call(url, "/v1/sim/place", {"name": BRICK, "x": scene["brick"][0], "y": scene["brick"][1], "yaw_deg": scene["brick"][2]})
    time.sleep(0.5)
    with Watch(url, scene["brick"][:2]) as watch:
        p = subprocess.run(["uv", "run", "plan-brain", TASK, "--height", HEIGHT, "--robot", url, *(["--small"] if small else [])], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=TRIAL_TIMEOUT_S)
    out = p.stdout + p.stderr
    log_dir = next((Path(line.split("log:", 1)[1].strip()) for line in out.splitlines() if line.startswith("log:")), None)
    truth = call(url, "/v1/sim/truth")["objects"]
    b, w = truth[BRICK]["xyz"], truth[BOWL]["xyz"]
    off = math.hypot(b[0] - w[0], b[1] - w[1])
    row = {"trial": k, **scene, "brain_says": "SUCCESS" in out,
           "placed": off < BOWL_RADIUS_M and 0.0 < b[2] < RIM_Z_M,
           "off_centre_mm": round(1000 * off), "brick_z_mm": round(1000 * b[2], 1),
           "bowl_moved_mm": round(1000 * math.hypot(w[0] - scene["bowl"][0], w[1] - scene["bowl"][1])),
           "pushed_mm": round(1000 * watch.pushed_m), "run": log_dir.name if log_dir else None}
    if log_dir and (log_dir / "log.jsonl").exists():
        row.update(details(log_dir))
    return row


def summary(rows: list[dict]) -> str:
    n = len(rows)
    placed = sum(r["placed"] for r in rows)
    agree = sum(r["placed"] == r["brain_says"] for r in rows)
    lines = [f"# Sim trials: {placed} of {n} placed (by the truth)", "",
             f"- The brain's own verdict agreed with the truth in {agree} of {n}.",
             f"- Picks held: {sum(bool(r.get('held')) for r in rows)} of {n}; landings per trial: "
             f"{sorted(r.get('landings', 0) for r in rows)}.",
             f"- Time: median {sorted(r.get('s') or 0 for r in rows)[n // 2]} s.", "",
             "| # | brick (x, y, yaw) | bowl (x, y) | placed | off centre | pushed | looks | s | first failure: why | run |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("failed_step"):
            why = f"{'retried after ' if r['brain_says'] else ''}{r.get('failed_step')}: {r.get('reason')}"
        else:
            why = "" if r["placed"] else "(the brain said done)" if r["brain_says"] else ""
        lines.append(f"| {r['trial']} | {r['brick']} | {r['bowl']} | {'yes' if r['placed'] else '**no**'} | {r['off_centre_mm']} mm | "
                     f"{r['pushed_mm']} mm | {r.get('place_looks', '')} | {r.get('s', '')} | {why} | `{r['run']}` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1117)
    ap.add_argument("--url", default="http://127.0.0.1:8003")
    ap.add_argument("--small", action="store_true", help="every model role on the fast model (E2B): plan-brain/run-skills --small")
    args = ap.parse_args()
    out = run_dir(REPO / "runs", "sim-trials")
    env = {**os.environ, "GEMMA_BOT_ROBOT": "so101_sim"}
    rng = random.Random(args.seed)
    scenes = [layout(rng) for _ in range(args.n)]  # all drawn first: trial k's scene doesn't depend on the others
    rows = []
    for k, scene in enumerate(scenes, 1):
        try:
            row = trial(args.url, k, scene, env, args.small)
        except (OSError, subprocess.TimeoutExpired) as e:
            row = {"trial": k, **scene, "brain_says": False, "placed": False, "off_centre_mm": None, "brick_z_mm": None,
                   "bowl_moved_mm": None, "pushed_mm": None, "run": None, "failed_step": "trial", "reason": str(e)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        (out / "trials.json").write_text(json.dumps(rows, indent=1))
        (out / "summary.md").write_text(summary(rows))
    print(summary(rows))
    print("out", out)


if __name__ == "__main__":
    main()
