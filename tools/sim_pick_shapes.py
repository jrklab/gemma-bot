"""How general the desk arm's pick is: objects of other shapes (a marker pen, a pencil, an eraser,
a brick on its side; configs/so101_sim/scenes/shapes.toml), each set down at seeded spots in
reach and picked by the skills, judged by the sim's truth. Against a sim executor of its own:

    uv run so101-sim-server --port 8004 --no-recording --scene configs/so101_sim/scenes/shapes.toml
    GEMMA_BOT_ROBOT=so101_sim uv run python tools/sim_pick_shapes.py --n 5 [--seed 1121] [--url http://127.0.0.1:8004]

Each trial: every object parked out of reach, one set down 15-23 cm out within +/-35 deg, turned at
random, then `run-skills pick "<name>" --no-drive`, exactly as on the desk. Picked when, with the
arm folded after it, the object is held well off the table (PICKED_UP_M above where it rested).
Everything goes to runs/<time>-sim-shapes (trials.json, a table in summary.md); each trial's own
run log is named there.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from gemma_bot.brain.common.runlog import run_dir

REPO = Path(__file__).resolve().parents[1]
PICKED_UP_M = 0.02  # convention: held this far above where it rested, after the fold, is picked
PARK_X_M = 0.45  # convention: out of the arm's reach (~23 cm) and of the hover's view
TRIAL_TIMEOUT_S = 300
SETTLE_S = 0.5  # convention: a set-down object comes to rest within this


def call(url: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def spot(rng: random.Random) -> tuple[float, float, float]:
    r, a = rng.uniform(0.15, 0.23), math.radians(rng.uniform(-35, 35))  # convention: the desk's pick ring
    return round(r * math.cos(a), 3), round(r * math.sin(a), 3), round(rng.uniform(-90, 90))


def trial(url: str, name: str, names: list[str], xyyaw, out: Path, keep: tuple[str, ...] = (), small: bool = False) -> dict:
    for i, other in enumerate(n for n in names if n != name and n not in keep):
        call(url, "/v1/sim/place", {"name": other, "x": PARK_X_M, "y": -0.3 + 0.2 * i, "yaw_deg": 0})
    x, y, yaw = xyyaw
    call(url, "/v1/sim/place", {"name": name, "x": x, "y": y, "yaw_deg": yaw})
    time.sleep(SETTLE_S)
    rest = call(url, "/v1/sim/truth")["objects"][name]
    env = {**os.environ, "GEMMA_BOT_ROBOT": "so101_sim", "GEMMA_BOT_EXECUTOR_URL": url}
    t0 = time.time()
    try:
        p = subprocess.run(["uv", "run", "run-skills", "pick", name, "--no-drive", *(["--small"] if small else [])], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=TRIAL_TIMEOUT_S, stdin=subprocess.DEVNULL)
        text = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or b"").decode() + "\nTIMEOUT"
    s = round(time.time() - t0)
    end = call(url, "/v1/sim/truth")["objects"][name]
    lifted = end["xyz"][2] - rest["xyz"][2]
    log = re.search(r"^log (\S+)", text, re.M)
    run = Path(log.group(1)) if log else None
    events = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()] if run and (run / "log.jsonl").exists() else []
    grip = next((e for e in reversed(events) if e.get("ev") == "grip"), {})
    plan = next((e for e in events if e.get("ev") == "grasp_plan"), {})
    width = next((e for e in events if e.get("ev") == "grasp_width"), {})
    result = next((e for e in reversed(events) if e.get("ev") == "result"), None)
    return {
        "object": name, "at": [x, y, yaw], "rest_z_mm": round(rest["xyz"][2] * 1000, 1),
        "picked": lifted >= PICKED_UP_M, "lifted_mm": round(lifted * 1000, 1), "end_tilt_deg": end["tilt_deg"],
        "brain_says": None if result is None else bool(result.get("ok")),
        "reason": "" if result is None else result.get("reason") or "",
        "grip_mm": grip.get("mm"), "held": grip.get("held"),
        "planned_round": plan.get("round"), "planned_height_mm": None if plan.get("height_m") is None else round(plan["height_m"] * 1000, 1),
        "measured_extent_mm": width.get("extent_mm"),
        "looks": sum(1 for e in events if e.get("ev") == "find"), "s": s, "run": run.name if run else None,
        "timeout": "TIMEOUT" in text,
    }


def summary(rows: list[dict]) -> str:
    out = ["# Sim pick of other shapes", ""]
    for name in dict.fromkeys(r["object"] for r in rows):
        rs = [r for r in rows if r["object"] == name]
        agree = sum(r["brain_says"] == r["picked"] for r in rs)
        out.append(f"- **{name}**: {sum(r['picked'] for r in rs)} of {len(rs)} picked (the brain agreed in {agree})")
    out += ["", "| object | at (x, y, yaw) | picked | lifted | brain | grip | planned height | looks | s | why | run |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['object']} | {r['at']} | {'yes' if r['picked'] else '**no**'} | {r['lifted_mm']} mm | "
                   f"{r['brain_says']} | {r['grip_mm']} mm | {r['planned_height_mm']} mm | {r['looks']} | {r['s']} | "
                   f"{r['reason'] or ('timeout' if r['timeout'] else '')} | `{r['run']}` |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5, help="trials per object")
    ap.add_argument("--seed", type=int, default=1121)
    ap.add_argument("--url", default="http://127.0.0.1:8004")
    ap.add_argument("--small", action="store_true", help="every model role on the fast model (E2B): plan-brain/run-skills --small")
    ap.add_argument("--objects", nargs="*", default=None, help="these only (default: every object in the scene)")
    ap.add_argument("--keep", nargs="*", default=[], help="left where the scene puts them, not parked or picked (a card under the pick ring)")
    args = ap.parse_args()
    names = list(call(args.url, "/v1/sim/truth")["objects"])
    chosen = args.objects or [n for n in names if n not in args.keep]
    out = run_dir(REPO / "runs", "sim-shapes")
    rng = random.Random(args.seed)
    rows = []
    for k in range(args.n):
        for name in chosen:
            r = trial(args.url, name, names, spot(rng), out, tuple(args.keep), args.small)
            rows.append(r)
            print(f"{k + 1}/{args.n} {name}: {'picked' if r['picked'] else 'NOT picked'} (lifted {r['lifted_mm']} mm, "
                  f"brain {r['brain_says']}, {r['reason'] or 'ok'}) {r['run']}", flush=True)
            (out / "trials.json").write_text(json.dumps(rows, indent=1))
            (out / "summary.md").write_text(summary(rows))
    print(f"out {out}")


if __name__ == "__main__":
    main()
