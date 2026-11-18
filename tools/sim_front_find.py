"""Phase 3 of LeKiwi's sim (docs/simulation.md): how Gemma finds the room's objects through the
simulated front camera, by distance, and how far off the brain's range from its box is. Against
the LeKiwi sim's executor (lekiwi-sim-server, :8004); nothing moves but the sim's objects.

    GEMMA_BOT_ROBOT=lekiwi_sim uv run python tools/sim_front_find.py [--n 36] [--seed 1118]

Each trial (seeded): one of the tennis ball, the red brick and the paper bowl set down 0.3-1.2 m
ahead within +/-20 deg, everything else in the room set behind the robot; then the brain's own find on the front camera:
first sight (a fresh Skills: the main model) and again (tracking: the fast model first). A box is
right when it holds the object's true centre, projected through the camera model. Its range is
the brain's (geometry.front_point of the box's bottom middle, as the approach measures it),
against the true distance to the object's near side. Everything goes to runs/<time>-sim-front-find.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import time
import urllib.request

import numpy as np

from gemma_bot.brain import paths
from gemma_bot.brain.common.arm import Arm
from gemma_bot.brain.common.gemma import LlamaCpp
from gemma_bot.brain.common.robot import Robot
from gemma_bot.brain.common.runlog import Log
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.primitives import Skills

# (what the owner calls it, its name in the scene, its half depth along the line of sight (m),
# its centre's height (m)): the near side is where the box's bottom meets the floor.
OBJECTS = [("tennis ball", "tennis ball", 0.032, 0.032), ("red brick", "red brick", 0.012, 0.0057),
           ("paper bowl", "paper bowl", 0.0475, 0.03)]
AWAY_X, AWAY_STEP_Y = -1.1, 0.3  # convention: everything not being looked for, in a row behind the robot
BANDS = ((0.3, 0.6), (0.6, 0.9), (0.9, 1.2))


def sim(url: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=1118)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    log = Log(paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-sim-front-find"))
    main_llm, fast_llm = LlamaCpp("http://127.0.0.1:8081"), LlamaCpp("http://127.0.0.1:8082", "gemma4-e2b")
    rows = []
    with Robot() as robot:
        url = robot.url
        arm = Arm(robot)
        geom = Geometry.load()
        sim(url, "/v1/sim/place", {"name": "robot", "x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        # Everything in the room behind the robot (the marked box ahead hid the objects, Nov 18).
        names = list(sim(url, "/v1/sim/truth")["objects"])
        away = {n: (AWAY_X, (i - len(names) / 2) * AWAY_STEP_Y) for i, n in enumerate(names)}
        for name, (x, y) in away.items():
            sim(url, "/v1/sim/place", {"name": name, "x": x, "y": y})
        for k in range(args.n):
            said, scene_name, half_depth, centre_z = OBJECTS[k % len(OBJECTS)]
            band = BANDS[(k // len(OBJECTS)) % len(BANDS)]
            dist, bearing = rng.uniform(*band), math.radians(rng.uniform(-20, 20))
            # The distance from the front camera (the arm frame's camera position) to the near side.
            cam = geom.cams.T_base_cam[:3, 3]
            tc = np.array(geom.cams.turn_centre)
            cx = cam[0] + (dist + half_depth) * math.cos(bearing)
            cy = cam[1] + (dist + half_depth) * math.sin(bearing)
            # The room's frame: the robot's turn centre at its origin, facing +x.
            sim(url, "/v1/sim/place", {"name": scene_name, "x": cx - tc[0], "y": cy - tc[1], "yaw_deg": rng.uniform(-90, 90)})
            time.sleep(0.4)
            truth = sim(url, "/v1/sim/truth")["objects"][scene_name]["xyz"]
            p_arm = np.array([truth[0] + tc[0], truth[1] + tc[1], geom.floor_seen_z + centre_z])
            pc = np.linalg.inv(geom.cams.T_base_cam) @ np.append(p_arm, 1)
            uv = (geom.cams.front.K @ (pc[:3] / pc[2]))[:2] / [640, 480]  # convention: the frame's size
            true_range = float(np.hypot(*(p_arm[:2] - cam[:2]))) - half_depth
            sk = Skills(robot, arm, geom, log, main=main_llm, fast=fast_llm)
            row = {"trial": k + 1, "object": said, "band_m": list(band), "true_range_m": round(true_range, 3)}
            for look in ("first", "again"):
                det = sk.find(said, "front") if look == "first" or row.get("first") else None
                if det is None:
                    row[look] = None
                    continue
                b = det.box
                near = geom.front_point(((b[0] + b[2]) / 2, b[3]))
                rng_m = None if near is None else float(np.hypot(*(near[:2] - cam[:2])))
                row[look] = {"by": det.by, "right": bool(b[0] <= uv[0] <= b[2] and b[1] <= uv[1] <= b[3]),
                             "range_m": None if rng_m is None else round(rng_m, 3),
                             "range_err_mm": None if rng_m is None else round(1000 * (rng_m - true_range))}
            sim(url, "/v1/sim/place", {"name": scene_name, "x": away[scene_name][0], "y": away[scene_name][1]})
            rows.append(row)
            log.ev("sim_front_find", **row)
            print(json.dumps(row), flush=True)
    (log.out / "front_find.json").write_text(json.dumps(rows, indent=1))
    print("\n| object | band (m) | first sight right | tracked right | range error, first (mm) |\n|---|---|---|---|---|")
    for said, *_ in OBJECTS:
        for band in BANDS:
            rs = [r for r in rows if r["object"] == said and r["band_m"] == list(band)]
            if not rs:
                continue
            first = sum(bool(r["first"] and r["first"]["right"]) for r in rs)
            again = sum(bool(r["again"] and r["again"]["right"]) for r in rs)
            errs = [r["first"]["range_err_mm"] for r in rs if r["first"] and r["first"]["range_err_mm"] is not None]
            print(f"| {said} | {band[0]}-{band[1]} | {first} of {len(rs)} | {again} of {len(rs)} | {errs} |")
    print("log", log.out)


if __name__ == "__main__":
    main()
