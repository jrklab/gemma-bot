"""Phase 3 of docs/simulation.md: does Gemma find the simulated brick and bowl as it finds the
real ones? Against the sim executor (so101-sim-server); the arm only moves to the hover once.

    GEMMA_BOT_ROBOT=so101_sim uv run python tools/sim_find_rates.py [--n 20] [--seed 1117]

Each scene (seeded): the brick somewhere in the hover's view, turned at random; the bowl in view
in about half, else set far off. From the hover (centre, 7 cm), the brain's own find:
- the brick: first sight (a fresh Skills: the main model), then again (tracking: the fast model
  answers first, its box checked against the colour);
- the bowl: first sight, whether it's in view or not (out of view, a box is a false sighting).
A box counts as right when it holds the object's true centre, projected through the camera
model; the truth from GET /v1/sim/truth. Everything goes to runs/<time>-sim-find.
"""

from __future__ import annotations

import argparse
import datetime
import json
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

BRICK, BOWL = "dark green block", "grey paper bowl"  # what the owner calls them
SIM_BRICK, SIM_BOWL = "dark green brick", "grey paper bowl"  # their names in the scene
HOVER = (0.20, 0.0, 0.07)  # convention: the hover over the reach point (robot.toml), TCP z


def sim(robot: Robot, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(robot.url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=5).read())


def pixel(arm: Arm, geom: Geometry, robot: Robot, xyz) -> tuple[float, float] | None:
    """A world point in the wrist image (fractions), through the camera model; None behind it."""
    cam = arm.calib.fk(robot.status()["joints"]) @ geom.cams.T_tcp_cam
    p = np.linalg.inv(cam) @ np.append(xyz, 1.0)
    if p[2] <= 0:
        return None
    u, v = (geom.cams.wrist.K @ (p[:3] / p[2]))[:2]  # the sim's lens: no distortion
    return u / 640, v / 480  # convention: the wrist frame's size


def holds(box, uv) -> bool:
    return bool(uv is not None and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3])


def on_disc(box, centre, rim) -> bool:
    """The box's middle within the bowl's projected disc (its centre is often out of the frame)."""
    if centre is None or rim is None:
        return False
    mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    return bool(float(np.hypot(*((mid - centre) * [640, 480]))) <= float(np.hypot(*((np.array(rim) - centre) * [640, 480]))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1117)
    ap.add_argument("--url", default=None, help="the sim executor (default: configs/so101_sim's, :8001)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    log = Log(paths.RUNS / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-sim-find"))
    main_llm, fast_llm = LlamaCpp("http://127.0.0.1:8081"), LlamaCpp("http://127.0.0.1:8082", "gemma4-e2b")
    rows = []
    with Robot(url=args.url) as robot:
        arm = Arm(robot)
        geom = Geometry.load()
        arm.move_direct(HOVER, pitch_deg=90.0)
        for k in range(args.n):
            bx, by_, yaw = rng.uniform(0.185, 0.225), rng.uniform(-0.03, 0.03), rng.uniform(-90, 90)
            bowl_in = rng.random() < 0.5
            wx, wy = (0.05, -0.25)
            while bowl_in:  # in view, its rim clear of the brick (they overlapped, the brick tipped)
                wx, wy = rng.uniform(0.17, 0.23), rng.choice([-1, 1]) * rng.uniform(0.07, 0.09)
                if np.hypot(wx - bx, wy - by_) > 0.055 + 0.02:  # convention: the bowl's radius and the brick's half length
                    break
            sim(robot, "/v1/sim/place", {"name": SIM_BOWL, "x": wx, "y": wy})
            sim(robot, "/v1/sim/place", {"name": SIM_BRICK, "x": bx, "y": by_, "yaw_deg": yaw})
            time.sleep(0.5)
            truth = sim(robot, "/v1/sim/truth")["objects"]
            brick_uv = pixel(arm, geom, robot, truth[SIM_BRICK]["xyz"])
            w = truth[SIM_BOWL]["xyz"]
            bowl_uv = pixel(arm, geom, robot, [w[0], w[1], 0.025])  # convention: its rim's plane (2.5 cm)
            rim_uv = pixel(arm, geom, robot, [w[0] + 0.055, w[1], 0.025])  # convention: its radius
            bowl_seen = bowl_in
            sk = Skills(robot, arm, geom, log, main=main_llm, fast=fast_llm)
            first = sk.find(BRICK)
            again = sk.find(BRICK) if first is not None else None
            bowl = Skills(robot, arm, geom, log, main=main_llm, fast=fast_llm).find(BOWL)
            row = {"scene": k + 1, "brick": [round(bx, 3), round(by_, 3), round(yaw)], "bowl_in_view": bowl_seen,
                   "brick_first": None if first is None else {"by": first.by, "right": holds(first.box, brick_uv)},
                   "brick_again": None if again is None else {"by": again.by, "right": holds(again.box, brick_uv)},
                   "bowl": None if bowl is None else {"by": bowl.by, "right": bowl_seen and on_disc(bowl.box, np.array(bowl_uv), rim_uv)}}
            rows.append(row)
            log.ev("sim_find", **row)
            print(json.dumps(row), flush=True)
        try:
            arm.reset()
        except Exception as e:  # the session may have lapsed; the counts stand
            print("couldn't fold the arm:", e)
    n = len(rows)
    first_ok = sum(bool(r["brick_first"] and r["brick_first"]["right"]) for r in rows)
    again_ok = sum(bool(r["brick_again"] and r["brick_again"]["right"]) for r in rows)
    in_view = [r for r in rows if r["bowl_in_view"]]
    out_view = [r for r in rows if not r["bowl_in_view"]]
    print(f"\nbrick, first sight (main): {first_ok} of {n} boxed right; "
          f"missed {sum(r['brick_first'] is None for r in rows)}, wrong box {sum(bool(r['brick_first'] and not r['brick_first']['right']) for r in rows)}")
    print(f"brick, tracked (fast first): {again_ok} of {sum(r['brick_again'] is not None or r['brick_first'] is not None for r in rows)} right; "
          f"answered by {sorted({r['brick_again']['by'] for r in rows if r['brick_again']})}")
    print(f"bowl in view: found {sum(r['bowl'] is not None for r in in_view)} of {len(in_view)}, "
          f"right {sum(bool(r['bowl'] and r['bowl']['right']) for r in in_view)}")
    print(f"bowl out of view: false sightings {sum(r['bowl'] is not None for r in out_view)} of {len(out_view)}")
    (log.out / "find_rates.json").write_text(json.dumps(rows, indent=1))
    print("log", log.out)


if __name__ == "__main__":
    main()
