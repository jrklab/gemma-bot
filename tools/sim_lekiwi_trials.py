"""LeKiwi's phase 5 (docs/simulation.md): its two tasks on seeded rooms, under a seeded light,
judged by the truth. Against the LeKiwi sim executor (lekiwi-sim-server, port 8004):

    GEMMA_BOT_ROBOT=lekiwi_sim uv run python tools/sim_lekiwi_trials.py --n 10 [--seed 1118] [--far 0.5]

Each trial:
- The robot back at the room's middle, heading +x; every object back where the room has it
  (room.toml), then the task's two at seeded spots (resampled until neither is within CLEAR_M of
  the other or of the room's objects). A share (--far) of trials start far: the object to pick 0.8-1.2 m off anywhere ahead
  or to the side, and for the brick, the bowl behind the robot. Near: 0.35-0.6 m ahead within
  +/-40 deg.
- The light seeded too (/v1/sim/light): each ceiling light moved up to LIGHT_JITTER_M from its
  grid spot, the lights' and the ambient share within +/-1/3 of the fit's, and each camera's
  exposure target within the robot's frames' range (MEAN_L).
- The owner's command, as on the robot: `plan-brain "<task>"`.

Judged by GET /v1/sim/truth: the ball in the box (its centre within the box's walls, below its
top), or the brick in the bowl (its centre within the rim, below it). From each trial's own run
log: the failed step and why, and the events docs/simulation.md's phase 5 is looking for (a track
started from memory rejected as "jumped"; a full look-round after a far sighting). Everything to
runs/<time>-sim-lekiwi-trials (trials.json, summary.md).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

from gemma_bot.brain.common.runlog import run_dir

REPO = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8004"
ROOM = REPO / "configs" / "lekiwi_sim" / "scenes" / "room.toml"  # the executor's default scene
TASKS = {  # the owner's commands on the robot (runs 20261117T193723-plan, 20261117T195617-plan)
    "ball": ("grab the tennis ball and put it into the box", "tennis ball", "box"),
    "brick": ("pick the red brick and put it into the paper bowl", "red brick", "paper bowl"),
}
BOX_HALF_M = (0.16, 0.09)  # so101_sim/model.py BOX (32 x 18 cm)
BOX_TOP_M = 0.115
BOWL_RIM_R_M, BOWL_TOP_M = 0.0475, 0.063  # configs/lekiwi_sim/scenes/room.toml
CLEAR_M = 0.3  # convention: objects this far apart at least (the box's half length and a margin)
# convention: inside the 3 x 3 m room's walls (model.ROOM_HALF_M 1.5) with room to turn with the arm out (Nov 18
# trial 4: a brick 1.17 m out, the robot turning to the bowl pressed the wrist into the wall: the base blocked)
ROOM_LIMIT_M = 1.0
LIGHT_JITTER_M = 0.5  # convention: each light up to this far from its grid spot
SHARE = 1 / 3  # convention: the light's and the ambient share within +/- this of the fit's
DIFFUSE, AMBIENT = 0.45, 0.6  # so101_sim/model.py ROOM_DIFFUSE, ROOM_AMBIENT
MEAN_L = {"front": (31.0, 42.0), "wrist": (31.0, 42.0)}  # the robot's frames' mean L* range (Nov 14-17)
TRIAL_TIMEOUT_S = 600
DROP_SIDE_M = 0.35  # convention: --drop-after puts the object this far to the robot's left
LIFTED_M = 0.02  # convention: the object this far over where it lay is off the floor (in the jaws)


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def polar(rng: random.Random, r_lo: float, r_hi: float, a_lo: float, a_hi: float) -> tuple[float, float]:
    r, a = rng.uniform(r_lo, r_hi), math.radians(rng.uniform(a_lo, a_hi))
    return r * math.cos(a), r * math.sin(a)


def layout(rng: random.Random, task: str, far: bool, others: dict, lights: list) -> dict:
    """A seeded trial: where the task's two objects go, and the light."""
    _, obj, target = TASKS[task]
    while True:
        o = polar(rng, 0.8, 1.2, -100, 100) if far else polar(rng, 0.35, 0.6, -40, 40)
        if task == "brick" and far:
            t = polar(rng, 0.6, 1.0, 130, 230)  # behind the robot
        elif task == "brick":
            t = polar(rng, 0.4, 0.8, -60, 60)
        else:
            t = polar(rng, 0.5, 1.0, -60, 60)
        rest = [xy for name, xy in others.items() if name not in (obj, target)]
        if all(abs(v) < ROOM_LIMIT_M for v in o + t) and math.dist(o, t) >= CLEAR_M and all(
                math.dist(p, q) >= CLEAR_M for p in (o, t) for q in rest) and math.hypot(*t) > 0.35:
            break
    return {
        "task": task, "far": far,
        obj: [round(o[0], 3), round(o[1], 3), round(rng.uniform(-90, 90))],
        target: [round(t[0], 3), round(t[1], 3), round(rng.uniform(-90, 90)) if target == "box" else 0],
        "light": {
            "xy": [[round(x + rng.uniform(-LIGHT_JITTER_M, LIGHT_JITTER_M), 3), round(y + rng.uniform(-LIGHT_JITTER_M, LIGHT_JITTER_M), 3)]
                   for x, y in lights],
            "diffuse": round(DIFFUSE * rng.uniform(1 - SHARE, 1 + SHARE), 3),
            "ambient": round(AMBIENT * rng.uniform(1 - SHARE, 1 + SHARE), 3),
            "mean_l": {k: round(rng.uniform(*v), 1) for k, v in MEAN_L.items()},
        },
    }


def inside(task: str, truth: dict) -> tuple[bool, float]:
    """Whether the task's object ends in its container, and how far from its centre (m)."""
    _, obj, target = TASKS[task]
    o, t = truth[obj]["xyz"], truth[target]
    dx, dy = o[0] - t["xyz"][0], o[1] - t["xyz"][1]
    off = math.hypot(dx, dy)
    if target == "box":
        yaw = math.radians(t["yaw_deg"])
        u, v = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
        return abs(u) < BOX_HALF_M[0] and abs(v) < BOX_HALF_M[1] and o[2] < BOX_TOP_M, off
    return off < BOWL_RIM_R_M and o[2] < BOWL_TOP_M, off


class Watch:
    """The task's object through a trial (its truth polled): when it left the floor and when, and
    where, it came down again (a drop in the carry; the brain's place check can't tell it from a
    place in: run 20261118T145344-plan)."""

    def __init__(self, obj: str, drop_after_s: float | None = None):
        self.obj, self.lifted_t, self.down = obj, None, []
        self.drop_after_s, self.dropped = drop_after_s, None  # --drop-after: the object taken from the jaws
        self._t0, self._stop = time.monotonic(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        z0 = None
        while not self._stop.wait(0.25):
            try:
                truth = call("/v1/sim/truth")
            except OSError:
                continue
            xyz = truth["objects"][self.obj]["xyz"]
            z0 = xyz[2] if z0 is None else z0
            up = xyz[2] > z0 + LIFTED_M
            if up and self.lifted_t is None:
                self.lifted_t = round(time.monotonic() - self._t0, 1)
            elif (up and self.drop_after_s is not None and self.dropped is None
                  and time.monotonic() - self._t0 - self.lifted_t >= self.drop_after_s):
                # As if it fell: on the floor beside the robot, never ahead, where the target may be
                # (Nov 18: dropped "ahead" while the robot faced the box, it landed in the box).
                r = truth.get("robot") or {"xy": [0.0, 0.0], "heading_deg": 0.0}
                th = math.radians(r["heading_deg"] + 90.0)
                x, y = r["xy"][0] + DROP_SIDE_M * math.cos(th), r["xy"][1] + DROP_SIDE_M * math.sin(th)
                call("/v1/sim/place", {"name": self.obj, "x": x, "y": y})
                self.dropped = {"t": round(time.monotonic() - self._t0, 1), "xy": [round(x, 3), round(y, 3)]}
            elif not up and self.lifted_t is not None and (not self.down or self.down[-1]["up_since"] != self.lifted_t):
                self.down.append({"t": round(time.monotonic() - self._t0, 1), "up_since": self.lifted_t,
                                  "xyz": xyz, "robot": truth.get("robot")})
                self.lifted_t = None

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


def details(run_dir: Path) -> dict:
    ev = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    failed = [e for e in ev if e.get("ev") == "step_result" and not e.get("ok")]
    return {"plan": next((e.get("steps") for e in ev if e.get("ev") == "plan"), None),
            "failures": [f"{e.get('step')}: {e.get('reason')}" for e in failed],
            "jumped": sum(e.get("ev") == "jumped" for e in ev),
            "start_from_memory": sum(e.get("ev") == "start_from_memory" for e in ev),
            "look_rounds": sum(e.get("ev") == "find" and e.get("cam") == "front" for e in ev),
            "retries": sum(e.get("ev") in ("pick_retry", "place_retry", "retry_plan") for e in ev),
            "held": any(e.get("ev") == "grip" and e.get("held") for e in ev),
            "s": round(ev[-1]["t"] - ev[0]["t"]) if ev else None}


def wait_idle(timeout_s: float = 30.0) -> None:
    """Until the executor runs no command: a brain stopped at its timeout can leave its last one
    running, and the next trial's brain is then refused ("busy", Nov 18 near trial 7)."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        st = call("/v1/status")
        if not st.get("command") or st["command"].get("state") != "running":
            return
        time.sleep(0.5)


def trial(k: int, scene: dict, env: dict, room: list[dict], drop_after_s: float | None = None,
          small: bool = False) -> dict:
    goal, obj, target = TASKS[scene["task"]]
    wait_idle()
    call("/v1/sim/place", {"name": "robot", "x": 0.0, "y": 0.0, "yaw_deg": 0.0})
    for o in room:  # every object back where the room has it (the last trial may have moved them)
        call("/v1/sim/place", {"name": o["name"], "x": o["x"], "y": o["y"], "yaw_deg": o.get("yaw_deg", 0.0)})
    for name in (obj, target):
        x, y, yaw = scene[name]
        call("/v1/sim/place", {"name": name, "x": x, "y": y, "yaw_deg": yaw})
    call("/v1/sim/light", scene["light"])
    # Its own process group, all of it stopped on a timeout: killing only uv left the brain running into the
    # next trial, which then lost auto mode to it ("operator took over", Nov 18 trial 9).
    watch = Watch(obj, drop_after_s).__enter__()
    p = subprocess.Popen([str(REPO / ".venv" / "bin" / "plan-brain"), goal, "--robot", URL, *(["--small"] if small else [])],
                         cwd=REPO, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        out = p.communicate(timeout=TRIAL_TIMEOUT_S)[0]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        out = p.communicate(timeout=30)[0] + "\n(timed out)"
    timed_out = out.endswith("(timed out)")
    watch.__exit__()
    log_dir = next((Path(line.split("log:", 1)[1].strip()) for line in out.splitlines() if line.startswith("log:")), None)
    truth = call("/v1/sim/truth")
    done, off = inside(scene["task"], truth["objects"])
    row = {"trial": k, **scene, "brain_says": "SUCCESS" in out, "placed": done, "off_centre_mm": round(1000 * off),
           "run": log_dir.name if log_dir else None, "timed_out": timed_out, "came_down": watch.down,
           "dropped_by_harness": watch.dropped,
           "end": {"robot": truth.get("robot"), **{n: truth["objects"][n]["xyz"] for n in (obj, target)}}}
    if log_dir and (log_dir / "log.jsonl").exists():
        row.update(details(log_dir))
    return row


def summary(rows: list[dict]) -> str:
    lines = [f"# LeKiwi sim trials: {sum(r['placed'] for r in rows)} of {len(rows)} done (by the truth)", ""]
    for task in TASKS:
        for far in (False, True):
            sel = [r for r in rows if r["task"] == task and r["far"] == far]
            if sel:
                lines.append(f"- {task}, {'far' if far else 'near'}: {sum(r['placed'] for r in sel)} of {len(sel)}")
    lines += [f"- The brain's verdict agreed with the truth in {sum(r['placed'] == r['brain_says'] for r in rows)} of {len(rows)}.",
              f"- Tracks from memory rejected as jumped: {sum(r.get('jumped', 0) > 0 for r in rows)} trials; "
              f"tracks started from memory: {sum(r.get('start_from_memory', 0) > 0 for r in rows)}.", "",
              "| # | task | start | done | off centre | front looks | retries | s | failures | run |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['trial']} | {r['task']} | {'far' if r['far'] else 'near'} | {'yes' if r['placed'] else '**no**'} | "
                     f"{r['off_centre_mm']} mm | {r.get('look_rounds', '')} | {r.get('retries', '')} | {r.get('s', '')} | "
                     f"{'; '.join(r.get('failures') or [])} | `{r['run']}` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    global URL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1118)
    ap.add_argument("--far", type=float, default=0.5, help="the share of trials started far")
    ap.add_argument("--task", choices=sorted(TASKS), default=None, help="only this task (default: both, in turn)")
    ap.add_argument("--drop-after", type=float, default=None,
                    help="take the object from the jaws this many seconds after it's lifted (a drop in the carry)")
    ap.add_argument("--url", default=URL, help="the LeKiwi sim executor")
    ap.add_argument("--small", action="store_true", help="every model role on the fast model (E2B): plan-brain --small")
    args = ap.parse_args()
    URL = args.url
    out = run_dir(REPO / "runs", "sim-lekiwi-trials")
    env = {**os.environ, "GEMMA_BOT_ROBOT": "lekiwi_sim", "PYTHONUNBUFFERED": "1"}  # its log line out before a timeout
    room = tomllib.loads(ROOM.read_text())["object"]
    others = {o["name"]: (o["x"], o["y"]) for o in room}
    lights = call("/v1/sim/light", {})["xy"]
    rng = random.Random(args.seed)
    scenes = [layout(rng, args.task or ("ball", "brick")[k % 2], rng.random() < args.far, others, lights) for k in range(args.n)]
    rows = []
    for k, scene in enumerate(scenes, 1):
        try:
            row = trial(k, scene, env, room, args.drop_after, args.small)
        except (OSError, subprocess.TimeoutExpired) as e:
            row = {"trial": k, **scene, "brain_says": False, "placed": False, "off_centre_mm": None, "run": None,
                   "failures": [f"trial: {e}"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
        (out / "trials.json").write_text(json.dumps(rows, indent=1))
        (out / "summary.md").write_text(summary(rows))
    print(summary(rows))
    print("out", out)


if __name__ == "__main__":
    main()
