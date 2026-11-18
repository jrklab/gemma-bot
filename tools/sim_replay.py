"""Replay a real LeKiwi run in the simulated LeKiwi and measure where the sim differs, step 2 of
docs/simulation.md's LeKiwi plan. Against the LeKiwi sim's executor and the vision models:

    lekiwi-sim-server                                                    # one terminal (:8004)
    GEMMA_BOT_ROBOT=lekiwi_sim uv run python tools/sim_replay.py runs/<t>-plan [--open-loop]

The run's own commands, in their order: every base move (its asked drive or turn), every arm
goal (a landing as a contact-stop move), the gripper opened to the landing's width, closed where
the run closed it, opened after a release. The wrist roll isn't logged: it follows AngleGoal's
step from each logged angle error, and goes back to 0 at the next move to the reach point.

At each of the run's frames the sim's frame from the same camera, boxed as find() boxes it (the
same model, the same prompt; a wrist box snapped to the object's colour), against the real box.
Before a look the object is set down where the real box puts it (anchored, the default): the
real frame's pixel cast from where the simulated camera is (GET /v1/sim/truth "cameras"), with
the real lens (configs/lekiwi/calib.json, distortion included), onto the object's plane (the
floor for a front box's bottom edge, the ball's centre, the brick's top, the bowl's rim for a
wrist box's middle); a brick turned until its measured angle is the real one. So a box's offset
is the sim's camera, arm and rendering, not the base's drift. --open-loop sets each object down
at its first sighting only: then the offsets also hold how far the replayed base moves drift.

Also compared: the measured TCP at each servo step (FK of the measured joints, sim vs robot), each
base move's odometry, each close's width and load, each landing's contact, and the frames' light
(mean and spread of L*, saturation, sharpness, noise) and the object's colour in its box.

runs/<t>-sim-replay/: replay.json, summary.md, vs_<n>_<cam>_<tag>.jpg (the real frame left with
its box in green, the sim's right with its box in magenta and the real box in thin green), and
the sim's own log.jsonl and frames.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("GEMMA_BOT_ROBOT") != "lekiwi_sim":
    sys.exit("run with GEMMA_BOT_ROBOT=lekiwi_sim: the moves use the sim's geometry")

from gemma_bot.brain import paths  # noqa: E402
from gemma_bot.brain.cameras import Cameras  # noqa: E402
from gemma_bot.brain.common.arm import Arm  # noqa: E402
from gemma_bot.brain.common.gemma import LlamaCpp  # noqa: E402
from gemma_bot.brain.common.robot import Robot  # noqa: E402
from gemma_bot.brain.common.runlog import Log  # noqa: E402
from gemma_bot.brain.common.vision import look_matches, measured_angle_of, sample_look, snap_box  # noqa: E402
from gemma_bot.brain.geometry import Geometry  # noqa: E402
from gemma_bot.brain.goals import AngleGoal  # noqa: E402
from gemma_bot.brain.primitives import Skills  # noqa: E402

REAL_CALIB = REPO / "configs/lekiwi/calib.json"
SCENE = REPO / "configs/lekiwi_sim/scenes/room.toml"
BRICK_TOP_M = 0.0096  # so101_sim/model.py BRICK's body (the studs aside)
BRICK_HALF_DEPTH_M = 0.012  # convention: between its half width (7.9 mm) and half length (15.9)
YAW_PROBE_DEG = 20.0  # convention: the turn that measures how the brick's image angle follows its yaw
PARKED = (-1.2, -1.0)  # convention: behind the robot, out of both cameras' view; 0.3 m apart along y
REACH_XY_TOL_M = 0.001  # convention: a move to the reach point (roll back to 0) within this


def call(url: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def timeline(run: Path) -> list[tuple[float, str, object]]:
    """The run's events and frames in time order (a frame by its file's time: written as taken)."""
    items = [(e["t"], "ev", e) for e in map(json.loads, (run / "log.jsonl").read_text().splitlines())]
    items += [(f.stat().st_mtime, "frame", f) for f in run.glob("[0-9][0-9][0-9]_*.jpg")]
    return sorted(items, key=lambda i: i[0])


def decode(jpeg: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def light(jpeg: bytes, box=None) -> dict:
    """The frame's light: L* mean and spread, saturation, sharpness (the Laplacian's variance),
    noise (the robust spread of what a 3x3 blur takes out); the object's median L*a*b* in the
    middle half of its box."""
    img = decode(jpeg)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    hp = grey - cv2.blur(grey, (3, 3))
    out = {"L": round(float(lab[..., 0].mean() * 100 / 255), 1), "L_sd": round(float(lab[..., 0].std() * 100 / 255), 1),
           "sat": round(float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()), 1),
           "sharp": round(float(cv2.Laplacian(grey, cv2.CV_64F).var()), 1),
           "noise": round(float(np.median(np.abs(hp - np.median(hp))) * 1.4826), 2)}
    if box is not None:
        h, w = grey.shape
        x0, y0, x1, y1 = box
        cx, cy, hw, hh = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h, (x1 - x0) / 4 * w, (y1 - y0) / 4 * h
        patch = lab[int(cy - hh):int(cy + hh) + 1, int(cx - hw):int(cx + hw) + 1].reshape(-1, 3)
        if len(patch):
            out["obj_lab"] = _lab(np.median(patch, axis=0))
        # the floor around it: a ring half the box's size outside it (convention: vision's pad 0.25 each side)
        ring = np.zeros(grey.shape, bool)
        ring[max(0, int(y0 * h - 2 * hh)):int(y1 * h + 2 * hh) + 1, max(0, int(x0 * w - 2 * hw)):int(x1 * w + 2 * hw) + 1] = True
        ring[max(0, int(y0 * h)):int(y1 * h) + 1, max(0, int(x0 * w)):int(x1 * w) + 1] = False
        if ring.any():
            out["floor_lab"] = _lab(np.median(lab[ring], axis=0))
    return out


def _lab(m) -> list[float]:
    """OpenCV's 8-bit L*a*b* as L* 0-100, a*, b*."""
    return [round(float(m[0] * 100 / 255), 1), round(float(m[1] - 128), 1), round(float(m[2] - 128), 1)]


def side_by_side(real: bytes, sim: bytes | None, real_box, sim_box, text: str) -> bytes:
    a = decode(real)
    b = decode(sim) if sim is not None else np.zeros_like(a)
    h, w = a.shape[:2]

    def rect(img, box, colour, thick):
        if box is not None:
            cv2.rectangle(img, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)), colour, thick)

    rect(a, real_box, (0, 220, 0), 2)
    rect(b, real_box, (0, 220, 0), 1)
    rect(b, sim_box, (255, 0, 255), 2)
    out = np.hstack([a, b])
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", out)[1].tobytes()


class Replay:
    def __init__(self, args, run: Path, robot: Robot):
        self.args, self.run, self.robot = args, run, robot
        self.url = robot.url
        self.out = paths.RUNS / (time.strftime("%Y%m%dT%H%M%S") + "-sim-replay")
        self.log = Log(self.out)
        self.arm = Arm(robot)
        self.sk = Skills(robot, self.arm, Geometry.load(), self.log, main=LlamaCpp(args.main_url),
                         fast=LlamaCpp(args.fast_url, "gemma4-e2b"))
        self.lens = Cameras.from_calib(json.loads(REAL_CALIB.read_text())["cameras"]["value"])
        self.scene = {o["name"]: o for o in tomllib.loads(SCENE.read_text())["object"]}
        self.roll, self.roll_kept = 0.0, False
        self.held: str | None = None
        self.target: str | None = None
        self.release_next = False
        self.placed: set[str] = set()
        self.yaw_fitted: set[str] = set()
        self.looks: dict[str, object] = {}
        self.rows: dict[str, list] = {"frames": [], "tcp": [], "base": [], "grip": [], "land": []}
        self.n = 0

    # --- the scene ---

    def setup(self, names: set[str]) -> None:
        """The robot at the room's origin, the arm at rest, the run's objects out of the way until
        their first sighting, the others parked behind the robot."""
        call(self.url, "/v1/sim/place", {"name": "robot", "x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        for k, name in enumerate(sorted(self.scene)):
            call(self.url, "/v1/sim/place", {"name": name, "x": PARKED[0] - (0.4 if name in names else 0.0),
                                              "y": PARKED[1] + 0.3 * k})
        self.arm.reset()
        self.sk.grip("open")

    def anchor(self, obj: str, cam: str, box) -> list[float] | None:
        """The object set down where the real box puts it, seen from where the simulated camera is."""
        o = self.scene.get(obj)
        if o is None or o["kind"] not in ("ball", "brick", "bowl"):
            return None
        truth = call(self.url, "/v1/sim/truth")
        pose = truth["cameras"][cam]
        rot, pos = np.array(pose["R"]), np.array(pose["pos"])
        lens = self.lens.front if cam == "front" else self.lens.wrist
        r_ball = 0.0645 / 2
        if cam == "front":
            uv, z = ((box[0] + box[2]) / 2, box[3]), 0.0
        else:
            uv = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            z = {"ball": r_ball, "brick": BRICK_TOP_M, "bowl": o.get("height", 0.025)}[o["kind"]]
        d = rot @ lens.ray(uv)
        if d[2] >= -1e-6:
            return None
        p = pos + (z - pos[2]) / d[2] * d
        if cam == "front":  # the box's bottom is the near edge: its centre half its depth further
            half = {"ball": r_ball, "brick": BRICK_HALF_DEPTH_M, "bowl": o.get("diameter", 0.11) / 2}[o["kind"]]
            h = d[:2] / np.linalg.norm(d[:2])
            p[:2] += half * h
        yaw = truth["objects"][obj]["yaw_deg"] if obj in truth["objects"] else 0.0
        call(self.url, "/v1/sim/place", {"name": obj, "x": float(p[0]), "y": float(p[1]), "yaw_deg": yaw})
        self.placed.add(obj)
        time.sleep(0.3)  # convention: settled, and a frame rendered after it
        return [round(float(p[0]), 4), round(float(p[1]), 4), yaw]

    # --- the vision ---

    def box(self, jpeg: bytes, obj: str, cam: str, by: str) -> list[float] | None:
        """find()'s box on a sim frame: the same model and prompt; a wrist box snapped."""
        rim = cam == "wrist" and self.scene.get(obj, {}).get("kind") == "bowl"
        prompt = f"the rim of the {obj}" if rim else f"the {obj} on the floor"
        key = f"{cam}:{obj}"
        a = None
        if by == "fast" and key in self.looks:
            a = self.sk.fast.box(jpeg, prompt).value
            if a is None or not look_matches(jpeg, a, self.looks[key])[0]:
                a = None
        if a is None:
            a = self.sk.main.box(jpeg, prompt).value
            if a is None:
                return None
            self.looks[key] = sample_look(jpeg, a)
        return snap_box(jpeg, a, look=self.looks.get(key))[0] if cam == "wrist" else [float(v) for v in a]

    def fit_yaw(self, obj: str, jpeg: bytes, box, real_angle: float) -> tuple[bytes, float | None]:
        """Turn the brick until its measured image angle is the real one (two probes: the angle's
        rate with the yaw, then the turn)."""
        look = self.looks.get(f"wrist:{obj}")
        a0 = measured_angle_of(jpeg, box, look)[0]
        if a0 is None:
            return jpeg, None
        o = call(self.url, "/v1/sim/truth")["objects"][obj]
        call(self.url, "/v1/sim/place", {"name": obj, "x": o["xyz"][0], "y": o["xyz"][1], "yaw_deg": o["yaw_deg"] + YAW_PROBE_DEG})
        time.sleep(0.3)
        a1 = measured_angle_of(self.sk.frame("wrist", "yaw_probe"), box, look)[0]
        if a1 is None or abs(_wrap90(a1 - a0)) < 1.0:
            return jpeg, a0
        yaw = o["yaw_deg"] + YAW_PROBE_DEG * _wrap90(real_angle - a0) / _wrap90(a1 - a0)
        call(self.url, "/v1/sim/place", {"name": obj, "x": o["xyz"][0], "y": o["xyz"][1], "yaw_deg": float(yaw)})
        time.sleep(0.3)
        self.yaw_fitted.add(obj)
        return self.sk.frame("wrist", "look"), None

    # --- the replay ---

    def frame(self, f: Path, find: dict | None) -> None:
        cam, tag = f.stem.split("_", 2)[1:]
        real = f.read_bytes()
        row: dict = {"frame": f.name, "cam": cam, "tag": tag}
        if find is not None:
            row.update(obj=find["obj"], by=find.get("by"), real_box=find.get("box"), real_found=find["found"],
                       real_angle=find.get("angle"))
        obj = None if find is None else find["obj"]
        anchorable = (find is not None and find["found"] and tag == "look" and obj != self.held
                      and (not self.args.open_loop or obj not in self.placed))
        if anchorable:
            row["placed_at"] = self.anchor(obj, cam, find["box"])
        sim = self.sk.frame(cam, tag)
        sim_box = None
        if find is not None and sim is not None:
            sim_box = self.box(sim, obj, cam, find.get("by") or "main")
            if (sim_box is not None and find.get("angle") is not None and anchorable and obj not in self.yaw_fitted
                    and self.scene.get(obj, {}).get("kind") == "brick" and not self.args.open_loop):
                sim2, _ = self.fit_yaw(obj, sim, sim_box, find["angle"])
                if sim2 is not sim:
                    sim = sim2
                    sim_box = self.box(sim, obj, cam, find.get("by") or "main")
            row["sim_box"] = sim_box
            row["sim_found"] = sim_box is not None
            if sim_box is not None and find.get("angle") is not None:
                row["sim_angle"] = measured_angle_of(sim, sim_box, self.looks.get(f"{cam}:{obj}"))[0]
            rb = find.get("box")
            if rb is not None and sim_box is not None:
                px = np.array([640.0, 480.0])
                c_real = np.array([(rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2]) * px
                c_sim = np.array([(sim_box[0] + sim_box[2]) / 2, (sim_box[1] + sim_box[3]) / 2]) * px
                row["centre_px"] = (c_sim - c_real).round(1).tolist()
                row["bottom_px"] = round(float((sim_box[3] - rb[3]) * 480), 1)
                row["size_ratio"] = [round((sim_box[2] - sim_box[0]) / max(rb[2] - rb[0], 1e-6), 2),
                                     round((sim_box[3] - sim_box[1]) / max(rb[3] - rb[1], 1e-6), 2)]
        row["light_real"] = light(real, find.get("box") if find else None)
        if sim is not None:
            row["light_sim"] = light(sim, sim_box)
        self.n += 1
        text = f"{f.name}  {obj or ''}  real | sim" + (f"  d={row.get('centre_px')} px" if "centre_px" in row else "")
        (self.out / f"vs_{self.n:03d}_{cam}_{tag}.jpg").write_bytes(side_by_side(real, sim, row.get("real_box"), sim_box, text))
        self.rows["frames"].append(row)

    def event(self, e: dict) -> bool:
        """One logged event replayed; False to stop."""
        ev = e["ev"]
        if ev == "grasp_plan":
            self.target = e["obj"]
        elif ev == "servo":
            tcp = self.sk.tcp()
            self.rows["tcp"].append({"goal": e["goal"], "real": e["tcp_meas"], "sim": tcp.round(4).tolist(),
                                     "d_mm": ((tcp - np.array(e["tcp_meas"])) * 1000).round(1).tolist()})
            if e["goal"] == "AngleGoal" and not e["done"]:
                self.roll = AngleGoal().step(np.array(e["err"]), self.sk)["roll"]
                self.sk.roll = self.roll
                self.roll_kept = True
        elif ev == "move" and e["part"] == "base":
            r = self.sk.move("base", delta=e["delta"], roll=e["turn"]) if e["delta"] is not None else self.sk.move("base", roll=e["turn"])
            self.rows["base"].append({"asked": e["delta"] if e["delta"] is not None else e["turn"], "real": e["moved"],
                                      "sim": r.data.get("moved") if r.ok else r.reason})
        elif ev == "move" and e["part"] == "arm":
            g = e["goal"]
            at_reach = abs(g[0] - 0.25) < REACH_XY_TOL_M and abs(g[1]) < REACH_XY_TOL_M  # convention: REACH_POINT_X_M
            if at_reach and not self.roll_kept:
                self.roll = 0.0
            self.roll_kept = False
            landing = "gap_trace" in e or e.get("contact")
            r = self.sk.move("arm", xy=(g[0], g[1]), height=g[2] - e["floor"], roll=self.roll, until_contact=bool(landing))
            if landing:
                self.rows["land"].append({"goal_z": g[2], "real": e.get("contact_z") if e.get("contact") else None,
                                          "sim": r.data.get("contact_z") if r.ok and r.data.get("contact") else (None if r.ok else r.reason)})
            if self.release_next:
                self.sk.grip("open")
                self.held, self.release_next = None, False
        elif ev == "land_start":
            self.sk.grip("open", width=e["gripper_mm"])
        elif ev == "grip" and e.get("how") == "close":
            r = self.sk.grip("close")
            self.rows["grip"].append({"obj": self.target, "real": {k: e.get(k) for k in ("held", "mm", "load")},
                                      "sim": {"held": r.data.get("held"), "mm": r.data.get("mm"), "load": r.data.get("load")}})
            if r.data.get("held") or e.get("held"):
                self.held = self.target
        elif ev == "place_height" and e.get("which") == "release":
            self.release_next = True
        elif ev == "result":
            return False
        return True

    def go(self) -> None:
        items = timeline(self.run)
        names = {i[2]["obj"] for i in items if i[1] == "ev" and i[2]["ev"] == "find"}
        self.setup(names)
        for k, (_, kind, x) in enumerate(items):
            if kind == "frame":
                nxt = next((i for i in items[k + 1:] if i[1] == "frame" or (i[1] == "ev" and i[2]["ev"] == "find")), None)
                find = nxt[2] if nxt is not None and nxt[1] == "ev" else None
                self.frame(x, find)
            elif not self.event(x):
                break
        self.arm.reset()
        (self.out / "replay.json").write_text(json.dumps({"run": self.run.name, "open_loop": self.args.open_loop, **self.rows}, indent=1))
        (self.out / "summary.md").write_text(summary(self.run.name, self.args.open_loop, self.rows))
        print((self.out / "summary.md").read_text())
        print(f"-> {self.out}")


def _wrap90(a: float) -> float:
    return (a + 90.0) % 180.0 - 90.0


def _med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 1) if v else None


def summary(name: str, open_loop: bool, rows: dict) -> str:
    out = [f"# Sim replay of {name} ({'open loop' if open_loop else 'anchored'})", ""]
    fr = [r for r in rows["frames"] if "real_box" in r]
    for cam in ("front", "wrist"):
        c = [r for r in fr if r["cam"] == cam]
        if not c:
            continue
        both = [r for r in c if "centre_px" in r]
        out += [f"## {cam} finds: {len(c)}", "",
                f"- found by the robot: {sum(bool(r['real_found']) for r in c)}; the sim found "
                f"{sum(bool(r.get('sim_found')) for r in c if r['real_found'])} of those",
                f"- missed by the robot: {sum(not r['real_found'] for r in c)}; the sim found "
                f"{sum(bool(r.get('sim_found')) for r in c if not r['real_found'])} (nothing set down for these: the object "
                "may be out of the real view, and the sim's room isn't the robot's)",
                f"- box centre, sim - real (px, median): u {_med([r['centre_px'][0] for r in both])}, "
                f"v {_med([r['centre_px'][1] for r in both])}; |d| {_med([float(np.hypot(*r['centre_px'])) for r in both])}",
                f"- box size, sim / real (median): w {_med([r['size_ratio'][0] for r in both])}, h {_med([r['size_ratio'][1] for r in both])}",
                f"- bottom edge, sim - real (px, median): {_med([r['bottom_px'] for r in both])}"]
        ang = [r for r in both if r.get("real_angle") is not None and r.get("sim_angle") is not None]
        if ang:
            out.append(f"- brick angle, sim - real (deg, median): {_med([_wrap90(r['sim_angle'] - r['real_angle']) for r in ang])} ({len(ang)})")
        lr, ls = [r["light_real"] for r in c], [r["light_sim"] for r in c if "light_sim" in r]
        for k in ("L", "L_sd", "sat", "sharp", "noise"):
            out.append(f"- {k}: real {_med([x[k] for x in lr])}, sim {_med([x[k] for x in ls])}")
        objs = sorted({r["obj"] for r in both})
        for o in objs:
            a = [r["light_real"].get("obj_lab") for r in both if r["obj"] == o and r["light_real"].get("obj_lab")]
            b = [r["light_sim"].get("obj_lab") for r in both if r["obj"] == o and r["light_sim"].get("obj_lab")]
            if a and b:
                out.append(f"- {o} colour L*a*b* (median): real {[_med(list(x)) for x in zip(*a, strict=True)]}, "
                           f"sim {[_med(list(x)) for x in zip(*b, strict=True)]}")
            a = [r["light_real"].get("floor_lab") for r in both if r["obj"] == o and r["light_real"].get("floor_lab")]
            b = [r["light_sim"].get("floor_lab") for r in both if r["obj"] == o and r["light_sim"].get("floor_lab")]
            if a and b:
                out.append(f"- the floor around the {o} L*a*b* (median): real {[_med(list(x)) for x in zip(*a, strict=True)]}, "
                           f"sim {[_med(list(x)) for x in zip(*b, strict=True)]}")
        out.append("")
    if rows["tcp"]:
        d = np.array([r["d_mm"] for r in rows["tcp"]])
        out += [f"## Measured TCP at the servo steps: {len(d)}", "",
                f"- sim - robot (mm, median): x {np.median(d[:, 0]):.1f}, y {np.median(d[:, 1]):.1f}, z {np.median(d[:, 2]):.1f}", ""]
    if rows["base"]:
        out += ["## Base moves (asked; robot's odometry; sim's)", ""]
        out += [f"- {r['asked']}: {r['real']}; {r['sim']}" for r in rows["base"]]
        out.append("")
    for k, title in (("grip", "Closes"), ("land", "Landings (contact z, m)")):
        if rows[k]:
            out += [f"## {title}", ""] + [f"- {json.dumps(r)}" for r in rows[k]] + [""]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path, help="a real run's folder (runs/<t>-...)")
    p.add_argument("--open-loop", action="store_true", help="set objects down at their first sighting only")
    p.add_argument("--main-url", default="http://127.0.0.1:8081")
    p.add_argument("--fast-url", default="http://127.0.0.1:8082")
    args = p.parse_args()
    with Robot() as robot:
        Replay(args, args.run.resolve(), robot).go()


if __name__ == "__main__":
    main()
