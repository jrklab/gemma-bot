"""The LeKiwi sim's looks against the robot's, for fitting the room's light and materials (no
executor, no vision model):

    uv run python tools/sim_look_fit.py [--real]

The robot's side, from every wrist and front find with a box in LeKiwi's runs (Nov 5-17; the
frame before each find): for each object, its brightness over the floor's around it (median
L* in the middle half of its box over the median of a ring half the box's size outside it, the
jaws left out), its median L*a*b*, the floor's, and the floor ring's darkest 5% over its median
(how dark the shadows get). Cached in runs/sim-look-targets.json; --real measures again.

The sim's side, the same measures on the same kind of views rendered offline: the object under
the wrist camera at the reach point (at the hover and at the last look's height, jaws open),
and ahead of the front camera (0.35-0.6 m, the arm folded), each frame through the real lens,
LeKiwi's sensor (robot.LEKIWI_SENSORS) and the executor's JPEG; the box from the object's own
pixels (MuJoCo's segmentation).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
TARGETS = REPO / "runs" / "sim-look-targets.json"
OBJECTS = ("tennis ball", "red brick", "paper bowl")  # the sim's room's names; the runs' names below
REAL_NAMES = {"tennis ball": ("tennis ball",), "red brick": ("red brick", "red block"), "paper bowl": ("paper bowl",)}
JPEG_QUALITY = 80  # the executor's (lekiwi robot_bridge)
WRIST_HEIGHTS_M = (0.10, 0.065)  # convention: the hover (robot.toml hover_height_m) and the last look's
WRIST_OFFSETS_M = ((0.0, 0.0), (0.02, 0.015), (-0.015, -0.02))  # convention: a few spots under the camera
FRONT_AHEAD_M = (0.35, 0.45, 0.6)  # convention: where the front looks found them
JAW_OPEN_RAD = 1.0  # convention: the jaws open as for a ball (81 mm: 61 deg)


def measure(img: np.ndarray, box) -> dict | None:
    """The measures (module doc) of one object in a BGR frame, its box in fractions."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(box, (w, h, w, h), strict=True))
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    obj = lab[max(0, cy - bh // 4):cy + bh // 4 + 1, max(0, cx - bw // 4):cx + bw // 4 + 1].reshape(-1, 3)
    ring = np.zeros((h, w), bool)
    ring[max(0, y0 - bh // 2):y1 + bh // 2, max(0, x0 - bw // 2):x1 + bw // 2] = True
    ring[max(0, y0):y1, max(0, x0):x1] = False
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] > 100) & (hsv[..., 0] < 135) & (hsv[..., 1] > 80)  # convention: the blue jaws
    floor = lab[ring & ~blue]
    if len(obj) < 10 or len(floor) < 50:
        return None
    o, f = np.median(obj, 0), np.median(floor, 0)
    return {"ratio": float(o[0] / max(f[0], 1.0)), "obj": o.tolist(), "floor": f.tolist(),
            "shadow": float(np.percentile(floor[:, 0], 5) / max(np.percentile(floor[:, 0], 50), 1.0))}


def summarise(rows: list[dict]) -> dict:
    med = statistics.median
    return {"n": len(rows), "ratio": med(r["ratio"] for r in rows), "shadow": med(r["shadow"] for r in rows),
            "obj": [med(r["obj"][i] for r in rows) for i in range(3)], "floor": [med(r["floor"][i] for r in rows) for i in range(3)]}


def real_targets() -> dict:
    sys.path.insert(0, str(REPO / "tools"))
    rows = collections.defaultdict(list)
    for run in sorted((REPO / "runs").glob("2026111*")):
        if not ("20261105" <= run.name < "20261117T2100") or "replay" in run.name or not (run / "log.jsonl").exists():
            continue
        if not list(run.glob("[0-9][0-9][0-9]_front_*.jpg")):  # LeKiwi's (the desk arm has no front camera)
            continue
        items = [(e["t"], "ev", e) for e in map(json.loads, (run / "log.jsonl").read_text().splitlines())]
        items += [(f.stat().st_mtime, "frame", f) for f in run.glob("[0-9][0-9][0-9]_*_look.jpg")]
        items.sort(key=lambda i: i[0])
        for k, (_, kind, x) in enumerate(items):
            if kind != "frame":
                continue
            nxt = next((i for i in items[k + 1:] if i[1] == "frame" or i[2]["ev"] == "find"), None)
            if nxt is None or nxt[1] != "ev" or not nxt[2]["found"] or not nxt[2].get("box"):
                continue
            name = next((o for o, names in REAL_NAMES.items() if nxt[2]["obj"] in names), None)
            m = None if name is None else measure(cv2.imread(str(x)), nxt[2]["box"])
            if m is not None:
                rows[f"{x.stem.split('_')[1]}:{name}"].append(m)
    return {k: summarise(v) for k, v in rows.items()}


def sim_looks() -> dict:
    import mujoco

    from gemma_bot.models import so101_kinematics as kin
    from gemma_bot.so101_sim import model
    from gemma_bot.so101_sim.camera import develop
    from gemma_bot.so101_sim.robot import LEKIWI_CALIB, LEKIWI_REST_DEG, LEKIWI_SENSORS, scene_objects

    objects = scene_objects(str(REPO / "configs/lekiwi_sim/scenes/room.toml"))
    m = mujoco.MjModel.from_xml_string(model.world_xml(LEKIWI_CALIB, objects=objects))
    d = mujoco.MjData(m)
    lenses = model.lenses(LEKIWI_CALIB)
    base = model.base_of(LEKIWI_CALIB)
    tc, floor_z = np.array(base["turn_centre"]), -base["arm_height"]
    rng = np.random.default_rng(0)
    renderers = {cam: mujoco.Renderer(m, lens["size"][1], lens["size"][0]) for cam, lens in lenses.items()}
    seg = {cam: mujoco.Renderer(m, lens["size"][1], lens["size"][0]) for cam, lens in lenses.items()}
    for r in seg.values():
        r.enable_segmentation_rendering()

    def put(name: str, arm_xy) -> None:
        o = next(o for o in objects if o["name"] == name)
        adr = m.jnt_qposadr[m.joint(model.body_name(name)).id]
        x, y = np.asarray(arm_xy) - tc  # the arm's frame in the room: the robot at the origin, heading 0
        d.qpos[adr:adr + 7] = [x, y, 0.0005 + model.rest_z(o), 1, 0, 0, 0]

    def joints(deg_or_rad: dict, rad: bool) -> None:
        for name, v in deg_or_rad.items():
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = v if rad else math.radians(v)

    def shot(cam: str, name: str) -> dict | None:
        mujoco.mj_forward(m, d)
        lens = lenses[cam]
        renderers[cam].update_scene(d, camera=cam)
        img = develop(model.frame(renderers[cam].render(), lens), LEKIWI_SENSORS[cam], rng)
        jpeg = cv2.imencode(".jpg", img[..., ::-1].copy(), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])[1]
        bgr = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        seg[cam].update_scene(d, camera=cam)
        ids = seg[cam].render()[..., 0]
        body = m.body(model.body_name(name)).id
        mask = np.isin(ids, [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]).astype(np.uint8)
        if lens["remap"] is not None:
            mask = cv2.remap(mask, *lens["remap"], cv2.INTER_NEAREST)
        v, u = np.nonzero(mask)
        if len(u) < 30:
            return None
        return measure(bgr, [u.min() / 640, v.min() / 480, (u.max() + 1) / 640, (v.max() + 1) / 480])

    rows = collections.defaultdict(list)
    for name in OBJECTS:
        for other in OBJECTS + ("box", "dark green brick", "white box", "dark bag"):
            if other != name and any(o["name"] == other for o in objects):
                put(other, (-1.5, 2.0 + 0.3 * OBJECTS.index(name) + 0.1 * len(other)))  # out of view, behind
        # the wrist: the arm over the reach point, pointing down, jaws open
        for h in WRIST_HEIGHTS_M:
            goal = np.eye(4)
            goal[:3, :3], goal[:3, 3] = kin.tool_orientation(0.25, 0.0, 90.0, 0.0), [0.25, 0.0, floor_z + h]
            q = np.radians([0, -20, 40, 70, 0])  # convention: a seed on the elbow-up side
            for _ in range(20):
                q = kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)
            joints(dict(zip(kin.JOINT_NAMES, q, strict=True)), rad=True)
            joints({"gripper": JAW_OPEN_RAD}, rad=True)
            for dx, dy in WRIST_OFFSETS_M:
                put(name, (0.25 + dx, dy))
                r = shot("wrist", name)
                if r is not None:
                    rows[f"wrist:{name}"].append(r)
        # the front: the arm folded
        joints(LEKIWI_REST_DEG, rad=False)
        for ahead in FRONT_AHEAD_M:
            for y in (-0.05, 0.05):
                put(name, (ahead, y))
                r = shot("front", name)
                if r is not None:
                    rows[f"front:{name}"].append(r)
    return {k: summarise(v) for k, v in rows.items()}


def table(real: dict, sim: dict) -> str:
    out = ["| view | n real/sim | obj/floor L* real, sim | obj L*a*b* real, sim | floor a*b* real, sim | shadow real, sim |",
           "|---|---|---|---|---|---|"]
    for k in sorted(set(real) & set(sim)):
        r, s = real[k], sim[k]
        f = lambda v: "(" + ", ".join(f"{x:.0f}" for x in v) + ")"  # noqa: E731
        out.append(f"| {k} | {r['n']}/{s['n']} | {r['ratio']:.2f}, {s['ratio']:.2f} | {f(r['obj'])}, {f(s['obj'])} | "
                   f"{f(r['floor'][1:])}, {f(s['floor'][1:])} | {r['shadow']:.2f}, {s['shadow']:.2f} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--real", action="store_true", help="measure the robot's frames again")
    args = ap.parse_args()
    if args.real or not TARGETS.exists():
        TARGETS.write_text(json.dumps(real_targets(), indent=1))
    print(table(json.loads(TARGETS.read_text()), sim_looks()))


if __name__ == "__main__":
    main()
