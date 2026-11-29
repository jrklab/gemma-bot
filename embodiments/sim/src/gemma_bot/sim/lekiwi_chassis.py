"""LeKiwi's chassis in the simulated world: the parts of the LeKiwi project's own URDF that aren't
the arm (its base plates, standoffs, drive motors and mounts, battery, controller mount, camera
mount and camera), placed around the simulated arm.

The URDF is SIGRobotics-UIUC/LeKiwi's URDF/LeKiwi.urdf (Apache-2.0), pinned; its meshes are fetched
once into ~/.cache/gemma-bot/lekiwi_model/<commit>/, as model.fetch() does the arm's. Its wheels
(15.7 MB each, and not the owner's printed 108 mm wheels) are left out: model.py draws the
owner's wheels as cylinders at the URDF's wheel shafts.

The URDF's arm (an SO-100) isn't the simulated one, so the chassis is placed by what's known:
the shoulder pan's axis onto the simulated arm's (horizontally), the wheel shafts one wheel radius
over the floor (vertically; the owner's wheels, 54 mm), turned so the line from the wheels' centre
to the pan axis points as from the measured turn centre (calib.json) to the simulated pan axis.
Nov 18: the arm's mounting face as the vertical reference put the shafts 15 mm too high (the
wheels off the floor), and the CAD's camera 15 mm above the calibrated front camera; by the
wheels, the camera lands within a few mm of it.

The CAD's wheels centre 36 mm ahead of the measured turn centre: its back wheel's shaft is 19 mm
further out than the other two (0.119 against 0.100 m), and LeRobot's wheel matrix drives all
three as if equally far out, so a turn also shifts the base. The sim turns about the measured
centre; the CAD only says where the parts are drawn.
"""

from __future__ import annotations

import math
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = "SIGRobotics-UIUC/LeKiwi"
COMMIT = "efa608d7ee5a495a4803b1d28cd0c955b4f1e033"  # Aug 5 2026, read Nov 18
CACHE = Path.home() / ".cache" / "gemma-bot" / "lekiwi_model" / COMMIT
URDF = "URDF/LeKiwi.urdf"
ARM_ROOT = "Base_08q-v1"  # the URDF's arm: this link and everything under it
WHEEL_JOINTS = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
# The simulated arm's shoulder pan axis in its base frame (so101_new_calib.xml: the shoulder
# body's position; its axis vertical).
SIM_PAN_XY = (0.0388353, 0.0)


def _url(name: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}"


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el) -> np.ndarray:
    t = np.eye(4)
    if el is not None:
        t[:3, :3] = _rpy(*map(float, el.get("rpy", "0 0 0").split()))
        t[:3, 3] = list(map(float, el.get("xyz", "0 0 0").split()))
    return t


def fetch(cache: Path = CACHE) -> Path:
    """The URDF and the chassis's meshes (not the arm's, not the wheels'), downloaded once."""
    urdf = cache / URDF
    if not urdf.exists():
        text = urllib.request.urlopen(_url(URDF), timeout=60).read().decode()
        for _link, _, mesh, _ in _parts(ET.fromstring(text)):
            out = cache / "URDF" / mesh
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(_url("URDF/" + mesh), timeout=120).read())
        (cache / "LICENSE.txt").write_bytes(urllib.request.urlopen(_url("LICENSE.txt"), timeout=60).read())
        urdf.parent.mkdir(parents=True, exist_ok=True)
        urdf.write_text(text)  # last: a complete folder is one with the URDF
    return cache


def _tree(root):
    links = {lk.get("name"): lk for lk in root.findall("link")}
    joints = root.findall("joint")
    child = {j.find("child").get("link"): j for j in joints}
    base = next(n for n in links if n not in child)
    poses = {base: np.eye(4)}  # every link at zero joint angles, in the URDF's root frame
    todo = [base]
    while todo:
        n = todo.pop()
        for j in joints:
            if j.find("parent").get("link") == n:
                c = j.find("child").get("link")
                poses[c] = poses[n] @ _origin(j.find("origin"))
                todo.append(c)
    return links, joints, poses


def _arm(joints, root_link: str = ARM_ROOT) -> set[str]:
    out, todo = {root_link}, [root_link]
    while todo:
        n = todo.pop()
        for j in joints:
            if j.find("parent").get("link") == n:
                out.add(j.find("child").get("link"))
                todo.append(j.find("child").get("link"))
    return out


def _parts(root):
    """(link, its visual pose in the URDF's root frame, mesh path, scale) for each chassis part."""
    links, joints, poses = _tree(root)
    arm = _arm(joints)
    for name, lk in links.items():
        v = lk.find("visual")
        if name in arm or v is None or ("Omni-Directional-Wheel" in name):
            continue
        m = v.find("geometry/mesh")
        yield name, poses[name] @ _origin(v.find("origin")), m.get("filename"), float(m.get("scale", "1").split()[0])


WHEEL_RADIUS_M = 0.054  # the owner's printed wheels (Thingiverse 7079216: 108 mm effective)


def placed(turn_centre, arm_height: float, cache: Path | None = None) -> dict:
    """The chassis in the simulated arm's base frame: {parts: [(mesh file, 4x4 pose, scale)],
    wheels: [(centre, axis)], wheel_centre (x, y): where the URDF's wheels centre, to compare
    with the measured turn centre}."""
    folder = fetch() if cache is None else cache
    root = ET.parse(folder / URDF).getroot()
    links, joints, poses = _tree(root)
    pan = next(j for j in joints if j.get("name") == "arm_shoulder_pan")
    t_pan = poses[pan.find("parent").get("link")] @ _origin(pan.find("origin"))
    axis = t_pan[:3, :3] @ np.array(list(map(float, pan.find("axis").get("xyz").split())))
    wheel = [poses[j.find("parent").get("link")] @ _origin(j.find("origin")) for j in joints if j.get("name") in WHEEL_JOINTS]
    wheel_axes = [w[:3, :3] @ np.array(list(map(float, j.find("axis").get("xyz").split())))
                  for w, j in zip(wheel, [j for j in joints if j.get("name") in WHEEL_JOINTS], strict=True)]
    wc = np.mean([w[:3, 3] for w in wheel], axis=0)
    mount = poses[ARM_ROOT][:3, 3]
    up = axis if np.dot(axis, mount - wc) > 0 else -axis  # the arm is above the wheels
    fwd = (t_pan[:3, 3] - wc) - np.dot(t_pan[:3, 3] - wc, up) * up
    fwd /= np.linalg.norm(fwd)
    # The simulated side: forward is from the turn centre to the pan axis, up is +z.
    sim_fwd = np.array([SIM_PAN_XY[0] - turn_centre[0], SIM_PAN_XY[1] - turn_centre[1], 0.0])
    sim_fwd /= np.linalg.norm(sim_fwd)
    r_urdf = np.stack([fwd, np.cross(up, fwd), up], axis=1)  # URDF frame -> (fwd, left, up)
    r_sim = np.stack([sim_fwd, np.cross([0, 0, 1.0], sim_fwd), [0, 0, 1.0]], axis=1)
    rot = r_sim @ r_urdf.T
    # The pan axis onto the sim's (horizontally), the wheel shafts a wheel radius over the floor.
    p = rot @ t_pan[:3, 3]
    shafts = np.mean([(rot @ w[:3, 3])[2] for w in wheel])
    shift = np.array([SIM_PAN_XY[0] - p[0], SIM_PAN_XY[1] - p[1], -arm_height + WHEEL_RADIUS_M - shafts])
    to_sim = np.eye(4)
    to_sim[:3, :3], to_sim[:3, 3] = rot, shift
    parts = [(str(folder / "URDF" / mesh), to_sim @ pose, scale) for _, pose, mesh, scale in _parts(root)]
    wheels = [((to_sim @ w)[:3, 3], rot @ a) for w, a in zip(wheel, wheel_axes, strict=True)]
    return {"parts": parts, "wheels": wheels, "wheel_centre": (to_sim @ np.append(wc, 1))[:2]}
