"""The simulated SO-101's MuJoCo world: TheRobotStudio's SO-101 model (Apache-2.0), a table and
the wrist camera where the desk arm's calibration puts it.

The arm model is TheRobotStudio/SO-ARM100's Simulation/SO101/so101_new_calib.xml, the same
"new calibration" URDF the brain's kinematics (gemma_bot.models.so101_kinematics) was taken
from. Its meshes are ~16 MB, each over the repo's large-file limit, so they aren't in git:
fetch() downloads the pinned commit's files once into ~/.cache/gemma-bot/so101_model/<commit>/.

World frame = the arm's base frame (so101_kinematics): x forward, z up, the table at z = 0.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import numpy as np

REPO = "TheRobotStudio/SO-ARM100"
COMMIT = "a758567c3978dfeefe282ede0500085a48fe8f78"  # Oct 6 2026, read Nov 17
ARM_XML = "so101_new_calib.xml"
CACHE = Path.home() / ".cache" / "gemma-bot" / "so101_model" / COMMIT
WIDTH, HEIGHT = 640, 480
SHOULDER_LIFT_LIMIT = 1.8326  # rad, 105 deg (world_xml)  # the wrist camera's frames, as the desk's (so101_desk/server.py)


def _url(name: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/Simulation/SO101/{name}"


def fetch(cache: Path = CACHE) -> Path:
    """The arm's MJCF and the meshes it names, downloaded once; the folder holding them."""
    xml = cache / ARM_XML
    if not xml.exists():
        cache.mkdir(parents=True, exist_ok=True)
        text = urllib.request.urlopen(_url(ARM_XML), timeout=60).read().decode()
        for mesh in sorted(set(re.findall(r'<mesh file="([^"]+)"', text))):
            out = cache / "assets" / mesh
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(_url(f"assets/{mesh}"), timeout=120).read())
        (cache / "LICENSE").write_bytes(urllib.request.urlopen(
            f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/LICENSE", timeout=60).read())
        xml.write_text(text)  # last: a complete folder is one with the xml
    return cache


def wrist_camera(calib_path: Path) -> dict:
    """The desk wrist camera's intrinsics and its pose in the TCP frame (calib.json, measured
    Nov 16). The lens's distortion isn't rendered: MuJoCo's camera is a pinhole, and the sim's
    own calibration says dist = 0."""
    cam = json.loads(Path(calib_path).read_text())["cameras"]["value"]["wrist"]
    return {"K": np.array(cam["K"]), "T_tcp_cam": np.array(cam["T_tcp_cam"])}


def _quat(rot: np.ndarray) -> str:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(rot, float).reshape(9))
    return " ".join(f"{v:.9g}" for v in q)


# OpenCV's camera frame (x right, y down, looking along +z) to MuJoCo's (x right, y up, along -z).
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


def world_xml(calib_path: Path, cache: Path | None = None) -> str:
    """The world: the arm (its meshes from fetch()), a table plane at z = 0, lights, and the
    wrist camera in the gripper body at the brain's TCP times T_tcp_cam."""
    folder = fetch() if cache is None else cache
    arm = (folder / ARM_XML).read_text()
    arm = arm.replace('meshdir="assets"', f'meshdir="{folder / "assets"}"')
    cam = wrist_camera(calib_path)
    intr = cam["K"]
    # The TCP in the gripper body: the brain's (so101_kinematics, the URDF's gripper_frame_link).
    # The MJCF's gripperframe site has the same origin but is turned 90 deg about y (Nov 17: the
    # positions agree to 0.003 mm at 50 poses, the rotations by a constant 90 deg), and
    # T_tcp_cam was measured in the brain's frame.
    from gemma_bot.models import so101_kinematics

    body_tcp = so101_kinematics._TCP_TRANSFORM
    tcp = '<site group="3" name="gripperframe"'
    body_cam = body_tcp @ cam["T_tcp_cam"]
    rot_mj = body_cam[:3, :3] @ CV_TO_MJ
    camera = (f'<camera name="wrist" pos="{" ".join(f"{v:.9g}" for v in body_cam[:3, 3])}" quat="{_quat(rot_mj)}" '
              f'resolution="{WIDTH} {HEIGHT}" focalpixel="{intr[0, 0]:.6g} {intr[1, 1]:.6g}" '
              f'principalpixel="{WIDTH / 2 - intr[0, 2]:.6g} {HEIGHT / 2 - intr[1, 2]:.6g}" sensorsize="{WIDTH} {HEIGHT}"/>')
    # MuJoCo's principal point offset is the image centre minus OpenCV's (cx, cy) (Nov 17: the
    # other sign put a rendered ball twice the offset off, (+32, -11) px, at every pose).
    arm = arm.replace(tcp, camera + "\n                " + tcp, 1)
    # The desk arm lies folded at shoulder lift -101.4 deg (robot.toml [rest]), past the CAD's
    # +/-100: the real arm's calibration and the CAD differ by that much.
    arm = arm.replace('name="shoulder_lift" type="hinge" range="-1.7453292519943224 1.7453292519943366"',
                      f'name="shoulder_lift" type="hinge" range="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', 1)
    arm = arm.replace('joint="shoulder_lift" forcerange="-3.35 3.35" ctrlrange="-1.74533 1.74533"',
                      f'joint="shoulder_lift" forcerange="-3.35 3.35" ctrlrange="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', 1)
    # No contacts between the arm's own links: each collides as its mesh's convex hull, and folded
    # the hulls overlap (the real arm never leans on itself; the executor keeps it apart).
    bodies = re.findall(r'<body name="([^"]+)"', arm)
    excludes = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(bodies) for b in bodies[i + 1:])
    body = arm[arm.index("<mujoco"):]
    body = body[body.index(">") + 1: body.rindex("</mujoco>")]
    return f"""<mujoco model="so101_sim">
  <option timestep="0.002"/>
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
  </visual>
  <asset>
    <texture name="table" type="2d" builtin="flat" rgb1="0.42 0.27 0.18" rgb2="0.36 0.22 0.14" mark="random" random="0.3" markrgb="0.48 0.32 0.22" width="512" height="512"/>
    <material name="table" texture="table" texrepeat="4 4" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.2 0 1.2" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="table" type="plane" size="0.6 0.6 0.01" material="table"/>
  </worldbody>
{body}
  <contact>
{excludes}
  </contact>
</mujoco>"""


def load(calib_path: Path):
    import mujoco

    return mujoco.MjModel.from_xml_string(world_xml(calib_path))
