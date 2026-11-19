"""The simulated PiPER's world: MuJoCo Menagerie's AgileX PiPER (its arm, links 1-6) with the Pika
gripper in place of the stock one, the Pika's D405 at its measured mount, on a table with the
scene's objects (model.py's: the desk's table, light and objects).

The Pika is drawn as boxes, sized from what was measured on it (dual-piper-teleop): the fingers
start 81.5 mm from the flange and their tips reach 190 mm (the pad centre, the TCP, at 175), they
open 0-78 mm on the arm's CAN, and from the D405 they fill the frame's bottom rows from v ~380 of
480 at the open tips. The rest of its body (its housing, the camera's) is a convention, kept clear
of the camera's view as the real one is.

The D405's colour camera: its pose in link6 from dual-piper-teleop's board calibration (Oct 23,
0.73 px / 1.9 mm, 18 views; configs/pika-cam-calibration.yaml), through the robot's calib.json
(T_tcp_cam, as the brain uses it); its intrinsics provisional from the D405's datasheet field of
view (87 x 58 deg at 848 x 480), until the real camera's own are read. A check: with them, the
open tips' centre at 0.125 m depth falls at (455, 398) px, where dual-piper-teleop's calibration
put it (455, 397) and a chess queen placed there by hand showed (449, 402) (configs/llm-real.yaml).
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import numpy as np

from gemma_bot.models import arm_models, piper_kinematics as pk
from gemma_bot.so101_sim import model

REPO = "google-deepmind/mujoco_menagerie"
COMMIT = "71f066ad0be9cd271f7ed58c030243ef157af9f4"  # dual-piper-teleop's copy (assets/agilex_piper/SOURCE.txt)
ARM_XML = "piper.xml"
CACHE = Path.home() / ".cache" / "gemma-bot" / "piper_model" / COMMIT
# The table's top 2.7 cm below the arm's base frame (dual-piper-teleop configs/llm-real.yaml:
# fingertip touches 2026-10-19 at -2.5 to -2.8 cm, the board fit -2.41): the arm stands on its
# base plate, so the world's table at z = 0 has the arm's base at this height.
BASE_HEIGHT_M = 0.027
FINGER_START_M = 0.0815  # flange to where the Pika's fingers start
FINGER_HALF_X_M = arm_models.PIPER.jaw_half_width_m  # 16 mm wide (its edge at the open tips puts it at v ~380)
FINGER_HALF_Y_M = 0.004  # convention: 8 mm thick
FINGER_STROKE_M = 0.039  # each finger: 0-78 mm between them
FINGER_FORCE_N = 15.0  # convention: the Pika's squeeze isn't measured; enough to hold a can
FINGER_KP = 1000.0  # convention: N/m, its position servo (FINGER_FORCE_N at 15 mm short)
FINGER_KV = 20.0  # convention
FINGER_MASS_KG = 0.03  # convention
PIKA_RGBA = "0.18 0.18 0.2 1"  # convention: dark grey, by eye from photos
# The arm's joint servos, set from the real arm's bench (dual-piper-teleop bench-results.md): it
# holds within 0.02 deg and repeats within 0.054, and lags 1.2-1.6 deg moving at 0.25 rad/s. The
# Menagerie's gains (kp 80/40/10, kv 5/1.5) with its 0.3 N m joint friction stopped J5 and J6 up to
# 1.9 deg short, the TCP 6-8 mm off at the Pika's tip, and the brain's tilted grasp chased it and
# closed beside the brick (runs 20261119T094001, T094142, T094245). kp: the friction held to
# 0.05 deg (0.3 / 0.00087); kv: a tenth of it, ~1.4 deg behind at 0.25 rad/s (kv v / kp). With the
# Menagerie's armature (0.005) these gains are unstable; a geared joint's reflected inertia is far
# more. Checked (Nov 19): stopped within 0.08 deg at three tilted poses, 1.40 deg behind a J1 ramp.
JOINT_KP = 350.0
JOINT_KV = 35.0
JOINT_ARMATURE = 0.05  # kg m^2, convention: enough for JOINT_KP at the 2 ms step
GRIPPER = "pika"
# convention: a table big enough that the view pose's horizon (60 deg pitch, 18 cm up) falls on it,
# not on the void past the desk's 1.2 m one
TABLE_HALF_M = 1.5


def _url(name: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/agilex_piper/{name}"


def fetch(cache: Path = CACHE) -> Path:
    """The arm's MJCF and the meshes it names, downloaded once; the folder holding them."""
    xml = cache / ARM_XML
    if not xml.exists():
        cache.mkdir(parents=True, exist_ok=True)
        text = urllib.request.urlopen(_url(ARM_XML), timeout=60).read().decode()
        for mesh in sorted(set(re.findall(r'<mesh [^>]*file="([^"]+)"', text))):
            out = cache / "assets" / mesh
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(_url(f"assets/{mesh}"), timeout=120).read())
        (cache / "LICENSE").write_bytes(urllib.request.urlopen(_url("LICENSE"), timeout=60).read())
        xml.write_text(text)  # last: a complete folder is one with the xml
    return cache


def wrist_camera(calib_path: Path) -> dict:
    """The D405's intrinsics, frame size and pose in the TCP frame (the robot's calib.json)."""
    cam = json.loads(Path(calib_path).read_text())["cameras"]["value"]["wrist"]
    return {"K": np.array(cam["K"]), "dist": np.array(cam["dist"], float), "T_tcp_cam": np.array(cam["T_tcp_cam"]),
            "size": tuple(cam.get("size", (model.WIDTH, model.HEIGHT)))}


def lenses(calib_path: Path) -> dict[str, dict]:
    cam = wrist_camera(calib_path)
    return {"wrist": model.lens(cam["K"], cam["dist"], cam["size"])}


def _pika(calib_path: Path) -> str:
    """The Pika in link6's frame: its housing, the D405, two fingers sliding along Y, the TCP site
    and the camera."""
    cam = wrist_camera(calib_path)
    tcp = np.eye(4)
    tcp[2, 3] = pk.TCP_OFFSET_M
    camera = model._camera("wrist", tcp @ cam["T_tcp_cam"], lenses(calib_path)["wrist"])
    length = pk.TIP_OFFSET_M - FINGER_START_M
    zc = FINGER_START_M + length / 2
    fingers = []
    for name, sign in (("finger_left", 1), ("finger_right", -1)):
        fingers.append(f'''
          <body name="{name}" pos="0 {sign * FINGER_HALF_Y_M:.4f} {zc:.5f}">
            <inertial pos="0 0 0" mass="{FINGER_MASS_KG}" diaginertia="2e-5 2e-5 2e-6"/>
            <joint name="{name}" type="slide" axis="0 {sign} 0" range="0 {FINGER_STROKE_M}" damping="0.5" armature="0.001"/>
            <geom type="box" size="{FINGER_HALF_X_M} {FINGER_HALF_Y_M} {length / 2:.5f}" rgba="{PIKA_RGBA}" {model.GRIP_CONTACT} friction="1.5 0.01 0.001"/>
          </body>''')
    return f'''
          <geom name="pika_housing" type="box" size="0.032 0.048 0.040" pos="0 0 0.042" rgba="{PIKA_RGBA}"/>
          <geom name="pika_d405" type="box" size="0.012 0.021 0.0115" pos="-0.046 0.009 0.052" rgba="0.1 0.1 0.1 1"/>
          <site name="tcp" pos="0 0 {pk.TCP_OFFSET_M}" size="0.004" group="3"/>
          {camera}{"".join(fingers)}'''


def world_xml(calib_path: Path, cache: Path | None = None, objects: list[dict] | None = None) -> str:
    """The world: the PiPER on the table (its base BASE_HEIGHT_M above the top), the Pika, the
    D405, the desk's light, the scene's objects."""
    folder = fetch() if cache is None else cache
    arm = (folder / ARM_XML).read_text()
    arm = arm.replace('meshdir="assets"', f'meshdir="{folder / "assets"}"')
    arm = re.sub(r"\s*<option[^>]*/>", "", arm, count=1)  # the world's (model.GRIP_OPTION: elliptic, impratio 10, as the arm's own)
    arm = re.sub(r"\s*<keyframe>.*?</keyframe>", "", arm, flags=re.S)
    arm = re.sub(r'\s*<light name="spotlight"[^>]*/>', "", arm)  # the world's light (it aims at the stock finger)
    # The stock gripper out: link6's own mesh (the stock gripper's body), its two fingers, their
    # coupling and actuator; the Pika in.
    arm = re.sub(r'\s*<geom quat="[^"]*" mesh="link6"[^>]*/>', "", arm)
    arm = re.sub(r'\s*<body name="link7".*?</body>\s*<body name="link8".*?</body>', _pika(calib_path), arm, count=1, flags=re.S)
    arm = re.sub(r"\s*<equality>.*?</equality>", "", arm, flags=re.S)
    arm = re.sub(r'\s*<position name="gripper"[^>]*/>', "", arm)
    arm = arm.replace('<joint frictionloss="0.3" armature="0.005"/>', f'<joint frictionloss="0.3" armature="{JOINT_ARMATURE}"/>', 1)
    arm = re.sub(r'(<position name="joint[1-6]" joint="joint[1-6]" class="piper") kp="[^"]*" kv="[^"]*"',
                 rf'\1 kp="{JOINT_KP}" kv="{JOINT_KV}"', arm)
    arm = arm.replace('<body name="base_link" childclass="piper"', f'<body name="base_link" childclass="piper" pos="0 0 {BASE_HEIGHT_M}"', 1)
    # Each finger its own servo, both given the same target: a soft equality coupling them let the
    # driven one close past its share under load, 3.8 mm short of the brick it held (Nov 19).
    actuators = "".join(f'<position name="{GRIPPER}_{side}" joint="finger_{side}" kp="{FINGER_KP}" kv="{FINGER_KV}" '
                        f'ctrlrange="0 {FINGER_STROKE_M}" forcerange="-{FINGER_FORCE_N} {FINGER_FORCE_N}"/>\n  '
                        for side in ("left", "right"))
    arm = arm.replace("</actuator>", f"  {actuators}</actuator>", 1)
    body = arm[arm.index("<mujoco"):]
    body = body[body.index(">") + 1: body.rindex("</mujoco>")]
    # The arm's links don't touch each other (the executor keeps them apart; their hulls overlap folded).
    bodies = re.findall(r'<body name="([^"]+)"', body)
    excludes = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(bodies) for b in bodies[i + 1:])
    w, h = lenses(calib_path)["wrist"]["size"]
    return model._world(body, excludes, objects, room=False, offscreen=(w, h), table_half_m=TABLE_HALF_M)
