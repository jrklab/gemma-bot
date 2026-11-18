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
# The jaws' colours (robot.toml jaw_colour): the desk arm's red, LeKiwi's blue, as in their frames.
JAW_COLOURS = {"red": "0.80 0.10 0.15 1", "blue": "0.12 0.22 0.75 1"}  # convention: by eye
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


# Each jaw collides as convex slices of its mesh along the approach axis, not as its mesh's hull:
# the fixed jaw's mesh is the whole gripper body with its finger, and its hull filled the space
# between the jaws (13.6 mm into the moving jaw's hull at every opening, Nov 17), so nothing
# could be held. Near the tips a slice is the finger's cross-section.
JAWS = (("gripper", "wrist_roll_follower_so101_v1"), ("moving_jaw_so101_v1", "moving_jaw_so101_v1"))
JAW_SLICE_M = 0.005  # convention: thin next to the finger's taper, few enough to stay fast
VERTEX_GRID_M = 0.0005  # convention: the slices' vertices thinned to this grid (MuJoCo takes the hull)
# Contacts that hold a light object between the jaws. MuJoCo's soft contacts scale with the bodies'
# mass: a 2.3 g brick squeezed by the gripper's servo went through the fixed jaw (bench, Nov 17:
# closed to 0.4 deg, the brick 21 mm off). Stiffer contacts on the jaws and the objects (the
# least time constant at the 2 ms step) and elliptic friction cones: it stalled at 9.0 deg on the
# brick's 15.8 mm (the gripper curve's 9.5).
GRIP_CONTACT = 'solref="0.004 1" solimp="0.95 0.99 0.001"'
GRIP_OPTION = 'cone="elliptic" impratio="10"'


def _jaw_slices(xml: str) -> tuple[str, str]:
    """(assets, {body: geoms}) for the jaws' sliced collision shapes, from the compiled model's
    meshes: each jaw's vertices in its body frame, cut by their depth along the TCP's approach
    axis (the moving jaw at its closed end)."""
    import mujoco

    from gemma_bot.models import so101_kinematics

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    grip = m.joint("gripper").id
    d.qpos[m.jnt_qposadr[grip]] = m.jnt_range[grip][0]
    mujoco.mj_kinematics(m, d)
    tcp = so101_kinematics._TCP_TRANSFORM  # in the gripper body
    g_body = m.body("gripper").id
    world_gripper = np.eye(4)
    world_gripper[:3, :3], world_gripper[:3, 3] = d.xmat[g_body].reshape(3, 3), d.xpos[g_body]
    assets, geoms = [], {}
    for body, mesh in JAWS:
        b = m.body(body).id
        g = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i] and m.geom_dataid[i] >= 0
                 and m.mesh(m.geom_dataid[i]).name == mesh)
        adr, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        v_body = m.mesh_vert[adr:adr + n] @ rot.reshape(3, 3).T + m.geom_pos[g]
        world_body = np.eye(4)
        world_body[:3, :3], world_body[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        to_tcp = np.linalg.inv(world_gripper @ tcp) @ world_body
        depth = v_body @ to_tcp[:3, :3].T[:, 2] + to_tcp[2, 3]  # along the approach axis
        out = []
        for k, lo in enumerate(np.arange(depth.min(), depth.max(), JAW_SLICE_M)):
            sl = v_body[(depth >= lo - 1e-4) & (depth <= lo + JAW_SLICE_M + 1e-4)]
            sl = np.unique(np.round(sl / VERTEX_GRID_M) * VERTEX_GRID_M, axis=0)
            if len(sl) < 8:
                continue
            name = f"{mesh}_slice{k}"
            assets.append(f'    <mesh name="{name}" vertex="{" ".join(f"{x:.5f}" for x in sl.ravel())}"/>')
            out.append(f'<geom type="mesh" mesh="{name}" group="3" rgba="1 0 1 0.3" {GRIP_CONTACT}/>')
        geoms[mesh] = out
    return "\n".join(assets), geoms


def _camera(name: str, pose: np.ndarray, intr: np.ndarray) -> str:
    """A MuJoCo camera at `pose` (OpenCV's frame in its body) with OpenCV intrinsics."""
    rot_mj = pose[:3, :3] @ CV_TO_MJ
    # MuJoCo's principal point offset is the image centre minus OpenCV's (cx, cy) (Nov 17: the
    # other sign put a rendered ball twice the offset off, (+32, -11) px, at every pose).
    return (f'<camera name="{name}" pos="{" ".join(f"{v:.9g}" for v in pose[:3, 3])}" quat="{_quat(rot_mj)}" '
            f'resolution="{WIDTH} {HEIGHT}" focalpixel="{intr[0, 0]:.6g} {intr[1, 1]:.6g}" '
            f'principalpixel="{WIDTH / 2 - intr[0, 2]:.6g} {HEIGHT / 2 - intr[1, 2]:.6g}" sensorsize="{WIDTH} {HEIGHT}"/>')


def base_of(calib_path: Path) -> dict | None:
    """A robot's base from its calibration (LeKiwi's): the arm base's height over the floor and
    the turn centre in the arm's frame; None for an arm on a table (the desk's)."""
    value = json.loads(Path(calib_path).read_text())["cameras"]["value"]
    if "base_turn_centre" not in value:
        return None
    return {"arm_height": -float(value["floor_z"]), "turn_centre": [float(v) for v in value["base_turn_centre"]],
            "front": {"K": np.array(value["front"]["K"]), "T_base_cam": np.array(value["front"]["T_base_cam"])}}


def jaw_rgba(calib_path: Path) -> str:
    """The jaws' colour (the robot's robot.toml jaw_colour, beside its calib.json)."""
    import tomllib

    toml = Path(calib_path).parent / "robot.toml"
    colour = tomllib.loads(toml.read_text()).get("gripper", {}).get("jaw_colour", "red") if toml.exists() else "red"
    return JAW_COLOURS[colour]


def world_xml(calib_path: Path, cache: Path | None = None, objects: list[dict] | None = None) -> str:
    """The world: the arm (its meshes from fetch()), lights, the wrist camera in the gripper body
    at the brain's TCP times T_tcp_cam; on a table at z = 0 (the desk), or for a robot with a base
    (base_of: LeKiwi) on its chassis in a room, the floor at z = 0, with the front camera."""
    folder = fetch() if cache is None else cache
    arm = (folder / ARM_XML).read_text()
    arm = arm.replace('meshdir="assets"', f'meshdir="{folder / "assets"}"')
    cam = wrist_camera(calib_path)
    intr = cam["K"]
    base = base_of(calib_path)
    # The TCP in the gripper body: the brain's (so101_kinematics, the URDF's gripper_frame_link).
    # The MJCF's gripperframe site has the same origin but is turned 90 deg about y (Nov 17: the
    # positions agree to 0.003 mm at 50 poses, the rotations by a constant 90 deg), and
    # T_tcp_cam was measured in the brain's frame.
    from gemma_bot.models import so101_kinematics

    body_tcp = so101_kinematics._TCP_TRANSFORM
    tcp = '<site group="3" name="gripperframe"'
    camera = _camera("wrist", body_tcp @ cam["T_tcp_cam"], intr)
    arm = arm.replace(tcp, camera + "\n                " + tcp, 1)
    # The desk arm lies folded at shoulder lift -101.4 deg (robot.toml [rest]), past the CAD's
    # +/-100: the real arm's calibration and the CAD differ by that much.
    arm = arm.replace('name="shoulder_lift" type="hinge" range="-1.7453292519943224 1.7453292519943366"',
                      f'name="shoulder_lift" type="hinge" range="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', 1)
    arm = arm.replace('joint="shoulder_lift" forcerange="-3.35 3.35" ctrlrange="-1.74533 1.74533"',
                      f'joint="shoulder_lift" forcerange="-3.35 3.35" ctrlrange="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', 1)
    # No contacts between the arm's own links: each collides as its mesh's convex hull, and folded
    # the hulls overlap (the real arm never leans on itself; the executor keeps it apart).
    if base is not None:
        arm = _on_chassis(arm, base)
    bodies = re.findall(r'<body name="([^"]+)"', arm)
    excludes = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(bodies) for b in bodies[i + 1:])
    # The desk arm's jaws are red (robot.toml jaw_colour), the model's yellow: the wrist camera sees
    # mostly them.
    for part in ("moving_jaw_so101_v1_material", "wrist_roll_follower_so101_v1_material"):
        arm = re.sub(rf'<material name="{part}" rgba="[^"]+"', f'<material name="{part}" rgba="{jaw_rgba(calib_path)}"', arm)
    body = arm[arm.index("<mujoco"):]
    body = body[body.index(">") + 1: body.rindex("</mujoco>")]
    room = base is not None
    xml = _world(body, excludes, objects, room=room)
    assets, slices = _jaw_slices(xml)
    for _, mesh in JAWS:  # the hull off, the slices beside it in the same body
        hull = re.search(rf'<geom type="mesh" class="collision"[^>]*mesh="{mesh}"[^>]*/>', body).group(0)
        body = body.replace(hull, hull.replace("<geom ", '<geom contype="0" conaffinity="0" ', 1) + "".join(slices[mesh]), 1)
    return _world(body, excludes, objects, assets, room=room)


# LeKiwi's chassis, primitives (its cameras see little of it): a deck under the arm's base, its
# front edge just behind the front camera, and three wheels where LeRobot's wheel matrix puts
# them (LeKiwi._body_to_wheel_raw: at 240, 0, 120 deg less 90, 0.125 m from the centre, 0.05 m
# radius). Arm-frame x of the deck's front edge: the front camera sits at 0.085 (convention).
DECK = {"centre_x": -0.04, "radius": 0.12, "bottom": 0.035, "rgba": "0.15 0.15 0.15 1"}  # convention: by eye
WHEELS = {"angles_deg": (150.0, -90.0, 30.0), "base_radius": 0.125, "radius": 0.05, "width": 0.03,
          "rgba": "0.1 0.1 0.1 1"}


def _on_chassis(arm: str, base: dict) -> str:
    """The arm's base body inside a chassis body on the floor (z = 0): x, y slides and a yaw
    hinge about the measured turn centre, the arm's base where the calibration puts it, the front
    camera in the arm's base at T_base_cam."""
    tcx, tcy = base["turn_centre"]
    h = base["arm_height"]
    front = _camera("front", base["front"]["T_base_cam"], base["front"]["K"])
    arm = re.sub(r'(<body name="base" pos=")[^"]+(")', rf'\g<1>{-tcx:.6f} {-tcy:.6f} {h:.6f}\2', arm, count=1)
    arm = re.sub(r'(<body name="base"[^>]*>)', lambda m: m.group(1) + "\n      " + front, arm, count=1)
    dx = DECK["centre_x"] - tcx
    wheels = "\n".join(
        f'      <geom type="cylinder" size="{WHEELS["radius"]} {WHEELS["width"] / 2}" '
        f'pos="{WHEELS["base_radius"] * np.cos(np.radians(a)):.4f} {WHEELS["base_radius"] * np.sin(np.radians(a)):.4f} {WHEELS["radius"]}" '
        f'euler="0 {np.pi / 2:.5f} {np.radians(a):.5f}" rgba="{WHEELS["rgba"]}" contype="0" conaffinity="0"/>'
        for a in WHEELS["angles_deg"])
    chassis = f"""<worldbody>
    <body name="chassis" pos="0 0 0">
      <joint name="base_x" type="slide" axis="1 0 0"/>
      <joint name="base_y" type="slide" axis="0 1 0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1"/>
      <inertial pos="{dx:.4f} {-tcy:.4f} {h / 2:.4f}" mass="2.0" diaginertia="0.02 0.02 0.03"/>
      <geom name="deck" type="cylinder" size="{DECK['radius']} {(h - DECK['bottom']) / 2:.4f}" pos="{dx:.4f} {-tcy:.4f} {(h + DECK['bottom']) / 2:.4f}" rgba="{DECK['rgba']}"/>
{wheels}"""
    arm = arm.replace("<worldbody>", chassis, 1)
    return arm.replace("</worldbody>", "    </body>\n  </worldbody>", 1)


ROOM_HALF_M = 1.5  # convention: a 3 x 3 m room, LeKiwi's driving space
ROOM_WALL_M = 1.0  # convention: tall enough to fill the front camera's horizon


def _world(body: str, excludes: str, objects, extra_assets: str = "", room: bool = False) -> str:
    floor = ('<geom name="table" type="plane" size="0.6 0.6 0.01" material="table"/>' if not room else
             f'<geom name="floor" type="plane" size="{ROOM_HALF_M} {ROOM_HALF_M} 0.01" material="floor"/>\n' +
             "\n".join(f'    <geom type="box" size="{sx} {sy} {ROOM_WALL_M / 2}" pos="{px} {py} {ROOM_WALL_M / 2}" rgba="0.82 0.82 0.80 1"/>'
                       for sx, sy, px, py in ((0.01, ROOM_HALF_M, ROOM_HALF_M, 0), (0.01, ROOM_HALF_M, -ROOM_HALF_M, 0),
                                              (ROOM_HALF_M, 0.01, 0, ROOM_HALF_M), (ROOM_HALF_M, 0.01, 0, -ROOM_HALF_M))) +
             # a dark bookshelf and white drawers on the far wall, as the front camera sees in LeKiwi's room
             f'\n    <geom type="box" size="0.02 0.45 0.45" pos="{ROOM_HALF_M - 0.03} 0.25 0.45" rgba="0.12 0.12 0.14 1"/>'
             f'\n    <geom type="box" size="0.2 0.25 0.35" pos="{ROOM_HALF_M - 0.21} -0.6 0.35" rgba="0.92 0.92 0.92 1"/>')
    return f"""<mujoco model="so101_sim">
  <option timestep="0.002" {GRIP_OPTION}/>
  <visual>
    <headlight diffuse="0.3 0.3 0.3" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
  </visual>
  <asset>
    <texture name="table" type="2d" builtin="flat" rgb1="0.42 0.27 0.18" rgb2="0.36 0.22 0.14" mark="random" random="0.3" markrgb="0.48 0.32 0.22" width="512" height="512"/>
    <material name="table" texture="table" texrepeat="4 4" reflectance="0.05"/>
    <!-- LeKiwi's room: light, greyish wood, a little sheen (its front frames, Nov 17) -->
    <texture name="floor" type="2d" builtin="flat" rgb1="0.64 0.59 0.53" rgb2="0.58 0.53 0.47" mark="random" random="0.25" markrgb="0.70 0.65 0.58" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="12 12" reflectance="0.02"/>
{extra_assets}
  </asset>
  <worldbody>
    <light pos="0.2 0 {2.4 if room else 1.2}" dir="0 0 -1" diffuse="0.45 0.45 0.45"/>
    {floor}
{"".join(object_xml(o) + chr(10) for o in objects or [])}  </worldbody>
{body}
  <contact>
{excludes}
  </contact>
</mujoco>"""


# --- the scene's objects ---

# A 2x4 LEGO brick: 31.8 x 15.8 mm, 9.6 mm body plus 1.8 mm studs (11.4 mm), ~2.3 g; its
# colour picked to look like the owner's dark green brick in the wrist frames.
BRICK = {"size": (0.0318, 0.0158, 0.0096), "stud_r": 0.0024, "stud_h": 0.0018, "mass": 0.0023}
# The owner's grey paper bowl: 2.5 cm tall (the owner, Nov 17); 11 cm across by eye from the wrist
# frames (convention: not measured). Off-white with a green stripe, as it looks in the frames.
BOWL = {"diameter": 0.11, "height": 0.025, "wall": 0.0015, "segments": 32, "mass": 0.006}
COLOURS = {"dark green": "0.02 0.40 0.20 1", "red": "0.80 0.06 0.05 1", "light green": "0.45 0.80 0.25 1",
           "bowl": "0.78 0.77 0.73 1", "stripe": "0.20 0.45 0.25 1"}


def brick_xml(name: str, colour: str = "dark green") -> str:
    lx, ly, lz = BRICK["size"]
    rgba = COLOURS.get(colour, colour)
    studs = "\n".join(
        f'      <geom type="cylinder" size="{BRICK["stud_r"]} {BRICK["stud_h"] / 2}" pos="{(i - 1.5) * lx / 4:.5f} {(j - 0.5) * ly / 2:.5f} {lz / 2 + BRICK["stud_h"] / 2:.5f}" rgba="{rgba}" mass="0" contype="0" conaffinity="0"/>'
        for i in range(4) for j in range(2))
    return f"""    <body name="{name}" pos="0.2 0 {lz / 2 + 0.0005:.5f}">
      <freejoint name="{name}"/>
      <geom type="box" size="{lx / 2} {ly / 2} {lz / 2}" rgba="{rgba}" mass="{BRICK['mass']}" friction="1 0.005 0.0001" {GRIP_CONTACT}/>
{studs}
    </body>"""


def bowl_xml(name: str) -> str:
    r, h, t, n = BOWL["diameter"] / 2, BOWL["height"], BOWL["wall"], BOWL["segments"]
    seg = 2 * np.pi * r / n
    walls = []
    for k in range(n):
        a = 2 * np.pi * k / n
        walls.append(f'      <geom type="box" size="{t / 2} {seg / 2 + 0.0004:.5f} {h / 2}" pos="{r * np.cos(a):.5f} {r * np.sin(a):.5f} {h / 2}" euler="0 0 {a:.5f}" rgba="{COLOURS["bowl"]}" mass="{BOWL["mass"] * 0.8 / n:.6f}" {GRIP_CONTACT}/>')
        walls.append(f'      <geom type="box" size="0.0002 {seg / 2 + 0.0004:.5f} 0.002" pos="{(r + t / 2 + 0.0002) * np.cos(a):.5f} {(r + t / 2 + 0.0002) * np.sin(a):.5f} {0.65 * h:.5f}" euler="0 0 {a:.5f}" rgba="{COLOURS["stripe"]}" mass="0" contype="0" conaffinity="0"/>')
    wall_xml = "\n".join(walls)
    return f"""    <body name="{name}" pos="0.18 -0.08 0">
      <freejoint name="{name}"/>
      <geom type="cylinder" size="{r} 0.001" pos="0 0 0.001" rgba="{COLOURS['bowl']}" mass="{BOWL['mass'] * 0.2}"/>
{wall_xml}
    </body>"""


def body_name(name: str) -> str:
    """A scene object's name ("dark green brick") as its MuJoCo body's ("dark_green_brick")."""
    return name.replace(" ", "_")


def object_xml(obj: dict) -> str:
    """One scene object ({kind: brick | bowl, name, colour}), placed later (SimWorld.place)."""
    if obj["kind"] == "brick":
        return brick_xml(body_name(obj["name"]), obj.get("colour", "dark green"))
    if obj["kind"] == "bowl":
        return bowl_xml(body_name(obj["name"]))
    raise ValueError(f"no such scene object kind: {obj['kind']}")


def load(calib_path: Path):
    import mujoco

    return mujoco.MjModel.from_xml_string(world_xml(calib_path))
