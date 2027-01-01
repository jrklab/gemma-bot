"""The simulated SO-101's MuJoCo world: TheRobotStudio's SO-101 model (Apache-2.0), a table and
the wrist camera where the desk arm's calibration puts it.

The arm model is TheRobotStudio/SO-ARM100's Simulation/SO101/so101_new_calib.xml, the same
"new calibration" URDF the brain's kinematics (gemma_bot.models.so101_kinematics) was taken
from. Its meshes are ~16 MB, each over the repo's large-file limit, so they aren't in git:
fetch() downloads the pinned commit's files once into ~/.cache/gemma-bot/so101_model/<commit>/.

With the ParaFlex gripper (robot.toml [arm] model "so101_paraflex"), the arm is ParaFlex's own MJCF
(FrederikHasecke/paraflex-gripper, simulation/so101_paraflex.xml, Apache-2.0; built from the same
SO-ARM100 commit), fetched the same way (fetch_paraflex): its Fin Ray fins bend as its author fitted
them; paraflex_arm() drives its jaws from a servo hinge, as the stock gripper's.

World frame = the arm's base frame (so101_kinematics): x forward, z up, the table at z = 0.
"""

from __future__ import annotations

import functools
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


PARAFLEX_XML = "so101_paraflex.xml"


def paraflex_cache() -> Path:
    from gemma_bot.models import so101_paraflex

    return Path.home() / ".cache" / "gemma-bot" / "paraflex_model" / so101_paraflex.PARAFLEX_COMMIT


def fetch_paraflex(cache: Path | None = None) -> Path:
    """ParaFlex's SO-101 MJCF, the meshes it names and its licence and notices, downloaded once; the
    folder holding them (the xml's meshdir "assets" beside it)."""
    from gemma_bot.models import so101_paraflex

    cache = paraflex_cache() if cache is None else cache
    xml = cache / PARAFLEX_XML
    if not xml.exists():
        base = f"https://raw.githubusercontent.com/{so101_paraflex.PARAFLEX_REPO}/{so101_paraflex.PARAFLEX_COMMIT}"
        cache.mkdir(parents=True, exist_ok=True)
        text = urllib.request.urlopen(f"{base}/simulation/{PARAFLEX_XML}", timeout=60).read().decode()
        for mesh in sorted(set(re.findall(r'file="([^"]+)"', text))):
            out = cache / "assets" / mesh
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(urllib.request.urlopen(f"{base}/simulation/assets/{mesh}", timeout=120).read())
        for name in ("LICENSE", "NOTICE"):
            (cache / name).write_bytes(urllib.request.urlopen(f"{base}/{name}", timeout=60).read())
        xml.write_text(text)  # last: a complete folder is one with the xml
    return cache


# ParaFlex's print on the desk arm (the owner's photo, Dec 11): a red body, black TPU fins.
PARAFLEX_RGBA = {"paraflex_pla": "0.80 0.10 0.15 1", "paraflex_tpu": "0.06 0.06 0.06 1"}  # convention: by eye
# The servo's own joint dynamics (TheRobotStudio's sts3215 class), which ParaFlex's model reflected
# onto the left jaw through the pinion (armature 208.227, damping 228.59, friction 4.48 there).
SERVO_JOINT = 'armature="0.028" damping="0.0307" frictionloss="0.052"'
# The servo's force cap at the pinion: ParaFlex's fit to its measured grip (0.171622 N m, 7.4 N between
# the fins), doubled because the sim's bus writes the gripper's torque limit at half (bus.GRIPPER_TORQUE_LIMIT).
PARAFLEX_FORCE_NM = 2 * 0.171622


def paraflex_arm(folder: Path) -> str:
    """ParaFlex's MJCF with its jaws driven as the stock gripper is: a hinge joint "gripper" (the
    servo's angle from the closed end, 0..SERVO_RANGE_RAD) under a position actuator of that name,
    the left jaw tied to it through the pinion (an equality: jaw = JAW_CLOSED_M + PINION_RADIUS_M x
    angle) and the right jaw to the left as before; the servo's dynamics on the hinge, not reflected
    onto the jaw. Coloured as the owner's print."""
    from gemma_bot.models import so101_paraflex as pf

    arm = (folder / PARAFLEX_XML).read_text().replace('meshdir="assets"', f'meshdir="{folder / "assets"}"')
    left = re.search(r'<joint name="paraflex_left_jaw"[^>]*/>', arm).group(0)
    jaw = re.sub(r' armature="[^"]+"', ' armature="0.01"', left)
    jaw = re.sub(r' damping="[^"]+"', ' damping="0.1"', jaw)
    jaw = re.sub(r' frictionloss="[^"]+"', "", jaw)
    arm = arm.replace(left, jaw, 1)
    site = re.search(r'<site name="gripperframe"[^>]*/>', arm).group(0)
    hinge = (f'<body name="paraflex_servo"><inertial pos="0 0 0" mass="0.001" diaginertia="1e-8 1e-8 1e-8"/>'  # convention: massless
             f'<joint name="gripper" type="hinge" axis="0 0 1" range="0 {pf.SERVO_RANGE_RAD}" {SERVO_JOINT}/></body>')
    arm = arm.replace(site, site + "\n                " + hinge, 1)
    arm = arm.replace("</equality>", f'  <joint name="paraflex_drive" joint1="paraflex_left_jaw" joint2="gripper" '
                      f'polycoef="{pf.JAW_CLOSED_M} {pf.PINION_RADIUS_M:.8g} 0 0 0" solref="0.002"/>\n  </equality>', 1)
    act = re.search(r'<general name="gripper"[^>]*/>', arm).group(0)
    arm = arm.replace(act, f'<general name="gripper" class="sts3215" joint="gripper" ctrlrange="0 {pf.SERVO_RANGE_RAD}" '
                      f'forcerange="-{PARAFLEX_FORCE_NM:.6g} {PARAFLEX_FORCE_NM:.6g}"/>', 1)
    for name, rgba in PARAFLEX_RGBA.items():
        arm = re.sub(rf'<material name="{name}" rgba="[^"]+"', f'<material name="{name}" rgba="{rgba}"', arm)
    return arm


def arm_model(calib_path: Path) -> str:
    """The robot's arm model (its robot.toml [arm] model, beside its calib.json)."""
    import tomllib

    toml = Path(calib_path).parent / "robot.toml"
    return tomllib.loads(toml.read_text()).get("arm", {}).get("model", "so101_new_calib") if toml.exists() else "so101_new_calib"


def wrist_camera(calib_path: Path) -> dict:
    """The wrist camera's intrinsics, its lens's distortion and its pose in the TCP frame (the
    robot's calib.json)."""
    cam = json.loads(Path(calib_path).read_text())["cameras"]["value"]["wrist"]
    return {"K": np.array(cam["K"]), "dist": np.array(cam["dist"], float), "T_tcp_cam": np.array(cam["T_tcp_cam"])}


UNDISTORT_CRITERIA = (3, 50, 1e-10)  # convention: cv2 COUNT | EPS, to convergence (the brain's cameras.py)


def lens(intr, dist, size: tuple[int, int] = (WIDTH, HEIGHT)) -> dict:
    """How a camera with this lens is drawn: MuJoCo's camera is a pinhole, so it renders a wider
    pinhole view (the same focal lengths, `size` big enough for every pixel of the lens's frame,
    the principal point (its "K") moved by the margin), and `remap` (cv2.remap's map_x, map_y) takes
    that render to the frame (`size`, 640x480 unless given) the real lens makes: each frame pixel from where its ray
    falls in the pinhole render. No distortion: the frame size, no remap. Nov 18: the replay of
    LeKiwi's run 20261117T195617-plan put the bowl filling the wrist frame 35-45 px off where
    the real lens (k1 -0.42) showed it; the corners move ~100 px."""
    return _lens(tuple(np.asarray(intr, float).ravel()), tuple(np.asarray(dist, float).ravel()), tuple(size))


@functools.lru_cache(maxsize=8)
def _lens(k: tuple, d: tuple, size: tuple[int, int] = (WIDTH, HEIGHT)) -> dict:
    import cv2

    intr, dist = np.array(k).reshape(3, 3), np.array(d)
    width, height = size
    if not np.any(dist):
        return {"K": intr, "dist": dist, "size": (width, height), "remap": None}
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    px = np.stack([u.ravel(), v.ravel()], -1).reshape(-1, 1, 2)
    if hasattr(cv2, "undistortPointsIter"):
        n = cv2.undistortPointsIter(px, intr, dist, None, None, UNDISTORT_CRITERIA)
    else:
        n = cv2.undistortPoints(px, intr, dist, criteria=UNDISTORT_CRITERIA)
    n = n.reshape(-1, 2)
    x, y = intr[0, 0] * n[:, 0] + intr[0, 2], intr[1, 1] * n[:, 1] + intr[1, 2]
    ox, oy = int(np.ceil(max(0.0, -x.min()))) + 1, int(np.ceil(max(0.0, -y.min()))) + 1  # convention: 1 px spare
    size = (int(np.ceil(x.max())) + ox + 2, int(np.ceil(y.max())) + oy + 2)
    wide = intr.copy()
    wide[0, 2] += ox
    wide[1, 2] += oy
    remap = ((x + ox).reshape(height, width).astype(np.float32), (y + oy).reshape(height, width).astype(np.float32))
    return {"K": wide, "dist": dist, "size": size, "remap": remap}


def lenses(calib_path: Path) -> dict[str, dict]:
    """Each camera's lens (lens()): the wrist's, and the front's on a robot with a base."""
    value = json.loads(Path(calib_path).read_text())["cameras"]["value"]
    return {name: lens(value[name]["K"], value[name]["dist"]) for name in ("wrist", "front") if name in value
            and (name == "wrist" or "base_turn_centre" in value)}


def frame(image: np.ndarray, lens_: dict) -> np.ndarray:
    """A camera's frame from its pinhole render: through the lens's remap, if it has one."""
    if lens_["remap"] is None:
        return image
    import cv2

    return cv2.remap(image, *lens_["remap"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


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
# And no slip once held: a soft contact under a steady load creeps, as the joints' friction did. The
# tennis ball crept down through the jaws while held still, 4 mm in 10 s on the bench and out of them
# 3.6 s after a pick (run 20261118T174456-skills-pick, Nov 18; the owner watched it fall). MuJoCo's
# no-slip pass after the solver: 1 iteration 0.6 mm in 10 s, 2: 0.2, 3: 0.0. It costs: a 2 ms step of
# LeKiwi's room 104 us without it, 527 with 3 (3.8x real time), 872 with 10.
GRIP_OPTION = 'cone="elliptic" impratio="10" noslip_iterations="3"'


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


def _camera(name: str, pose: np.ndarray, lens_: dict) -> str:
    """A MuJoCo camera at `pose` (OpenCV's frame in its body) drawing a lens's pinhole render
    (lens(): its K and size)."""
    rot_mj = pose[:3, :3] @ CV_TO_MJ
    intr, (w, h) = lens_["K"], lens_["size"]
    # MuJoCo's principal point offset is the image centre minus OpenCV's (cx, cy) (Nov 17: the
    # other sign put a rendered ball twice the offset off, (+32, -11) px, at every pose).
    return (f'<camera name="{name}" pos="{" ".join(f"{v:.9g}" for v in pose[:3, 3])}" quat="{_quat(rot_mj)}" '
            f'resolution="{w} {h}" focalpixel="{intr[0, 0]:.6g} {intr[1, 1]:.6g}" '
            f'principalpixel="{w / 2 - intr[0, 2]:.6g} {h / 2 - intr[1, 2]:.6g}" sensorsize="{w} {h}"/>')


def base_of(calib_path: Path) -> dict | None:
    """A robot's base from its calibration (LeKiwi's): the arm base's height over the floor and
    the turn centre in the arm's frame; None for an arm on a table (the desk's)."""
    value = json.loads(Path(calib_path).read_text())["cameras"]["value"]
    if "base_turn_centre" not in value:
        return None
    return {"arm_height": -float(value["floor_z"]), "turn_centre": [float(v) for v in value["base_turn_centre"]],
            "front": {"K": np.array(value["front"]["K"]), "dist": np.array(value["front"]["dist"], float),
                      "T_base_cam": np.array(value["front"]["T_base_cam"])}}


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
    paraflex = arm_model(calib_path) == "so101_paraflex"
    if paraflex:
        arm = paraflex_arm(fetch_paraflex(cache))
    else:
        folder = fetch() if cache is None else cache
        arm = (folder / ARM_XML).read_text()
        arm = arm.replace('meshdir="assets"', f'meshdir="{folder / "assets"}"')
    cam = wrist_camera(calib_path)
    base = base_of(calib_path)
    # The TCP in the gripper body: the brain's (so101_kinematics, the URDF's gripper_frame_link).
    # The MJCF's gripperframe site has the same origin but is turned 90 deg about y (Nov 17: the
    # positions agree to 0.003 mm at 50 poses, the rotations by a constant 90 deg), and
    # T_tcp_cam was measured in the brain's frame.
    # ParaFlex's: its gripperframe site is its URDF's gripper_frame_link, the arm model's TCP.
    from gemma_bot.models import so101_kinematics, so101_paraflex

    body_tcp = (so101_paraflex.CHAIN if paraflex else so101_kinematics.CHAIN)._TCP_TRANSFORM
    tcp = re.search(r'<site[^>]*name="gripperframe"', arm).group(0)
    camera = _camera("wrist", body_tcp @ cam["T_tcp_cam"], lens(cam["K"], cam["dist"]))
    arm = arm.replace(tcp, camera + "\n                " + tcp, 1)
    # The desk arm lies folded at shoulder lift -101.4 deg (robot.toml [rest]), past the CAD's
    # +/-100: the real arm's calibration and the CAD differ by that much.
    joint = re.search(r'<joint [^>]*name="shoulder_lift"[^>]*/>', arm).group(0)
    arm = arm.replace(joint, re.sub(r'range="[^"]+"', f'range="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', joint), 1)
    act = re.search(r'<[a-z]+ [^>]*joint="shoulder_lift"[^>]*/>', arm).group(0)
    arm = arm.replace(act, re.sub(r'ctrlrange="[^"]+"', f'ctrlrange="-{SHOULDER_LIFT_LIMIT} {SHOULDER_LIFT_LIMIT}"', act), 1)
    # No contacts between the arm's own links: each collides as its mesh's convex hull, and folded
    # the hulls overlap (the real arm never leans on itself; the executor keeps it apart).
    chassis_assets = ""
    if base is not None:
        arm, chassis_assets = _on_chassis(arm, base)
    bodies = re.findall(r'<body name="([^"]+)"', arm)
    excludes = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for i, a in enumerate(bodies) for b in bodies[i + 1:])
    if base is not None:  # the chassis rides on the floor through its joints, not its parts' contacts
        excludes += '\n    <exclude body1="world" body2="chassis"/>'
    # The desk arm's jaws are red (robot.toml jaw_colour), the model's yellow: the wrist camera sees
    # mostly them.
    for part in () if paraflex else ("moving_jaw_so101_v1_material", "wrist_roll_follower_so101_v1_material"):
        arm = re.sub(rf'<material name="{part}" rgba="[^"]+"', f'<material name="{part}" rgba="{jaw_rgba(calib_path)}"', arm)
    body = arm[arm.index("<mujoco"):]
    body = body[body.index(">") + 1: body.rindex("</mujoco>")]
    room = base is not None
    sizes = [v["size"] for v in lenses(calib_path).values()]
    offscreen = (max(w for w, _ in sizes), max(h for _, h in sizes))  # every camera's pinhole render fits
    xml = _world(body, excludes, objects, chassis_assets, room=room, offscreen=offscreen)
    if paraflex:  # its fins collide as their segments' hulls (ParaFlex's model), not sliced
        return xml
    assets, slices = _jaw_slices(xml)
    for _, mesh in JAWS:  # the hull off, the slices beside it in the same body
        hull = re.search(rf'<geom type="mesh" class="collision"[^>]*mesh="{mesh}"[^>]*/>', body).group(0)
        body = body.replace(hull, hull.replace("<geom ", '<geom contype="0" conaffinity="0" ', 1) + "".join(slices[mesh]), 1)
    return _world(body, excludes, objects, chassis_assets + "\n" + assets, room=room, offscreen=offscreen)


# LeKiwi's chassis: the LeKiwi project's own parts (lekiwi_chassis.py), the owner's printed wheels
# drawn as cylinders at its wheel shafts. Every part collides (its mesh's hull) with the scene but
# not the floor or the arm.
CHASSIS_RGBA = {"plate": "0.85 0.85 0.85 1", "motor": "0.1 0.1 0.1 1", "other": "0.25 0.25 0.25 1"}  # convention: by eye
WHEEL_WIDTH_M = 0.045  # the printed wheel's depth (its README)
WHEEL_OUT_M = 0.02  # convention: the wheel's middle this far out along its shaft from the CAD's joint


def _z_to(axis) -> str:
    """A quaternion turning +z onto `axis`."""
    import mujoco

    a = np.asarray(axis, float) / np.linalg.norm(axis)
    q = np.zeros(4)
    mujoco.mju_quatZ2Vec(q, a)
    return " ".join(f"{v:.6g}" for v in q)


def _on_chassis(arm: str, base: dict) -> tuple[str, str]:
    """The arm's base body inside a chassis body on the floor (z = 0): x, y slides and a yaw
    hinge about the measured turn centre, the arm's base where the calibration puts it, the front
    camera in the arm's base at T_base_cam, the chassis's parts around it. (arm, mesh assets)."""
    from gemma_bot.sim import lekiwi_chassis

    tcx, tcy = base["turn_centre"]
    h = base["arm_height"]
    front = _camera("front", base["front"]["T_base_cam"], lens(base["front"]["K"], base["front"]["dist"]))
    arm = re.sub(r'(<body name="base" pos=")[^"]+(")', rf'\g<1>{-tcx:.6f} {-tcy:.6f} {h:.6f}\2', arm, count=1)
    arm = re.sub(r'(<body name="base"[^>]*>)', lambda m: m.group(1) + "\n      " + front, arm, count=1)
    chassis = lekiwi_chassis.placed(base["turn_centre"], h)
    to_chassis = np.eye(4)
    to_chassis[:3, 3] = (-tcx, -tcy, h)  # the arm's frame in the chassis's (its origin the turn centre, on the floor)
    assets, geoms = [], []
    for k, (path, pose, scale) in enumerate(chassis["parts"]):
        if "Camera-Model" in path:  # the CAD's camera body: the simulated camera is that camera, inside it
            continue  # (drawn, its edge filled the front view's top right: the owner, Nov 18)
        t = to_chassis @ pose
        kind = "plate" if "plate" in path else "motor" if "Servo_Motor" in path else "other"
        assets.append(f'    <mesh name="lekiwi_part{k}" file="{path}" scale="{scale} {scale} {scale}"/>')
        geoms.append(f'      <geom type="mesh" mesh="lekiwi_part{k}" pos="{" ".join(f"{v:.6f}" for v in t[:3, 3])}" '
                     f'quat="{_quat(t[:3, :3])}" rgba="{CHASSIS_RGBA[kind]}"/>')
    for centre, axis in chassis["wheels"]:
        c = (to_chassis @ np.append(centre, 1))[:3] + WHEEL_OUT_M * np.asarray(axis) / np.linalg.norm(axis)
        geoms.append(f'      <geom type="cylinder" size="{lekiwi_chassis.WHEEL_RADIUS_M} {WHEEL_WIDTH_M / 2}" '
                     f'pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" quat="{_z_to(axis)}" rgba="0.92 0.92 0.92 1" contype="0" conaffinity="0"/>')
    body = f"""<worldbody>
    <body name="chassis" pos="0 0 0">
      <joint name="base_x" type="slide" axis="1 0 0"/>
      <joint name="base_y" type="slide" axis="0 1 0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1"/>
      <inertial pos="{0.03 - tcx:.4f} {-tcy:.4f} {h / 2:.4f}" mass="2.0" diaginertia="0.02 0.02 0.03"/>
{chr(10).join(geoms)}"""
    arm = arm.replace("<worldbody>", body, 1)
    arm = arm.replace("</worldbody>", "    </body>\n  </worldbody>", 1)
    # The base's motion: velocity actuators on its three joints (world.py turns the wheels' body
    # velocity into them each step). Stiff and strong enough to follow a command within a few ms
    # and push a box (convention: LeKiwi's ~2 kg chassis).
    drives = "\n".join(f'    <velocity name="{j}" joint="{j}" kv="{kv}" forcerange="-{f} {f}"/>'
                        for j, kv, f in (("base_x", 400, 40), ("base_y", 400, 40), ("base_yaw", 20, 4)))
    arm = arm.replace("<actuator>", "<actuator>\n" + drives, 1)
    return arm, "\n".join(assets)


# The cameras' near clipping plane, m. MuJoCo's is a share of the model's extent (0.01): LeKiwi's
# room made it 6.2 cm, nearer the wrist camera than the moving jaw, so the jaw was drawn cut open
# (owner, Nov 18). znear is that share; the extent is ~6 m with the room (~0.5 m for the desk).
NEAR_M = 0.005  # convention: closer than any of the gripper's own parts to its camera
ROOM_HALF_M = 1.5  # convention: a 3 x 3 m room, LeKiwi's driving space
ROOM_WALL_M = 1.0  # convention: tall enough to fill the front camera's horizon
# The walls as LeKiwi's front camera sees its room above the floor's horizon: clutter, mostly dark
# (textures.wall_png), its shade fitted to the robot's front frames (558, Nov 14-17): above the
# horizon median L* 9.4, 0.18 of the floor's below it; the sim (8 headings from the room's middle,
# lens, sensor, JPEG) 10.0 and 0.18 at 0.6. The plain light walls (0.82) read 43.1, 1.24 of the
# floor's: the exposure darkened the floor and everything on it, and Gemma lost the paper bowl past
# 0.6 m. Not fitted: the spread (the robot's 16 L*, the sim's 6).
WALL_SHADE = 0.6


# LeKiwi's room's light: the owner's several ceiling lights as a grid of overhead lights, each
# casting its own shadow, so the shadows come out soft and overlapping; the rest as ambient (light
# off the walls and ceiling). No light at the camera (MuJoCo's headlight): the robot carries none.
# The ambient share, the floor and the room's objects' colours (scenes/room.toml, textures.BALL_RGB)
# fitted by tools/sim_look_fit.py, Nov 18: each object's brightness over the floor's in the wrist
# look (the robot's 210 ball, 61 brick, 6 bowl finds: 1.48, 0.72, 1.32; the sim 1.47, 0.67, 1.28)
# and from the front (ball 1.17, brick 0.53; the sim 1.30, 0.51). The colours start from the robot's
# object over floor in display RGB (ball 1.30 1.57 1.24, brick 1.28 0.36 0.57, bowl 1.29 1.31 1.35
# times the floor's grey), the ball 1.25x and the brick 1.08x that to make up the shading of their
# own shapes. The single light with the camera's headlight before had the ball at 1.11, the brick 0.56.
ROOM_LIGHT_GRID = (2, 2)  # lights along x, y: each casting a shadow costs ~10 ms a frame (1: 17 ms, 4: 37, 6: 60-70)
ROOM_LIGHT_SPAN_M = (3.0, 3.0)  # the whole room: no light straight over the start, as a real ceiling light rarely is over the robot (Nov 18: lights at +/-0.5 m put the arm's shadow on the ball under the wrist camera, and the colour snap cut its shaded side off)
ROOM_LIGHT_Z_M = 2.4  # convention: a ceiling's height
ROOM_DIFFUSE = 0.45  # all the lights together (the exposure takes out the level: only the share counts)
ROOM_AMBIENT = 0.6
# The room's floor: a grey wood (the sensor's white balance takes out its tint), as a base colour, a
# second one and the grain's marks (0-1 RGB).
FLOOR_RGB = ((0.5, 0.5, 0.5), (0.4, 0.4, 0.4), (0.7, 0.7, 0.7))


def _lights(room: bool) -> str:
    if not room:
        return '<light pos="0.2 0 1.2" dir="0 0 -1" diffuse="0.45 0.45 0.45"/>'
    nx, ny = ROOM_LIGHT_GRID
    each = ROOM_DIFFUSE / (nx * ny)
    out = []
    for i in range(nx):
        for j in range(ny):
            x = (i + 0.5) / nx * ROOM_LIGHT_SPAN_M[0] - ROOM_LIGHT_SPAN_M[0] / 2
            y = (j + 0.5) / ny * ROOM_LIGHT_SPAN_M[1] - ROOM_LIGHT_SPAN_M[1] / 2
            out.append(f'<light name="room_light_{i}_{j}" pos="{x:.3f} {y:.3f} {ROOM_LIGHT_Z_M}" dir="0 0 -1" directional="false" '
                       f'diffuse="{each:.4f} {each:.4f} {each:.4f}" specular="0 0 0" castshadow="true"/>')
    return "\n    ".join(out)


def _rgb(c) -> str:
    return " ".join(f"{v:.3f}" for v in c)


def _world(body: str, excludes: str, objects, extra_assets: str = "", room: bool = False,
           offscreen: tuple[int, int] = (WIDTH, HEIGHT), table_half_m: float = 0.6) -> str:

    from gemma_bot.sim import textures
    floor = (f'<geom name="table" type="plane" size="{table_half_m} {table_half_m} 0.01" material="table"/>' if not room else
             f'<geom name="floor" type="plane" size="{ROOM_HALF_M} {ROOM_HALF_M} 0.01" material="floor"/>\n' +
             "\n".join(f'    <geom type="box" size="{sx} {sy} {ROOM_WALL_M / 2}" pos="{px} {py} {ROOM_WALL_M / 2}" material="wall"/>'
                       for sx, sy, px, py in ((0.01, ROOM_HALF_M, ROOM_HALF_M, 0), (0.01, ROOM_HALF_M, -ROOM_HALF_M, 0),
                                              (ROOM_HALF_M, 0.01, 0, ROOM_HALF_M), (ROOM_HALF_M, 0.01, 0, -ROOM_HALF_M))) +
             # a wooden bookshelf and white drawers on the far wall, as the front camera sees in LeKiwi's room (not black:
             # the marked box's top is found against what's behind it, and a black shelf hid it)
             f'\n    <geom type="box" size="0.02 0.45 0.45" pos="{ROOM_HALF_M - 0.03} 0.25 0.45" rgba="0.33 0.24 0.17 1"/>'
             f'\n    <geom type="box" size="0.2 0.25 0.35" pos="{ROOM_HALF_M - 0.21} -0.6 0.35" rgba="0.92 0.92 0.92 1"/>')
    return f"""<mujoco model="so101_sim">
  <option timestep="0.002" {GRIP_OPTION}/>
  <visual>
    {f'<headlight diffuse="0 0 0" ambient="{ROOM_AMBIENT} {ROOM_AMBIENT} {ROOM_AMBIENT}" specular="0 0 0"/>' if room else
     '<headlight diffuse="0.3 0.3 0.3" ambient="0.3 0.3 0.3" specular="0 0 0"/>'}
    <global offwidth="{offscreen[0]}" offheight="{offscreen[1]}"/>
    <map znear="{NEAR_M / 6.0:.6f}"/>
  </visual>
  <asset>
    <texture name="table" type="2d" builtin="flat" rgb1="0.42 0.27 0.18" rgb2="0.36 0.22 0.14" mark="random" random="0.3" markrgb="0.48 0.32 0.22" width="512" height="512"/>
    <material name="table" texture="table" texrepeat="4 4" reflectance="0.05"/>
    <!-- LeKiwi's room: light, greyish wood, a little sheen (its front frames, Nov 17) -->
    <texture name="floor" type="2d" builtin="flat" rgb1="{_rgb(FLOOR_RGB[0])}" rgb2="{_rgb(FLOOR_RGB[1])}" mark="random" random="0.25" markrgb="{_rgb(FLOOR_RGB[2])}" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="12 12" reflectance="0.02"/>
    <texture name="wall" type="2d" file="{textures.wall_png(WALL_SHADE)}"/>
    <material name="wall" texture="wall" texuniform="true" texrepeat="0.33 1"/>
{object_assets(objects or [])}
{extra_assets}
  </asset>
  <worldbody>
    {_lights(room)}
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
           "white": "0.92 0.92 0.90 1", "black": "0.07 0.07 0.07 1", "dark blue": "0.12 0.13 0.22 1",
           "bowl": "0.78 0.77 0.73 1", "stripe": "0.20 0.45 0.25 1",
           "yellow": "0.95 0.78 0.10 1", "pink": "0.93 0.62 0.70 1"}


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


def bowl_xml(name: str, diameter: float | None = None, height: float | None = None, rgba: str | None = None,
             base_diameter: float | None = None, band=None, outside: str | None = None) -> str:
    """A thin-walled bowl, BOWL's unless the scene gives its size: `diameter` across the rim,
    `base_diameter` across the base (None: straight), and its printed band (centre and height as
    shares of the bowl's height, its RGBA; None: BOWL's thin stripe at 0.65), and its outside's own
    colour (`outside`, a skin over the wall; None: the wall's). LeKiwi's paper bowl:
    6.3 cm tall, 9.5 cm across, tapered (configs/lekiwi_sim/scenes/room.toml)."""
    rt, h, t, n = (diameter or BOWL["diameter"]) / 2, height or BOWL["height"], BOWL["wall"], BOWL["segments"]
    rb = (base_diameter or 2 * rt) / 2
    tilt = float(np.arctan2(rt - rb, h))
    slant = float(np.hypot(h, rt - rb))
    centre, share, band_rgba = band if band is not None else (0.65, 0.004 / h, COLOURS["stripe"])
    rm = (rt + rb) / 2
    walls = []
    for k in range(n):
        a = 2 * np.pi * k / n
        ca, sa, ct, st = np.cos(a), np.sin(a), np.cos(tilt), np.sin(tilt)
        q = _quat(np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]))  # yaw, then the taper's tilt
        seg = 2 * np.pi * rm / n
        walls.append(f'      <geom type="box" size="{t / 2} {seg / 2 + 0.0004:.5f} {slant / 2:.5f}" pos="{rm * np.cos(a):.5f} {rm * np.sin(a):.5f} {h / 2}" quat="{q}" rgba="{rgba or COLOURS["bowl"]}" mass="{BOWL["mass"] * 0.8 / n:.6f}" {GRIP_CONTACT}/>')
        for colour, z_share, z_len, out in ((outside, 0.5, 1.0, 0.0002), (band_rgba, centre, share, 0.0006)):
            if colour is None:
                continue
            z = z_share * h - (t / 2 + out) * np.sin(tilt)  # on the wall's outside, out this far
            r = rb + (rt - rb) * z_share + (t / 2 + out) * np.cos(tilt)
            seg_b = 2 * np.pi * r / n
            walls.append(f'      <geom type="box" size="0.0002 {seg_b / 2 + 0.0004:.5f} {z_len * slant / 2:.5f}" pos="{r * np.cos(a):.5f} {r * np.sin(a):.5f} {z:.5f}" quat="{q}" rgba="{colour}" mass="0" contype="0" conaffinity="0"/>')
    wall_xml = "\n".join(walls)
    return f"""    <body name="{name}" pos="0.18 -0.08 0">
      <freejoint name="{name}"/>
      <geom type="cylinder" size="{rb} 0.001" pos="0 0 0.001" rgba="{rgba or COLOURS['bowl']}" mass="{BOWL['mass'] * 0.2}"/>
{wall_xml}
    </body>"""


def body_name(name: str) -> str:
    """A scene object's name ("dark green brick") as its MuJoCo body's ("dark_green_brick")."""
    return name.replace(" ", "_")


# LeKiwi's tennis ball: 64.5 mm (its grasp measured it, Nov 17), ~57 g (a regulation ball).
# Its felt's rolling resistance, as MuJoCo's length (a rolling-resistance coefficient ~0.03 times
# its radius; convention): without it (condim 3 has none), a dropped ball rolled 1.6 m to the wall.
BALL = {"diameter": 0.0645, "mass": 0.057, "rolling_m": 0.001}
# The marked shoe box: black, open at the top, 11.5 cm tall (a tape, Nov 11), its markers mid-height
# on the long sides (markers.py ids 90, 91); its length and width by eye from the front frames.
BOX = {"size": (0.32, 0.18, 0.115), "wall": 0.003, "rgba": "0.07 0.07 0.07 1", "markers": (90, 91), "mass": 0.25}  # convention: L, W by eye


def ball_xml(name: str, diameter: float | None = None) -> str:
    r = (diameter or BALL["diameter"]) / 2
    return f"""    <body name="{name}" pos="0.3 0 {r}">
      <freejoint name="{name}"/>
      <geom type="sphere" size="{r}" material="tennis_ball" mass="{BALL['mass']}" condim="6" friction="1 0.005 {BALL['rolling_m']}" {GRIP_CONTACT}/>
    </body>"""


# Desk objects of other shapes, to see how general the pick is (tools/sim_pick_shapes.py). Sizes of
# the usual kind, by convention: a marker pen 13.5 cm by 1.5 cm, ~12 g; a pencil 17.5 cm by
# 7.5 mm, ~5 g; an eraser 4.5 x 2.2 x 1.2 cm, ~20 g. A rod rolls on a little rolling resistance
# (as the ball's felt), so a nudge doesn't send it off the table.
ROD = {"rolling_m": 0.0005}


def rod_xml(name: str, length: float, diameter: float, rgba: str, mass: float, cap=None) -> str:
    """A cylinder lying along its body's x (a pen, a pencil), its axis at the body's origin. cap:
    (share of the length, RGBA) at the +x end, a pen's cap in another colour."""
    r, half = diameter / 2, length / 2
    geoms = []
    body_half, body_x = half, 0.0
    if cap is not None:
        share, cap_rgba = cap
        ch = half * share
        body_half, body_x = half - ch, -ch
        geoms.append(f'      <geom type="cylinder" size="{r * 1.06:.5f} {ch:.5f}" pos="{half - ch:.5f} 0 0" quat="0.70711 0 0.70711 0" '
                     f'rgba="{cap_rgba}" mass="{mass * share:.5f}" condim="6" friction="1 0.005 {ROD["rolling_m"]}" {GRIP_CONTACT}/>')
    geoms.append(f'      <geom type="cylinder" size="{r:.5f} {body_half:.5f}" pos="{body_x:.5f} 0 0" quat="0.70711 0 0.70711 0" '
                 f'rgba="{rgba}" mass="{mass * (1 - (cap[0] if cap else 0)):.5f}" condim="6" friction="1 0.005 {ROD["rolling_m"]}" {GRIP_CONTACT}/>')
    geoms = "\n".join(geoms)
    return f"""    <body name="{name}" pos="0.6 0 {r}">
      <freejoint name="{name}"/>
{geoms}
    </body>"""


def solid_xml(name: str, size, rgba: str, mass: float) -> str:
    """A small box to pick (an eraser), its centre at the body's origin."""
    lx, ly, lz = size
    return f"""    <body name="{name}" pos="0.6 0 {lz / 2}">
      <freejoint name="{name}"/>
      <geom type="box" size="{lx / 2} {ly / 2} {lz / 2}" rgba="{rgba}" mass="{mass}" friction="1 0.005 0.0001" {GRIP_CONTACT}/>
    </body>"""


def box_xml(name: str, size=None, rgba: str | None = None, markers=None) -> str:
    """An open-topped box (a bottom and four walls), its markers on the long sides' outside,
    printed with their white margins (textures.marker_png), the black square's middle at mid-height."""
    lx, ly, lz = size or BOX["size"]
    t, rgba, markers = BOX["wall"], rgba or BOX["rgba"], BOX["markers"] if markers is None else markers
    m = BOX["mass"]
    walls = [(lx / 2, ly / 2, t / 2, 0, 0, t / 2), (t / 2, ly / 2, lz / 2, lx / 2 - t / 2, 0, lz / 2),
             (t / 2, ly / 2, lz / 2, -lx / 2 + t / 2, 0, lz / 2), (lx / 2, t / 2, lz / 2, 0, ly / 2 - t / 2, lz / 2),
             (lx / 2, t / 2, lz / 2, 0, -ly / 2 + t / 2, lz / 2)]
    geoms = "\n".join(f'      <geom type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" pos="{px:.4f} {py:.4f} {pz:.4f}" rgba="{rgba}" '
                      f'mass="{m / 5:.4f}" {GRIP_CONTACT}/>' for sx, sy, sz, px, py, pz in walls)
    half = (MARKER_M / 2 + MARKER_MARGIN_M)
    decals = "\n".join(
        f'      <geom type="box" size="{half:.4f} 0.0002 {half:.4f}" pos="0 {side * (ly / 2 + 0.0003):.4f} {lz / 2:.4f}" '
        f'euler="0 0 {0 if side < 0 else np.pi:.5f}" material="aruco_{mid}" mass="0" contype="0" conaffinity="0"/>'
        for mid, side in zip(markers, (-1, 1), strict=False))
    return f"""    <body name="{name}" pos="0.6 0 0">
      <freejoint name="{name}"/>
{geoms}
{decals}
    </body>"""


def block_xml(name: str, size, rgba: str, mass: float = 0.3) -> str:
    """A plain solid (a distractor: a white box, a dark bag), its bottom at the body's origin."""
    lx, ly, lz = size
    return f"""    <body name="{name}" pos="0.6 0 0">
      <freejoint name="{name}"/>
      <geom type="box" size="{lx / 2} {ly / 2} {lz / 2}" pos="0 0 {lz / 2}" rgba="{rgba}" mass="{mass}"/>
    </body>"""


MARKER_M, MARKER_MARGIN_M = 0.060, 0.010  # markers.py MARKER_SIZE_M, MARGIN_M


def object_assets(objects) -> str:
    """The textures and materials the scene's objects need (textures.py makes the images)."""
    from gemma_bot.sim import textures

    out = []
    if any(o["kind"] == "ball" for o in objects):
        out.append(f'    <texture name="tennis_ball" type="cube" file="{textures.ball_png()}" gridsize="3 4" gridlayout=".U..LFRB.D.."/>')
        out.append('    <material name="tennis_ball" texture="tennis_ball" specular="0.05" shininess="0.05"/>')
    ids = {mid for o in objects if o["kind"] == "box" for mid in o.get("markers", BOX["markers"])}
    for mid in sorted(ids):
        out.append(f'    <texture name="aruco_{mid}" type="2d" file="{textures.marker_png(mid)}"/>')
        out.append(f'    <material name="aruco_{mid}" texture="aruco_{mid}" specular="0" shininess="0"/>')
    return "\n".join(out)


def rest_z(obj: dict) -> float:
    """How high a scene object's body origin sits when it rests on the floor."""
    if obj["kind"] == "brick":  # on its side (roll_deg 90): its width up
        return BRICK["size"][1 if round(obj.get("roll_deg", 0)) % 180 == 90 else 2] / 2
    if obj["kind"] == "rod":
        return obj["diameter"] / 2
    if obj["kind"] == "solid":
        return obj["size"][2] / 2
    if obj["kind"] == "ball":
        return (obj.get("diameter") or BALL["diameter"]) / 2
    return 0.0  # bowls, boxes, blocks: their origin at their bottom


def object_xml(obj: dict) -> str:
    """One scene object ({kind: brick | bowl | ball | box | block | rod | solid, name, ...}),
    placed later (SimWorld.place; roll_deg: turned about its own long axis, a brick on its side)."""
    kind, name = obj["kind"], body_name(obj["name"])
    if kind == "brick":
        return brick_xml(name, obj.get("colour", "dark green"))
    if kind == "bowl":
        band = obj.get("band")  # {centre, height: shares of the bowl's; colour: RGBA}
        # its colour by name or as RGBA (the fitted colour was an RGBA string, read as no colour: Nov 18)
        colour = obj.get("colour")
        return bowl_xml(name, obj.get("diameter"), obj.get("height"), COLOURS.get(colour, colour) if colour else obj.get("rgba"),
                        obj.get("base_diameter"), None if band is None else (band["centre"], band["height"], band["colour"]),
                        obj.get("outside_colour"))
    if kind == "ball":
        return ball_xml(name, obj.get("diameter"))
    if kind == "box":
        return box_xml(name, obj.get("size"), COLOURS.get(obj.get("colour", ""), obj.get("rgba")), obj.get("markers"))
    if kind == "block":
        return block_xml(name, obj["size"], COLOURS.get(obj.get("colour", ""), obj.get("rgba", "0.9 0.9 0.9 1")))
    if kind == "rod":
        cap = obj.get("cap")  # {share, colour}
        return rod_xml(name, obj["length"], obj["diameter"], COLOURS.get(obj["colour"], obj["colour"]), obj["mass"],
                       None if cap is None else (cap["share"], COLOURS.get(cap["colour"], cap["colour"])))
    if kind == "solid":
        return solid_xml(name, obj["size"], COLOURS.get(obj["colour"], obj["colour"]), obj["mass"])
    raise ValueError(f"no such scene object kind: {kind}")


def load(calib_path: Path):
    import mujoco

    return mujoco.MjModel.from_xml_string(world_xml(calib_path))
