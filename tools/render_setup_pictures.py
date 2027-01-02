"""The setup page's pictures of the arm (packages/setup .../static): its motors numbered (motors.jpg), and
folded on the table as the desk arm lies (folded.jpg). Rendered from the simulator's SO-101, with the wrist
camera on its printed mount; and where the calibration sheet goes under it: from the side, from above, and as the
wrist camera sees it (sheet_side.jpg, sheet_top.jpg, sheet_camera.jpg). The mount is
SO-ARM100's for a 32x32 UVC module, one piece with the gripper's fixed part:

    uv run --extra targets python tools/render_setup_pictures.py
"""

import re
import tomllib
import urllib.request

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gemma_bot.brain.calibration import boards
from gemma_bot.models import so101_kinematics
from gemma_bot.sim import model
from gemma_bot.sim.render import CALIB, REPO

OUT = REPO / "packages/setup/src/gemma_bot/setup/static"
DESK = REPO / "configs/so101_desk/robot.toml"  # [rest]: where the arm lies, measured
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SHEET = [  # where the calibration looks for it
    {"kind": "board", "name": "sheet", "x": tomllib.loads(DESK.read_text())["calibration"]["board_x_m"], "y": 0.0}
]
SIZE = (480, 640)  # convention: the sim's offscreen buffer
POSE = np.radians([0, -35, 45, 35, 60])  # convention: every joint and the camera in sight, none behind another
NAMES = ("Base", "Shoulder", "Elbow", "Wrist up/down", "Wrist twist", "Gripper")
LABEL = ((-1.6, 0), (-1.6, -0.2), (-1, -0.6), (0, -1), (-0.9, 1.0), (1.6, 0.9))  # convention: which way each label sits

# The gripper's fixed part with the camera mount printed on: drawn where the stock part is (Jan 1 2027: the two
# fitted to each other, the same frame to 0.001 mm). Its file is in mm, as text, which MuJoCo doesn't read.
MOUNT = "Optional/Wrist_Cam_Mount_32x32_UVC_Module/stl/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl"
CAMERA = "Simulation/SO101/assets/wrist_camera_so101_v1.stl"
# The camera's board on the back of the mount's plate, its lens through the hole, in the gripper's frame:
# the plate's middle and normal measured in the mount's mesh.
CAMERA_AT, CAMERA_LOOKS = (0.0025, -0.0739, 0.0077), np.array([0, 0.42, -0.91])


def part(name: str) -> bytes:
    """A file of SO-ARM100's, downloaded once."""
    out = model.CACHE / "pictures" / name.rsplit("/", 1)[-1]
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{model.REPO}/{model.COMMIT}/{name}"
        out.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    return out.read_bytes()


def binary_stl(text: bytes) -> bytes:
    """A text STL in mm as a binary one in m."""
    v = [line.split()[1:] for line in text.decode().splitlines() if line.strip().startswith("vertex")]
    tri = np.zeros(len(v) // 3, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri["v"] = np.array(v, float).reshape(-1, 3, 3) / 1000
    return bytes(80) + np.uint32(len(tri)).tobytes() + tri.tobytes()


def with_camera(xml: str) -> tuple[str, dict[str, bytes]]:
    """The world with the wrist camera and its mount to be seen, and their meshes."""
    z = CAMERA_LOOKS / np.linalg.norm(CAMERA_LOOKS)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.stack([[1, 0, 0], np.cross(z, [1, 0, 0]), z], axis=1).ravel())
    camera = (f'<geom type="mesh" mesh="camera_module" pos="{" ".join(map(str, CAMERA_AT))}" '
              f'quat="{" ".join(map(str, quat))}" rgba="0.1 0.1 0.11 1" contype="0" conaffinity="0" mass="0"/>')
    xml, n = re.subn(r'(<geom type="mesh" class="visual"[^>]*)mesh="wrist_roll_follower_so101_v1"([^>]*/>)',
                     lambda m: f'{m[1]}mesh="follower_with_mount"{m[2]}{camera}', xml)
    assert n == 1, "the gripper's fixed part isn't where it was in the arm's model"
    files = {"follower_with_mount": binary_stl(part(MOUNT)), "camera_module": part(CAMERA)}
    meshes = "".join(f'<mesh name="{k}" file="{k}.stl"/>' for k in files)
    return xml.replace("</asset>", meshes + "</asset>", 1), {f"{k}.stl": b for k, b in files.items()}


def render(pose, gripper: float, lookat, distance: float, azimuth: float, elevation: float, sheet: bool = False, arm: bool = True):
    """The arm (and the sheet) alone on a plain light page: the picture, its mask, and the scene it came from."""
    xml, files = with_camera(model.world_xml(CALIB, objects=SHEET if sheet else None))
    meshdir = re.search(r'meshdir="([^"]+)"', xml)[1]
    m = mujoco.MjModel.from_xml_string(xml, {f"{meshdir}/{k}": b for k, b in files.items()})
    d = mujoco.MjData(m)
    d.qpos[:5], d.qpos[5] = pose, gripper
    if not arm:
        own = [g for g in range(m.ngeom) if m.geom_bodyid[g] and not m.body_mocapid[m.geom_bodyid[g]] >= 0]
        m.geom_matid[own], m.geom_rgba[own, 3] = -1, 0
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    r = mujoco.Renderer(m, *SIZE)
    r.update_scene(d, camera=cam)
    pixels = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    ids, kinds = np.moveaxis(r.render(), -1, 0)
    shown = (kinds == mujoco.mjtObj.mjOBJ_GEOM) & (m.geom_bodyid[np.clip(ids, 0, None)] > 0)
    pixels[~shown] = 244  # convention: a plain light page behind it
    return Image.fromarray(pixels), shown, d, r


def projector(r):
    """A point in the arm's frame (m) to its pixel in a render."""
    view = r.scene.camera[0]
    eye = (np.array(view.pos) + np.array(r.scene.camera[1].pos)) / 2  # the scene holds a stereo pair
    fwd, up = np.array(view.forward), np.array(view.up)
    right, f = np.cross(fwd, up), SIZE[0] / 2 / (view.frustum_top / view.frustum_near)

    def at(p):
        v = np.asarray(p) - eye
        return SIZE[1] / 2 + f * (v @ right) / (v @ fwd), SIZE[0] / 2 - f * (v @ up) / (v @ fwd)

    return at


def rest_pose() -> np.ndarray:
    rest = tomllib.loads(DESK.read_text())["rest"]
    return np.radians([rest[f"arm_{j}"] for j in JOINTS])


def sheet() -> None:
    pose, font = rest_pose(), ImageFont.load_default(24)  # shown at half size
    (_, rows), square, _, _ = boards.SPECS["wrist"]
    tip = so101_kinematics.forward_kinematics(pose)[:3, 3]
    near = SHEET[0]["x"] - rows * square / 2  # the squares' edge nearest the arm
    print(f"the tip: {1000 * (tip[0] - near):.0f} mm in from the near edge of the squares, {1000 * tip[1]:.0f} mm from the middle line")
    white = {"font": font, "stroke_width": 4, "stroke_fill": "white"}

    img, _, _, r = render(pose, 0.0, [0.14, 0, 0.05], 0.52, 130, -25, sheet=True)
    draw, (x, y) = ImageDraw.Draw(img), projector(r)(tip)
    draw.line((x, y, 120, 415), fill="#1d4ed8", width=3)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#1d4ed8", outline="white")
    draw.text((52, 432), "gripper tip: 2nd row", fill="#111", anchor="lm", **white)
    img.crop((40, 20, 575, 480)).save(OUT / "sheet_side.jpg", quality=88)

    above = ([0.13, 0, 0], 0.5, 180, -89.9)
    img, _, _, r = render(pose, 0.0, *above, sheet=True)
    bare, *_ = render(pose, 0.0, *above, sheet=True, arm=False)
    img, at = Image.blend(bare, img, 0.35), projector(r)
    draw, (x, y), (_, edge) = ImageDraw.Draw(img), at([tip[0], 0, 0]), at([near, 0, 0])
    left = min(at([near, s * 0.15, 0])[0] for s in (-1, 1)) - 14
    draw.line((left, edge, left, y), fill="#1d4ed8", width=3)
    for h in (edge, y):
        draw.line((left - 8, h, left + 8, h), fill="#1d4ed8", width=3)
        draw.line((left + 8, h, x - 14, h), fill="#1d4ed8", width=1)
    draw.text((left - 14, (edge + y) / 2), "4 cm", fill="#1d4ed8", anchor="rm", **white)
    draw.line((x - 11, y, x + 11, y), fill="#dc2626", width=4)
    draw.line((x, y - 11, x, y + 11), fill="#dc2626", width=4)
    draw.text((x, y + 32), "gripper tip", fill="#dc2626", anchor="mm", **white)
    img.crop((45, 10, 580, 470)).save(OUT / "sheet_top.jpg", quality=88)

    m = mujoco.MjModel.from_xml_string(model.world_xml(CALIB, objects=SHEET))
    d = mujoco.MjData(m)
    d.qpos[:5] = pose
    mujoco.mj_forward(m, d)
    cam = model.wrist_camera(CALIB)
    lens = model.lens(cam["K"], cam["dist"])
    r = mujoco.Renderer(m, lens["size"][1], lens["size"][0])
    r.update_scene(d, camera="wrist")
    Image.fromarray(model.frame(r.render(), lens)).save(OUT / "sheet_camera.jpg", quality=88)
    print(OUT / "sheet_*.jpg")


def folded() -> None:
    pose = rest_pose()
    img, arm, _, _ = render(pose, 0.0, [0.08, 0, 0.06], 0.55, 90, -3)
    ys, xs = np.nonzero(arm)
    table = int(ys.max())
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, table, SIZE[1], table + 5), fill="#9aa3b2")
    draw.text((xs.max() + 20, table + 18), "table", fill="#111", font=ImageFont.load_default(15), anchor="rm")
    img.crop((xs.min() - 40, ys.min() - 30, xs.max() + 40, table + 32)).save(OUT / "folded.jpg", quality=88)
    print(OUT / "folded.jpg")


def motors() -> None:
    img, _, d, r = render(POSE, 0.5, [0.13, 0, 0.11], 0.62, 90, -12)
    at = projector(r)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(15)
    for i in range(6):
        x, y = at(d.xanchor[i])
        lx, ly = x + 62 * LABEL[i][0], y + 62 * LABEL[i][1]
        draw.line((x, y, lx, ly), fill="#1d4ed8", width=2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#1d4ed8")
        draw.ellipse((lx - 14, ly - 14, lx + 14, ly + 14), fill="#1d4ed8", outline="white", width=2)
        draw.text((lx, ly), str(i + 1), fill="white", font=font, anchor="mm")
        draw.text((lx, ly + 24), NAMES[i], fill="#111", font=font, anchor="mm", stroke_width=3, stroke_fill="white")
    img.crop((60, 20, 580, 370)).save(OUT / "motors.jpg", quality=88)
    print(OUT / "motors.jpg")


if __name__ == "__main__":
    motors()
    folded()
    sheet()
