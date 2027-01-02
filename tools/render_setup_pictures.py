"""The setup page's picture of the arm with its motors numbered (packages/setup .../static/motors.jpg),
rendered from the simulator's SO-101:

    uv run --extra targets python tools/render_setup_pictures.py
"""


import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gemma_bot.sim import model
from gemma_bot.sim.render import CALIB, REPO

OUT = REPO / "packages/setup/src/gemma_bot/setup/static/motors.jpg"
SIZE = (480, 640)  # convention: the sim's offscreen buffer
POSE = np.radians([0, -35, 45, 35, 0])  # convention: every joint in sight, none behind another
NAMES = ("Base", "Shoulder", "Elbow", "Wrist up/down", "Wrist twist", "Gripper")
LABEL = ((-1.6, 0), (-1.6, -0.2), (-1, -0.6), (0, -1), (1, -1.1), (1.6, 0.2))  # convention: which way each label sits


def main() -> None:
    m = mujoco.MjModel.from_xml_string(model.world_xml(CALIB))
    d = mujoco.MjData(m)
    d.qpos[:5], d.qpos[5] = POSE, 0.5
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.13, 0, 0.11], 0.62, 90, -12
    r = mujoco.Renderer(m, *SIZE)
    r.update_scene(d, camera=cam)
    pixels = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    ids, kinds = np.moveaxis(r.render(), -1, 0)
    arm = (kinds == mujoco.mjtObj.mjOBJ_GEOM) & (m.geom_bodyid[np.clip(ids, 0, None)] > 0)
    pixels[~arm] = 244  # convention: a plain light page behind it
    img = Image.fromarray(pixels)
    view = r.scene.camera[0]
    eye = (np.array(view.pos) + np.array(r.scene.camera[1].pos)) / 2  # the scene holds a stereo pair
    fwd, up = np.array(view.forward), np.array(view.up)
    right, f = np.cross(fwd, up), SIZE[0] / 2 / (view.frustum_top / view.frustum_near)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(15)
    for i in range(6):
        v = d.xanchor[i] - eye
        x, y = SIZE[1] / 2 + f * (v @ right) / (v @ fwd), SIZE[0] / 2 - f * (v @ up) / (v @ fwd)
        lx, ly = x + 62 * LABEL[i][0], y + 62 * LABEL[i][1]
        draw.line((x, y, lx, ly), fill="#1d4ed8", width=2)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#1d4ed8")
        draw.ellipse((lx - 14, ly - 14, lx + 14, ly + 14), fill="#1d4ed8", outline="white", width=2)
        draw.text((lx, ly), str(i + 1), fill="white", font=font, anchor="mm")
        draw.text((lx, ly + 24), NAMES[i], fill="#111", font=font, anchor="mm", stroke_width=3, stroke_fill="white")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.crop((60, 20, 580, 370)).save(OUT, quality=88)
    print(OUT)


if __name__ == "__main__":
    main()
