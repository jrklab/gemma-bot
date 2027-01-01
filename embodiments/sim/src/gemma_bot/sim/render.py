"""Render the simulated SO-101 at a few poses: the wrist camera's frame and a view from outside.

    uv run python -m gemma_bot.sim.render [--out runs/<time>-sim-render]

The poses: rest (folded), and the brain's hover (jaws down, 7 cm over the table) at three
reach points. Joints set directly, no physics: this looks at the model, the camera and the
scene, not at motion.
"""

from __future__ import annotations

import argparse
import datetime
import tomllib
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from gemma_bot.models import so101_kinematics as kin
from gemma_bot.sim import model

REPO = Path(__file__).resolve().parents[5]
CALIB = REPO / "configs" / "so101_sim" / "calib.json"
# Where the desk arm lay folded on the table with the stock gripper (robot.toml [rest], degrees).
REST = tomllib.loads((REPO / "configs" / "so101_sim" / "robot.toml").read_text())["rest"]


def hover_joints(x: float, y: float, height: float = 0.07) -> np.ndarray:
    """The brain's hover: the TCP pointing straight down `height` over (x, y)."""
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = kin.tool_orientation(x, y, 90.0, 0.0), [x, y, height]
    q = np.radians([0, -20, 40, 70, 0])  # convention: a seed on the elbow-up side
    for _ in range(20):
        q = kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)
    return q


POSES = {
    "rest": np.radians([REST[f"arm_{j}"] for j in kin.JOINT_NAMES]),
    "hover_centre": hover_joints(0.20, 0.0),
    "hover_left": hover_joints(0.17, 0.08),
    "hover_far": hover_joints(0.23, -0.04),
}


def render(out: Path) -> list[Path]:
    m = mujoco.MjModel.from_xml_string(model.world_xml(CALIB))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, model.HEIGHT, model.WIDTH)
    lens = model.lenses(CALIB)["wrist"]
    rw = mujoco.Renderer(m, lens["size"][1], lens["size"][0])  # the wrist's pinhole render, remapped by its lens
    outside = mujoco.MjvCamera()
    outside.lookat[:], outside.distance, outside.azimuth, outside.elevation = [0.12, 0, 0.08], 0.65, 135, -25
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name, q in POSES.items():
        d.qpos[:5] = q
        d.qpos[5] = 0.5  # the gripper a little open
        mujoco.mj_forward(m, d)
        for view, cam in (("wrist", "wrist"), ("outside", outside)):
            ren = rw if view == "wrist" else r
            ren.update_scene(d, camera=cam)
            img = ren.render()
            f = out / f"{name}_{view}.png"
            Image.fromarray(model.frame(img, lens) if view == "wrist" else img).save(f)
            files.append(f)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "runs" / (datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "-sim-render"))
    for f in render(ap.parse_args().out):
        print(f)
