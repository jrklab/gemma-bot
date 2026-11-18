"""The simulated SO-101 (model.py) against the brain's own arm and camera models: the arm's
forward kinematics, and where the wrist camera sees a point on the table."""

from pathlib import Path

import cv2
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from gemma_bot.models import so101_kinematics as kin  # noqa: E402
from gemma_bot.so101_sim import model  # noqa: E402

CALIB = Path(__file__).resolve().parents[3] / "configs" / "so101_desk" / "calib.json"


@pytest.fixture(scope="module")
def world():
    try:
        model.fetch()
    except OSError as e:  # first run offline: the meshes aren't cached yet
        pytest.skip(f"the SO-101 model isn't cached and can't be fetched: {e}")
    return model.world_xml(CALIB)


def test_the_sim_arms_tcp_is_where_the_brains_kinematics_puts_it(world):
    m = mujoco.MjModel.from_xml_string(world)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    site = m.site("gripperframe").id
    for _ in range(50):
        q = np.array([rng.uniform(*m.jnt_range[i]) for i in range(5)])
        d.qpos[:5] = q
        mujoco.mj_kinematics(m, d)
        assert np.linalg.norm(d.site_xpos[site] - kin.forward_kinematics(q)[:3, 3]) < 1e-4  # 0.1 mm


def test_the_wrist_camera_sees_a_table_point_where_the_brains_camera_model_projects_it(world):
    xml = world.replace('<geom name="table"', '<body name="dot" mocap="true" pos="0.2 0 0.001"><geom type="sphere" '
                        'size="0.001" rgba="1 0 0 1" contype="0" conaffinity="0"/></body>\n    <geom name="table"', 1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    cam = model.wrist_camera(CALIB)
    goal = np.eye(4)
    goal[:3, :3], goal[:3, 3] = kin.tool_orientation(0.2, 0.0, 90.0, 0.0), [0.2, 0.0, 0.07]  # the hover
    q = np.radians([0, -20, 40, 70, 0])
    for _ in range(20):
        q = kin.inverse_kinematics(q, goal, orientation_weight=0.5, max_iters=200)
    d.qpos[:5] = q
    lens = model.lens(cam["K"], cam["dist"])  # the real lens: a wider pinhole render, remapped
    renderer = mujoco.Renderer(m, lens["size"][1], lens["size"][0])
    cam_pose = kin.forward_kinematics(q) @ cam["T_tcp_cam"]
    for p in ([0.2, 0.0, 0.001], [0.23, 0.02, 0.001], [0.18, -0.03, 0.001], [0.15, -0.06, 0.001]):
        d.mocap_pos[0] = p
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera="wrist")
        img = model.frame(renderer.render(), lens).astype(int)
        v, u = np.nonzero((img[..., 0] > 150) & (img[..., 1] < 60) & (img[..., 2] < 60))
        pc = (np.linalg.inv(cam_pose) @ np.append(p, 1))[:3]
        projected = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), cam["K"], cam["dist"])[0].ravel()
        assert np.linalg.norm([u.mean() - projected[0], v.mean() - projected[1]]) < 1.5  # px
    pinhole = (cam["K"] @ (pc / pc[2]))[:2]
    assert np.linalg.norm(pinhole - projected) > 10  # the last point near the edge: the lens moves it
