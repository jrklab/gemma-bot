"""LeKiwi's simulated world (model.py on configs/lekiwi/calib.json): the arm on its chassis where
the calibration puts it, and the front camera where the brain's model puts a floor point."""

from pathlib import Path

import cv2
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from gemma_bot.models import so101_kinematics as kin  # noqa: E402
from gemma_bot.so101_sim import model  # noqa: E402

CALIB = Path(__file__).resolve().parents[3] / "configs" / "lekiwi" / "calib.json"


@pytest.fixture(scope="module")
def world():
    try:
        model.fetch()
    except OSError as e:
        pytest.skip(f"the SO-101 model isn't cached and can't be fetched: {e}")
    return model.world_xml(CALIB)


def _pose(m, d, body):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = d.xmat[m.body(body).id].reshape(3, 3), d.xpos[m.body(body).id]
    return t


def test_the_arm_sits_on_the_chassis_where_lekiwis_calibration_puts_it(world):
    m = mujoco.MjModel.from_xml_string(world)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = model.base_of(CALIB)
    assert _pose(m, d, "base")[2, 3] == pytest.approx(base["arm_height"], abs=1e-4)  # the floor at z = 0
    # Turning the chassis turns the arm about the measured turn centre.
    d.qpos[m.jnt_qposadr[m.joint("base_yaw").id]] = np.radians(90)
    mujoco.mj_forward(m, d)
    centre = _pose(m, d, "base") @ np.array([*base["turn_centre"], 0.0, 1.0])
    assert centre[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    rng = np.random.default_rng(0)
    qadr = [m.jnt_qposadr[m.joint(j).id] for j in kin.JOINT_NAMES]
    for _ in range(20):
        q = np.array([rng.uniform(*m.jnt_range[m.joint(j).id]) for j in kin.JOINT_NAMES])
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        tcp = np.linalg.inv(_pose(m, d, "base")) @ np.append(d.site_xpos[m.site("gripperframe").id], 1)
        assert np.linalg.norm(tcp[:3] - kin.forward_kinematics(q)[:3, 3]) < 1e-4


def test_the_front_camera_sees_a_floor_point_where_the_brains_model_projects_it(world):
    xml = world.replace('<geom name="floor"', '<body name="dot" mocap="true" pos="0.5 0 0.002"><geom type="sphere" '
                        'size="0.002" material="glow" contype="0" conaffinity="0"/></body>\n    <geom name="floor"', 1)
    xml = xml.replace("</asset>", '<material name="glow" rgba="1 0 0 1" emission="1"/>\n  </asset>', 1)  # no shading
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    front = model.base_of(CALIB)["front"]
    cam = _pose(m, d, "base") @ front["T_base_cam"]
    lens = model.lens(front["K"], front["dist"])  # the real lens: a wider pinhole render, remapped
    renderer = mujoco.Renderer(m, lens["size"][1], lens["size"][0])
    for p in ([0.35, 0.0, 0.002], [0.5, 0.1, 0.002], [0.8, -0.1, 0.002], [0.45, 0.2, 0.002]):
        d.mocap_pos[0] = p
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera="front")
        img = model.frame(renderer.render(), lens).astype(int)
        v, u = np.nonzero((img[..., 0] > 150) & (img[..., 1] < 80) & (img[..., 2] < 80))
        pc = (np.linalg.inv(cam) @ np.append(p, 1))[:3]
        projected = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), front["K"], front["dist"])[0].ravel()
        assert np.hypot(u.mean() - projected[0], v.mean() - projected[1]) < 1.5  # px
    pinhole = (front["K"] @ (pc / pc[2]))[:2]
    assert np.linalg.norm(pinhole - projected) > 10  # the last point near the edge: the lens moves it
