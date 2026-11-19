"""The simulated PiPER (piper_model, piper_world): the chain the brain and the executor plan with
matches the MuJoCo arm, the D405 sees the Pika's open jaws where the real one does, its depth
is the D405's, and the Pika closed on the brick reads its width."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from gemma_bot.models import arm_models, piper_kinematics as pk
from gemma_bot.so101_sim import piper_model
from gemma_bot.so101_sim.piper_world import DEPTH_MAX_M, DEPTH_MIN_M, PiperWorld, depth_mm

CALIB = Path(__file__).resolve().parents[3] / "configs" / "piper_sim" / "calib.json"
C = pk.CHAIN


def _joints(xyz, pitch=90.0):
    tgt = np.eye(4)
    tgt[:3, :3] = C.tool_orientation(xyz[0], xyz[1], pitch, 0.0)
    tgt[:3, 3] = xyz
    q = C.inverse_kinematics(np.radians(list(arm_models.PIPER.ready.values())), tgt, orientation_weight=1.0,
                             max_iters=400, damping=0.02)
    return {f"j{i + 1}": float(np.degrees(v)) for i, v in enumerate(q)}


@pytest.fixture(scope="module")
def world():
    return PiperWorld(CALIB, [{"kind": "brick", "name": "brick", "x": 0.25, "y": 0.0, "yaw_deg": 0}])


def test_the_chain_is_the_mujoco_arms_tcp_at_any_joints(world):
    m, d = world.m, mujoco.MjData(world.m)
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = np.array([rng.uniform(*pk.JOINT_LIMITS[n]) for n in pk.JOINT_NAMES])
        for i, name in enumerate(f"joint{k}" for k in range(1, 7)):
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = q[i]
        mujoco.mj_kinematics(m, d)
        tcp = d.site_xpos[m.site("tcp").id] - [0.0, 0.0, piper_model.BASE_HEIGHT_M]
        assert np.linalg.norm(tcp - C.forward_kinematics(q)[:3, 3]) < 1e-4


def test_the_open_jaws_fill_the_d405s_bottom_rows_as_on_the_real_arm(world):
    """dual-piper-teleop: the jaws from v ~380 of 480 (its JAW_ROWS 110); none above v 340."""
    world.set_targets(_joints((0.25, 0.15, 0.06)), 70.0)  # over the bare table
    world.step(3.0)
    lens = world.lenses["wrist"]
    r = mujoco.Renderer(world.m, lens["size"][1], lens["size"][0])
    r.update_scene(world.d, camera="wrist")
    img = r.render()
    r.close()
    assert img.shape == (480, 848, 3)
    dark = img.mean(axis=2) < 40  # the Pika's dark grey fingers on the brown table
    rows = np.where(dark.any(axis=1))[0]
    assert 340 <= rows.min() <= 400 and rows.max() == 479


def test_depth_is_the_d405s_range_and_noise():
    rng = np.random.default_rng(1)
    z = np.array([[0.05, 0.10, 0.30, 0.467, 0.60]], np.float32).repeat(2000, axis=0)
    d = depth_mm(z, rng).astype(float)
    assert np.all(d[:, 0] == 0) and np.all(d[:, 4] == 0)  # outside DEPTH_MIN_M..DEPTH_MAX_M
    assert DEPTH_MIN_M < 0.10 < DEPTH_MAX_M
    assert d[:, 1].mean() == pytest.approx(100.0, abs=0.5)
    assert d[:, 3].std() == pytest.approx(4.0, abs=0.5)  # the 8 mm spread at 467 mm


def test_the_pika_closed_on_the_brick_reads_its_width(world):
    """Each finger on its own servo: closed on the 15.8 mm brick it stops within a millimetre of it
    (a soft coupling of the two read 3.8 mm short, Nov 19)."""
    world.place("brick", 0.25, 0.0, 0.0)
    joints = _joints((0.25, 0.0, -0.008))
    world.set_targets(joints, 45.0)
    world.step(4.0)
    world.set_targets(joints, 0.0)
    world.step(2.0)
    assert world.gripper_mm() == pytest.approx(15.8, abs=1.0)
    assert world.gripper_effort() > 0.25  # the bridge's GRIP_STALL_EFFORT: a stall


def test_a_roll_of_the_tilted_piper_turns_it_about_the_vertical():
    """Chain.free_yaw: its jaws close along a level line at any roll and tilt, the roll reads
    back, and straight down it is the SO-101's roll about the tool's axis."""
    from gemma_bot.models import so101_kinematics as so

    for roll in (-90.0, -45.0, 0.0, 30.0, 90.0):
        for pitch in (60.0, 75.0, 90.0):
            r = C.tool_orientation(0.22, -0.07, pitch, roll)
            assert abs(r[2, 1]) < 1e-9  # the closing axis (TCP +Y) level
            assert C.tool_pitch_roll(r, 0.22, -0.07) == pytest.approx((pitch, roll))
        assert np.allclose(C.tool_orientation(0.25, 0.05, 90.0, roll), so.tool_orientation(0.25, 0.05, 90.0, roll))
