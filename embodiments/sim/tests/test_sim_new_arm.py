"""Somebody else's arm (robot.NewArm) and the printed board, simulated: what calibrating from nothing starts from."""

import json
import math

import cv2
import numpy as np
import pytest

from gemma_bot.brain.calibration import boards
from gemma_bot.sim import textures
from gemma_bot.sim.bus import radians
from gemma_bot.sim.robot import CAMERA_CALIB, REPO, NewArm, SO101Sim, SO101SimConfig

SCENE = str(REPO / "configs" / "so101_sim" / "scenes" / "calibration.toml")


@pytest.fixture
def sim(tmp_path):
    return SO101Sim(SO101SimConfig(id="t", scene=SCENE, new_arm=1, calibration_dir=tmp_path))


def test_the_same_number_is_the_same_arm_and_none_is_the_desks():
    a, b, c = NewArm(1), NewArm(1), NewArm(2)
    assert a.horns == b.horns != c.horns
    cams = [np.array(json.loads(p.read_text())["cameras"]["value"]["wrist"]["T_tcp_cam"]) for p in (a.camera_calib, CAMERA_CALIB)]
    assert not np.allclose(*cams) and np.allclose(cams[0][:3, :3] @ cams[0][:3, :3].T, np.eye(3))


def test_a_new_arm_has_no_calibration_and_reads_its_horns(sim):
    assert not sim.calibration
    sim.bus.connect()
    for name, horn in NewArm(1).horns.items():
        angle = sim.world.angle(name.removeprefix("arm_"))
        off = radians(sim.bus.read("Present_Position", name, normalize=False) - horn) - angle  # the encoder wraps: modulo a turn
        assert math.remainder(off, 2 * math.pi) == pytest.approx(0.0, abs=0.002)


def test_a_goal_reaches_the_joint_through_the_horn_and_a_negative_offset(sim):
    sim.bus.connect()
    sim.bus.write("Homing_Offset", "arm_elbow_flex", -700, normalize=False)
    at = sim.bus.read("Present_Position", "arm_elbow_flex", normalize=False)
    before = sim.world.angle("elbow_flex")
    sim.bus.write("Goal_Position", "arm_elbow_flex", at, normalize=False)
    assert sim.world.goal("elbow_flex") == pytest.approx(before, abs=0.002)


def test_a_saved_negative_offset_comes_back(sim, tmp_path):
    sim.bus.connect()
    cal = sim.bus.read_calibration()
    cal["arm_elbow_flex"].homing_offset = -790
    sim.calibration = cal
    sim.save_calibration()
    again = SO101Sim(SO101SimConfig(id="t", scene=None, new_arm=1, calibration_dir=tmp_path))
    again.bus.connect()
    assert again.bus.read_calibration()["arm_elbow_flex"].homing_offset == -790 and again.bus.is_calibrated


def test_the_simulated_board_is_the_printed_one():
    (sx, sy), square, marker, first = boards.SPECS["wrist"]
    assert ((sx, sy), square, marker, first) == (textures.BOARD_SQUARES, textures.BOARD_SQUARE_M, textures.BOARD_MARKER_M, 0)
    img = cv2.resize(cv2.imread(str(textures.board_png())), None, fx=0.25, fy=0.25)
    assert len(boards.detect(img)["wrist"]["ids"]) == (sx - 1) * (sy - 1)
