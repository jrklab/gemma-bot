"""An arm's own calibration, outside the repo: which folder is used, and what a new one starts with."""

import json
import os
import subprocess
import sys

from gemma_bot.brain import paths
from gemma_bot.brain.calibration import own_files


def _calib_dir(home, **env):
    """paths.CALIB_DIR as a fresh process with this home folder sees it."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("GEMMA_BOT_")}
    out = subprocess.run([sys.executable, "-c", "from gemma_bot.brain import paths; print(paths.CALIB_DIR)"],
                         env={**base, "HOME": str(home), "GEMMA_BOT_ROBOT": "so101_desk", **env},
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_configs_until_this_arm_has_its_own(tmp_path):
    shipped = str(paths.ROOT / "configs" / "so101_desk")
    own = tmp_path / ".config" / "gemma-bot" / "calibration" / "so101_desk"
    assert _calib_dir(tmp_path) == shipped
    own.mkdir(parents=True)
    assert _calib_dir(tmp_path) == shipped  # a folder without a calib.json doesn't count
    (own / "calib.json").write_text("{}")
    assert _calib_dir(tmp_path) == str(own)
    assert _calib_dir(tmp_path, GEMMA_BOT_CALIBRATION=shipped) == shipped


def test_a_new_one_has_nothing_measured_on_the_other_arm(tmp_path):
    shipped = paths.ROOT / "configs" / "so101_desk"
    own, made = own_files.start(shipped, tmp_path / "own")
    calib = json.loads((own / "calib.json").read_text())
    assert made and set(calib) == {"gripper_opening"}
    assert calib["gripper_opening"]["value"] == json.loads((shipped / "calib.json").read_text())["gripper_opening"]["value"]


def test_an_existing_one_is_left_alone(tmp_path):
    (tmp_path / "calib.json").write_text('{"mine": 1}')
    assert own_files.start(paths.ROOT / "configs" / "so101_desk", tmp_path) == (tmp_path, False)
    assert json.loads((tmp_path / "calib.json").read_text()) == {"mine": 1}
