# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec) lerobot/robots/robot.py
# (Robot.__init__'s calibration path, _load_calibration, _save_calibration) and
# lerobot/utils/constants.py (HF_LEROBOT_CALIBRATION), without draccus.

"""The motors' calibration files, where LeRobot keeps them and as it writes them, so the files on
the robots load as they are and re-save byte for byte.

- Where: $HF_LEROBOT_CALIBRATION, by default $HF_LEROBOT_HOME/calibration, $HF_LEROBOT_HOME by
  default $HF_HOME/lerobot and $HF_HOME by default $XDG_CACHE_HOME/huggingface (~/.cache/huggingface);
  then robots/<robot name>/<id>.json, or teleoperators/<name>/<id>.json for a leader arm.
- What: a JSON object, motor name -> {id, drive_mode, homing_offset, range_min, range_max} in
  ticks, indented 4, no newline at the end (draccus.dump: json.dump(..., indent=4)).

Unlike LeRobot, which reads the environment once at import, the paths are read at each call.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from .bus import MotorCalibration

ROBOTS = "robots"
TELEOPERATORS = "teleoperators"


def calibration_root() -> Path:
    """LeRobot's HF_LEROBOT_CALIBRATION."""
    hf_home = os.path.expandvars(
        os.path.expanduser(
            os.getenv("HF_HOME", os.path.join(os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "huggingface"))
        )
    )
    lerobot_home = Path(os.getenv("HF_LEROBOT_HOME", Path(hf_home) / "lerobot")).expanduser()
    return Path(os.getenv("HF_LEROBOT_CALIBRATION", lerobot_home / "calibration")).expanduser()


def calibration_path(
    name: str, id_: str, kind: str = ROBOTS, calibration_dir: str | Path | None = None
) -> Path:
    """The file of the robot (kind "robots") or leader arm ("teleoperators") of type `name` (LeRobot's
    Robot.name, e.g. "lekiwi") and id `id_` (its config's id, e.g. "kiwi_sn_0"); a config's
    calibration_dir, if set, replaces the <root>/<kind>/<name> directory, as in LeRobot."""
    if kind not in (ROBOTS, TELEOPERATORS):
        raise ValueError(f"kind is {ROBOTS!r} or {TELEOPERATORS!r}, not {kind!r}")
    directory = Path(calibration_dir) if calibration_dir else calibration_root() / kind / name
    return directory / f"{id_}.json"


def load_calibration(path: str | Path) -> dict[str, MotorCalibration]:
    """A calibration file's motors. A missing or extra field raises (TypeError), as draccus does."""
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: a calibration file holds a JSON object, not {type(data).__name__}")
    return {motor: MotorCalibration(**fields) for motor, fields in data.items()}


def calibration_json(calibration: dict[str, MotorCalibration]) -> str:
    """The file's text, as LeRobot's _save_calibration writes it."""
    return json.dumps({motor: dataclasses.asdict(cal) for motor, cal in calibration.items()}, indent=4)


def save_calibration(calibration: dict[str, MotorCalibration], path: str | Path) -> None:
    """Writes the file (and its directory, which LeRobot's Robot made at construction)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(calibration_json(calibration))
