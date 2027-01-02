# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Where the brain's files are: the repo (the folder holding configs/), this robot's folder in it
(configs/<robot>/: robot.toml, the demo extracts), its measured calibration (CALIB_DIR), and runs/
(run logs and frames, not in git). The robot is GEMMA_BOT_ROBOT (default lekiwi); GEMMA_BOT_ROOT
points at another checkout's root.

The calibration files in configs/ were measured on the owner's robots. Another arm's own go outside
the repo, in ~/.config/gemma-bot/calibration/<robot>/: once that folder has a calib.json
(calibration/own_files.py makes it), it is read and written instead of configs/<robot>/, whole: a
value it doesn't have is missing, never the other arm's. GEMMA_BOT_CALIBRATION names another folder."""

from __future__ import annotations

import os
from pathlib import Path


def _root() -> Path:
    if os.environ.get("GEMMA_BOT_ROOT"):
        return Path(os.environ["GEMMA_BOT_ROOT"]).resolve()
    for p in Path(__file__).resolve().parents:
        if (p / "configs").is_dir() and (p / "packages").is_dir():
            return p
    raise RuntimeError(f"no gemma-bot checkout (a folder with configs/ and packages/) above {__file__}")


ROOT = _root()
ROBOT = os.environ.get("GEMMA_BOT_ROBOT", "lekiwi")
DATA = ROOT / "configs" / ROBOT  # robot.toml, demos/, and the owner's calibration
OWN_CALIBRATION = Path.home() / ".config" / "gemma-bot" / "calibration" / ROBOT


def _calibration_dir() -> Path:
    if os.environ.get("GEMMA_BOT_CALIBRATION"):
        return Path(os.environ["GEMMA_BOT_CALIBRATION"]).expanduser().resolve()
    return OWN_CALIBRATION if (OWN_CALIBRATION / "calib.json").exists() else DATA


CALIB_DIR = _calibration_dir()  # calib.json, floor_touches.json, self_calibration.json
RUNS = ROOT / "runs"
