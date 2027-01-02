"""This arm's own calibration files, outside the repo (paths.OWN_CALIBRATION): made once, before the
first calibration of an arm that isn't the one configs/<robot>/ was measured on.

    GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.own_files

It starts with what calibrate_all.py doesn't measure without a base and a pick can't do without: the
gripper's opening (jaw mm against gripper degrees from its closed end), the same printed jaws on
every SO-101. The cameras, the table and the grasp point are left out, so until they're measured
here the brain stops and says what is missing instead of using another arm's."""

from __future__ import annotations

import json
from pathlib import Path

from gemma_bot.brain import paths

SHARED = ("gripper_opening",)


def start(shipped: Path = paths.DATA, own: Path = paths.OWN_CALIBRATION) -> tuple[Path, bool]:
    """(the folder, whether this call made its calib.json). An existing one is never touched."""
    calib = own / "calib.json"
    if calib.exists():
        return own, False
    theirs = json.loads((shipped / "calib.json").read_text())
    seed = {k: {**theirs[k], "from": "the repository's configs, not measured on this arm"} for k in SHARED if k in theirs}
    own.mkdir(parents=True, exist_ok=True)
    calib.write_text(json.dumps(seed, indent=2) + "\n")
    return own, True


def main() -> None:
    where, made = start()
    print(f"{'made' if made else 'already there, left as it is:'} {where}")


if __name__ == "__main__":
    main()
