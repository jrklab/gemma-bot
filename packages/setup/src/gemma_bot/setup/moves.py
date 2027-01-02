"""The one move the setup page makes that no other command does: the arm folded from wherever it stopped.

    GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.setup.moves fold
"""

from __future__ import annotations

import argparse

from gemma_bot.brain.arm import Arm
from gemma_bot.brain.client import Robot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fold"])
    ap.parse_args()
    with Robot() as robot:
        Arm(robot).reset()
    print("folded")


if __name__ == "__main__":
    main()
