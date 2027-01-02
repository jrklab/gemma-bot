# The scripted servos (feetech_fakes.py) are packages/feetech's.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "feetech" / "tests"))
