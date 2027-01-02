# The brain is tested against the shared executor in simulation (test_auto_control.Sim, in
# packages/executor/tests): the stand-in robot. Its tests folder is on the path for that.
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "packages" / "executor" / "tests"))

# The fixtures are measured on configs/<robot>/: not on a calibration of this computer's own
# (paths.OWN_CALIBRATION), should it have one.
os.environ["GEMMA_BOT_CALIBRATION"] = str(REPO / "configs" / os.environ.get("GEMMA_BOT_ROBOT", "lekiwi"))
