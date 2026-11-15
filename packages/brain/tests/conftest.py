# The brain is tested against LeKiwi's executor in simulation (test_auto_control.Sim, in
# embodiments/lekiwi/tests): the stand-in robot. Its tests folder is on the path for that.
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "embodiments" / "lekiwi" / "tests"))
