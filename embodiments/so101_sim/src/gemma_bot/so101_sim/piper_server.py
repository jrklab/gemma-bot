"""The simulated PiPER's executor: the PiPER's own (gemma_bot.piper: LeKiwi's server on the PiPER's
bridge) on a MuJoCo arm (piper_world.py), on its own port:

    uv run piper-sim-server                               # http://127.0.0.1:8005
    GEMMA_BOT_ROBOT=piper_sim uv run run-skills ...

The sim-only routes (/v1/sim/truth, /v1/sim/place) set a scene up and judge a run; the skills
never use them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fastapi import Body, HTTPException

from gemma_bot.lekiwi import server
from gemma_bot.piper import server as piper_server
from gemma_bot.so101_sim.robot import scene_objects

PORT = 8005
CONFIG = Path(__file__).resolve().parents[5] / "configs" / "piper_sim"
SCENE = str(CONFIG / "scenes" / "table.toml")
WORLD = None  # the running world (piper_world.PiperWorld), for the sim routes


def _make_bridge(args: argparse.Namespace):
    global WORLD
    from gemma_bot.piper.bridge import PiperBridge
    from gemma_bot.so101_sim.piper_world import PiperWorld, SimD405, SimPiperIO

    WORLD = PiperWorld(CONFIG / "calib.json", scene_objects(args.scene or None))
    return PiperBridge(SimPiperIO(WORLD), {"wrist": SimD405(WORLD)})


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scene", default=SCENE, help="the table's objects (a toml, configs/piper_sim/scenes/); '' for none")


@server.app.get("/v1/sim/truth")
def sim_truth():
    """Every scene object's true pose (m, the arm's frame; yaw in degrees), the TCP's, the jaws' opening."""
    if WORLD is None:
        raise HTTPException(404, "not a simulated robot")
    return WORLD.truth()


@server.app.post("/v1/sim/place")
def sim_place(body: dict = Body(...)):
    """{name, x, y, yaw_deg}: a scene object set down there (the arm's frame), still."""
    if WORLD is None:
        raise HTTPException(404, "not a simulated robot")
    try:
        WORLD.place(body["name"], float(body["x"]), float(body["y"]), float(body.get("yaw_deg", 0.0)))
    except (KeyError, ValueError, StopIteration) as e:
        raise HTTPException(400, f"can't place it: {e}") from e
    return WORLD.truth()


PIPER_SIM = server.Embodiment(
    name="piper_sim",
    camera_mounts=piper_server.CAMERAS,
    has_base=False,
    make_robot=None,
    arm_model="piper",
    make_bridge=_make_bridge,
    depth_cameras=piper_server.DEPTH,
    add_args=_add_args,
)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--port" or a.startswith("--port=") for a in argv):
        argv += ["--port", str(PORT)]
    server.main(argv, embodiment=PIPER_SIM)
