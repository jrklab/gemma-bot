"""The simulated SO-101's executor: LeKiwi's (gemma_bot.lekiwi.server: /v1, auto mode, the web
page) on robot.SO101Sim, as the desk arm's is on SO101Desk. On port 8001, so it can run beside
the desk arm's executor (8000):

    uv run so101-sim-server                    # http://127.0.0.1:8001
    GEMMA_BOT_ROBOT=so101_sim uv run run-skills ...
"""

import argparse

from fastapi import Body, HTTPException

from gemma_bot.lekiwi import server
from gemma_bot.so101_sim.robot import SO101Sim, SO101SimConfig

PORT = 8001  # the web server's (the desk arm's executor is on 8000)


def _make_robot(args: argparse.Namespace) -> SO101Sim:
    return SO101Sim(SO101SimConfig(id=args.robot_id, scene=args.scene or None))


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scene", default=SO101SimConfig.scene,
                        help="the scene's objects (a toml, configs/so101_sim/scenes/); '' for none")


# --- sim-only routes: set a scene up and judge a run by the truth. The skills never use them. ---


def _world():
    robot = getattr(server.bridge, "_robot", None)
    world = getattr(robot, "world", None)
    if world is None:
        raise HTTPException(404, "not a simulated robot")
    return world


@server.app.get("/v1/sim/truth")
def sim_truth():
    """Every scene object's true pose (m, arm base frame; yaw in degrees)."""
    return {"objects": _world().truth()}


@server.app.post("/v1/sim/place")
def sim_place(body: dict = Body(...)):
    """{name, x, y, yaw_deg}: a scene object set down there, still."""
    world = _world()
    try:
        world.place(body["name"], float(body["x"]), float(body["y"]), float(body.get("yaw_deg", 0.0)))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"can't place it: {e}") from e
    return {"objects": world.truth()}


SO101_SIM = server.Embodiment(
    name="so101_sim",
    camera_mounts={"wrist": "arm"},
    has_base=False,
    make_robot=_make_robot,
    defaults={"robot_id": "so101_sim", "port_name": "sim"},
    add_args=_add_args,
)


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--port" or a.startswith("--port=") for a in argv):
        argv += ["--port", str(PORT)]
    server.main(argv, embodiment=SO101_SIM)


if __name__ == "__main__":
    main()
