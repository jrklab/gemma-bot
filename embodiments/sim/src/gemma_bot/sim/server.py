"""The simulated robots' executors: the shared executor's (gemma_bot.executor.server: /v1, auto mode, the web
page) on robot.SO101Sim (the desk arm) or robot.LeKiwiSim, as the real ones run on SO101Desk and
LeKiwi. On their own ports, beside the desk arm's executor (8000):

    uv run so101-sim-server                    # http://127.0.0.1:8001
    uv run so101-paraflex-sim-server           # http://127.0.0.1:8006: the desk arm with ParaFlex
    uv run lekiwi-sim-server                   # http://127.0.0.1:8004
    GEMMA_BOT_ROBOT=so101_sim uv run run-skills ...      # or lekiwi_sim
"""

import argparse
import math

from fastapi import Body, HTTPException

from gemma_bot.executor import server
from gemma_bot.sim.robot import (
    LeKiwiSim,
    LeKiwiSimConfig,
    SO101ParaflexSim,
    SO101ParaflexSimConfig,
    SO101Sim,
    SO101SimConfig,
)

PORT = 8001  # the web server's (the desk arm's executor is on 8000)
LEKIWI_PORT = 8004  # (8003: the desk sim's trials)
PARAFLEX_PORT = 8006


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


def _truth(world) -> dict:
    out = {"objects": world.truth(), "jaws": world.jaws(), "cameras": world.cameras()}
    if world.has_base:
        x, y, th = world.base_pose()
        out["robot"] = {"xy": [round(float(x), 4), round(float(y), 4)], "heading_deg": round(math.degrees(th), 2)}
    return out


@server.app.get("/v1/sim/truth")
def sim_truth():
    """Every scene object's true pose (m, the world's frame: the desk arm's base, or LeKiwi's
    room; yaw in degrees); the gripper's TCP and jaw tips; each camera's pose (OpenCV axes); with
    a base, the robot's: its turn centre and heading."""
    return _truth(_world())


@server.app.post("/v1/sim/place")
def sim_place(body: dict = Body(...)):
    """{name, x, y, yaw_deg}: a scene object set down there, still; name "robot" (with a base):
    the robot, its turn centre at (x, y), heading yaw_deg."""
    world = _world()
    try:
        if body["name"] == "robot" and world.has_base:
            world.set_base_pose(float(body["x"]), float(body["y"]), math.radians(float(body.get("yaw_deg", 0.0))))
        else:
            world.place(body["name"], float(body["x"]), float(body["y"]), float(body.get("yaw_deg", 0.0)))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"can't place it: {e}") from e
    return _truth(world)


@server.app.post("/v1/sim/light")
def sim_light(body: dict = Body(...)):
    """{xy: [[x, y], ...] one per room light, diffuse, ambient, mean_l: {camera: L*}}, any of
    them: the room's light changed (SimWorld.set_lighting); returns it as it now is."""
    world = _world()
    try:
        return world.set_lighting(body.get("xy"), body.get("diffuse"), body.get("ambient"), body.get("mean_l"))
    except (KeyError, ValueError) as e:
        raise HTTPException(400, f"can't light it so: {e}") from e


SO101_SIM = server.Embodiment(
    name="so101_sim",
    camera_mounts={"wrist": "arm"},
    has_base=False,
    make_robot=_make_robot,
    defaults={"robot_id": "so101_sim", "port_name": "sim"},
    add_args=_add_args,
)


def _make_paraflex(args: argparse.Namespace) -> SO101ParaflexSim:
    return SO101ParaflexSim(SO101ParaflexSimConfig(id=args.robot_id, scene=args.scene or None))


SO101_PARAFLEX_SIM = server.Embodiment(
    name="so101_paraflex_sim",
    camera_mounts={"wrist": "arm"},
    has_base=False,
    make_robot=_make_paraflex,
    defaults={"robot_id": "so101_paraflex_sim", "port_name": "sim"},
    add_args=_add_args,
    arm_model="so101_paraflex",
)


def _make_lekiwi(args: argparse.Namespace) -> LeKiwiSim:
    return LeKiwiSim(LeKiwiSimConfig(id=args.robot_id, scene=args.scene or None))


def _add_lekiwi_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scene", default=LeKiwiSimConfig.scene,
                        help="the room's objects (a toml, configs/lekiwi_sim/scenes/); '' for none")


LEKIWI_SIM = server.Embodiment(
    name="lekiwi_sim",
    camera_mounts={"front": "body", "wrist": "arm"},
    has_base=True,
    make_robot=_make_lekiwi,
    defaults={"robot_id": "lekiwi_sim", "port_name": "sim"},
    add_args=_add_lekiwi_args,
)


def _run(argv, embodiment, port) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--port" or a.startswith("--port=") for a in argv):
        argv += ["--port", str(port)]
    server.main(argv, embodiment=embodiment)


def main(argv: list[str] | None = None) -> None:
    _run(argv, SO101_SIM, PORT)


def paraflex_main(argv: list[str] | None = None) -> None:
    _run(argv, SO101_PARAFLEX_SIM, PARAFLEX_PORT)


def lekiwi_main(argv: list[str] | None = None) -> None:
    _run(argv, LEKIWI_SIM, LEKIWI_PORT)


if __name__ == "__main__":
    main()
