"""The simulated SO-101's executor: LeKiwi's (gemma_bot.lekiwi.server: /v1, auto mode, the web
page) on robot.SO101Sim, as the desk arm's is on SO101Desk. On port 8001, so it can run beside
the desk arm's executor (8000):

    uv run so101-sim-server                    # http://127.0.0.1:8001
    GEMMA_BOT_ROBOT=so101_sim uv run run-skills ...
"""

import argparse

from gemma_bot.lekiwi import server
from gemma_bot.so101_sim.robot import SO101Sim, SO101SimConfig

PORT = 8001  # the web server's (the desk arm's executor is on 8000)


def _make_robot(args: argparse.Namespace) -> SO101Sim:
    return SO101Sim(SO101SimConfig(id=args.robot_id))


SO101_SIM = server.Embodiment(
    name="so101_sim",
    camera_mounts={"wrist": "arm"},
    has_base=False,
    make_robot=_make_robot,
    defaults={"robot_id": "so101_sim", "port_name": "sim"},
)


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--port" or a.startswith("--port=") for a in argv):
        argv += ["--port", str(PORT)]
    server.main(argv, embodiment=SO101_SIM)


if __name__ == "__main__":
    main()
