"""The PiPER's executor: LeKiwi's server (the /v1 protocol, auto mode) on the PiPER's bridge.

    uv run piper-server --can can0 --read-only     the real arm, motors off: its state and frames only
    uv run piper-server --can can0                 the real arm (Linux: SocketCAN; piper_sdk, pyrealsense2)

The simulated PiPER is gemma_bot.so101_sim's piper-sim-server, the same bridge on a MuJoCo arm.
Confirm with the owner before the first motion: the owner at the arm, J6 alone first (Cereb's
test, docs/roadmap.md "Testing on the PiPER").
"""

from __future__ import annotations

import argparse

from gemma_bot.lekiwi import server

# The Pika's camera, with depth; no front or scene camera on this arm.
CAMERAS = {"wrist": "arm"}
DEPTH = ("wrist",)
# dual-piper-teleop configs/pika-cam-calibration.yaml (Oct 23): J5 reads 2.72 deg short (re-zeroed
# by eye; it drops ~13 deg the moment its motor is off).
J5_OFFSET_DEG = 2.72


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--can", default="can0", help="The arm's SocketCAN interface (candleLight, or Cereb through slcand).")
    parser.add_argument("--d405-serial", default=None, help="The Pika's D405 (the first D405 found if not given).")
    parser.add_argument("--read-only", action="store_true",
                        help="Never enable the motors or send a command (only piper_sdk's start-up queries: firmware, limits): serve the arm's state and the camera.")
    parser.add_argument("--no-camera", action="store_true", help="Without the D405 (the arm alone).")
    parser.add_argument("--j5-offset", type=float, default=J5_OFFSET_DEG, help="J5's zero offset, deg (added to readings).")


def _make_bridge(args: argparse.Namespace):
    from gemma_bot.piper.bridge import PiperBridge
    from gemma_bot.piper.d405 import D405Source
    from gemma_bot.piper.io import SdkPiperIO

    cameras = {} if args.no_camera else {"wrist": D405Source(args.d405_serial)}
    return PiperBridge(SdkPiperIO(args.can), cameras, {"j5": args.j5_offset}, read_only=args.read_only)


PIPER = server.Embodiment(
    name="piper",
    camera_mounts=CAMERAS,
    has_base=False,
    make_robot=None,
    arm_model="piper",
    make_bridge=_make_bridge,
    depth_cameras=DEPTH,
    add_args=_add_args,
)


def main(argv: list[str] | None = None) -> None:
    server.main(argv, embodiment=PIPER)
