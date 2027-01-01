# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The SO-101 desk arm's executor: the shared executor's (gemma_bot.executor.server: /v1, auto mode, the web
page) on robot.SO101Desk, with no base and the wrist camera only. On this Mac:

    uv run so101-desk-server --allow-uncalibrated      # http://127.0.0.1:8000, the brain's --robot
    uv run so101-desk-server --allow-uncalibrated --arm-model so101_paraflex   # with the ParaFlex gripper
"""

import argparse
import dataclasses

from gemma_bot.executor import server
from gemma_bot.so101_desk.robot import SO101Desk, SO101DeskConfig


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--arm-model",
        default="so101_new_calib",
        choices=["so101_new_calib", "so101_paraflex"],
        help="the arm's model (gemma_bot.models.arm_models): the stock gripper, or ParaFlex (its TCP between "
        "the fins); as the brain's configs/<robot>/robot.toml [arm] model",
    )
    parser.add_argument(
        "--wrist-camera",
        default="0",
        help="the wrist camera: OpenCV's index or a device path (tools/find_cameras.py shows which is which; "
        "on the owner's Mac, Nov 15, the wrist camera was 0 and the built-in camera 1)",
    )


    parser.add_argument(
        "--i-coefficient",
        type=int,
        default=0,
        help="the servos' integral gain (0-254) on the shoulder lift and elbow flex, the joints carrying "
        "the arm's weight; LeRobot's 0 elsewhere (the desk-i-gain experiment, Nov 17)",
    )


def _make_robot(args: argparse.Namespace) -> SO101Desk:
    from gemma_bot.executor.camera import OpenCVCameraConfig

    cam = int(args.wrist_camera) if str(args.wrist_camera).isdigit() else args.wrist_camera
    wrist = OpenCVCameraConfig(index_or_path=cam, fps=30, width=640, height=480, warmup_s=2,
                               connect_retry_timeout_s=10, connect_retry_interval_s=2)
    gain = dict.fromkeys(("arm_shoulder_lift", "arm_elbow_flex"), args.i_coefficient) if args.i_coefficient else {}
    return SO101Desk(SO101DeskConfig(port=args.port_name, id=args.robot_id, cameras={"wrist": wrist},
                                     i_coefficient=gain))


SO101_DESK = server.Embodiment(
    name="so101_desk",
    camera_mounts={"wrist": "arm"},
    has_base=False,
    make_robot=_make_robot,
    defaults={"robot_id": "so101_desk", "port_name": SO101DeskConfig.port},
    add_args=_add_args,
)


def main(argv: list[str] | None = None) -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--arm-model", default=SO101_DESK.arm_model)
    model = pre.parse_known_args(argv)[0].arm_model  # the embodiment's, before the shared parser runs
    server.main(argv, embodiment=dataclasses.replace(SO101_DESK, arm_model=model))


if __name__ == "__main__":
    main()
