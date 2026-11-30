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

"""LeKiwi's executor (`lekiwi-server`, the Pi's lekiwi-web service): the shared executor
(gemma_bot.executor.server: /v1, auto mode, the web page, gamepad, VR) on LeKiwi's robot class.

Run against real hardware (on the Pi):
    .venv/bin/lekiwi-server --robot-id kiwi_sn_0

Run mocked, for frontend/UI development without hardware:
    uv run lekiwi-server --mock
"""

import argparse

from gemma_bot.executor import server


def _make_lekiwi(args: argparse.Namespace):
    from gemma_bot.lekiwi.robot import LeKiwi, LeKiwiConfig

    return LeKiwi(LeKiwiConfig(port=args.port_name, id=args.robot_id))


# LeKiwi: the front camera fixed on the body, the wrist camera moving with the gripper; an omni base.
LEKIWI = server.Embodiment(
    name="lekiwi",
    camera_mounts={"front": "body", "wrist": "arm"},
    has_base=True,
    make_robot=_make_lekiwi,
    defaults={"robot_id": "kiwi_sn_0", "port_name": "/dev/ttyUSB0", "repo_id": "jrkhf/lekiwi_recordings"},
)


def main(argv: list[str] | None = None) -> None:
    server.main(argv, embodiment=LEKIWI)


if __name__ == "__main__":
    main()
