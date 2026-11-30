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

"""The SO-101 desk executor (LeKiwi's on the desk arm): it describes itself with no base and the
wrist camera only, refuses base commands, and its robot class is LeKiwi's arm without wheels."""

import pytest
from fastapi.testclient import TestClient

from gemma_bot import protocol
from gemma_bot.executor import server
from gemma_bot.executor.robot_bridge import MockLeKiwi, RobotBridge
from gemma_bot.so101_desk.robot import SO101Desk, SO101DeskConfig
from gemma_bot.so101_desk.server import SO101_DESK


@pytest.fixture
def client(monkeypatch):
    bridge = RobotBridge(MockLeKiwi(), allow_uncalibrated=True)
    bridge.start()
    monkeypatch.setattr(server, "bridge", bridge)
    monkeypatch.setattr(server, "EMBODIMENT", SO101_DESK)
    yield TestClient(server.app)
    bridge.stop()


def test_the_desk_arm_describes_itself_without_a_base(client):
    d = protocol.Description.from_dict(client.get(protocol.DESCRIBE).json())
    assert d.embodiment == "so101_desk" and d.base is None
    assert [(c.role, c.mount) for c in d.cameras] == [("wrist", "arm")]


def test_a_base_command_is_refused(client):
    assert client.post(protocol.ENABLE).json()["mode"] == "auto"
    r = client.post(protocol.CMD, json={"cmd": "base", "dx": 0.1, "units": "deg"})
    assert r.status_code == 409 and "no base" in r.json()["reason"]
    assert client.get("/v1/frame/front").status_code == 404  # no front camera here


def test_the_robot_is_lekiwis_arm_without_wheels():
    r = SO101Desk(SO101DeskConfig(port="/dev/null"))
    assert list(r.bus.motors) == ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex",
                                  "arm_wrist_roll", "arm_gripper"]
    assert r.base_motors == [] and r.name == "so101_desk"
    assert r.send_action.__qualname__.startswith("SO101Desk") and r.wheel_raw_to_body(1, 2, 3)["x.vel"] == 0.0
