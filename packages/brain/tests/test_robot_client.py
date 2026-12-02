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

"""client.py's enable(): no task on a provisional calibration, the calibration itself excepted;
none on a robot that doesn't serve the protocol's /v1."""

import pytest

from gemma_bot import protocol
from gemma_bot.brain.client import Robot, RobotError


def _description(state):
    return protocol.Description(
        protocol=1, embodiment="test", joint_units="deg", arm_model="so101_new_calib",
        joints=[protocol.Joint("arm_shoulder_pan", -110.0, 110.0)], max_joint_speed_dps=60.0,
        heartbeat_timeout_s=1.5, calibration=state,
    ).to_dict()


def _robot(state, describe=True, **kw):
    r = Robot(url="http://robot.invalid", **kw)
    calls = []

    def fake_json(method, path, body=None, timeout=5.0):
        calls.append((method, path))
        if path == protocol.DESCRIBE:
            if not describe:  # a web server from before /v1
                raise RobotError(f"GET {path}: HTTP 404: Not Found")
            return _description(state)
        if path == protocol.STATUS:
            return {"joint_units": "deg", "arm_calibration": state, "targets": {"arm_gripper": 0.0}}
        return {"ok": True}

    r._json = fake_json
    r._heartbeat_loop = lambda: None
    return r, calls


def test_a_provisional_arm_is_refused_before_anything_changes():
    r, calls = _robot("provisional")
    with pytest.raises(RobotError, match="calibrate_all"):
        r.enable()
    assert ("POST", protocol.ENABLE) not in calls


@pytest.mark.parametrize("state", ["calibrated", None])  # None: a mock robot, no motor bus
def test_a_calibrated_or_mock_arm_enables(state):
    r, calls = _robot(state)
    r.enable()
    assert ("POST", protocol.ENABLE) in calls


def test_the_calibration_may_enable_a_provisional_arm():
    r, calls = _robot("provisional", require_calibrated=False)
    r.enable()
    assert ("POST", protocol.ENABLE) in calls


def test_a_robot_without_v1_is_refused_before_anything_changes():
    r, calls = _robot("calibrated", describe=False)
    with pytest.raises(RobotError, match="deploy web_server"):
        r.enable()
    assert ("POST", protocol.ENABLE) not in calls


def test_enable_keeps_the_description():
    r, _ = _robot("calibrated")
    r.enable()
    assert r.description.joints[0].name == "arm_shoulder_pan" and r.description.base is None


def test_the_executor_url_from_the_environment_wins_over_the_config(monkeypatch):
    # The real PiPER's executor is on the Linux laptop, whose address can change (Nov 20).
    from gemma_bot.brain import client as robot_mod

    monkeypatch.setenv("GEMMA_BOT_EXECUTOR_URL", "http://192.168.1.50:8000")
    assert robot_mod.configured_url() == "http://192.168.1.50:8000"
    monkeypatch.delenv("GEMMA_BOT_EXECUTOR_URL")
    assert robot_mod.configured_url() != "http://192.168.1.50:8000"


def test_a_frame_is_asked_for_again_while_a_camera_reconnects(monkeypatch):
    # Dec 1: one HTTP 504 (no fresh frame, the wrist camera reconnecting) ended plan-brain.
    r = Robot(url="http://robot.invalid")
    r._clock_offset = 0.0
    replies = [RobotError("GET: HTTP 504: ", status=504), RobotError("GET: HTTP 504: ", status=504),
               ({"X-Capture-Time": "12.5"}, b"jpeg")]

    def fake_request(method, path, body=None, timeout=5.0):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(r, "_request", fake_request)
    assert r.frame("wrist", after=1.0) == (b"jpeg", 12.5)
    assert not replies


def test_a_frame_still_fails_on_other_errors_and_after_the_gap(monkeypatch):
    from gemma_bot.brain import client

    r = Robot(url="http://robot.invalid")
    r._clock_offset = 0.0
    monkeypatch.setattr(r, "_request", lambda *a, **k: (_ for _ in ()).throw(RobotError("HTTP 404", status=404)))
    with pytest.raises(RobotError, match="404"):
        r.frame("wrist")
    monkeypatch.setattr(client, "FRAME_GAP_S", 0.0)
    monkeypatch.setattr(r, "_request", lambda *a, **k: (_ for _ in ()).throw(RobotError("HTTP 504", status=504)))
    with pytest.raises(RobotError, match="504"):
        r.frame("wrist")
