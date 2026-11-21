"""Parity of gemma_bot.lekiwi's robot and camera with LeRobot's (the fork's, still installed).

- The robot: LeRobot's LeKiwi and ours, each on the same scripted servos (feetech_fakes, from
  packages/feetech/tests), with the same calibration file, must send the same packets and return
  the same values for connect, configure, observations (across the gripper-temperature interval),
  send_action, stop_base and disconnect; the wheel kinematics agree on a grid both ways; the
  calibration file re-saves byte for byte.
- The camera: LeRobot's OpenCVCamera and ours, each on the same fake cv2.VideoCapture, must make
  the same calls on it in the same order (open, FOURCC, size, FPS, release), retry a connect the
  same way, rotate frames the same way; plus read_latest's staleness and disconnect.

One deliberate difference: max_relative_target. LeRobot's send_action raises KeyError with it set
(it looks up "<motor>.pos" among the present positions keyed "<motor>"); ours clips.

The whole module skips without LeRobot: it goes with LeRobot (phase 5 of the plan to drop it).
"""

from __future__ import annotations

import itertools
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages" / "feetech" / "tests"))

import cv2  # noqa: E402
import lerobot.robots.robot as lr_robot_module  # noqa: E402
from feetech_fakes import FakeServos, fake_sdk  # noqa: E402
from lerobot.cameras.configs import Cv2Rotation as LrRotation  # noqa: E402
from lerobot.cameras.opencv import (  # noqa: E402
    OpenCVCamera as LrCamera,
    OpenCVCameraConfig as LrCameraConfig,
)
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig as LrConfig  # noqa: E402
from lerobot.robots.lekiwi.lekiwi import LeKiwi as LrLeKiwi  # noqa: E402

from gemma_bot.feetech import tables  # noqa: E402
from gemma_bot.feetech.bus import DeviceNotConnectedError  # noqa: E402
from gemma_bot.feetech.encoding import encode_sign_magnitude  # noqa: E402
from gemma_bot.lekiwi import robot as our_robot_module  # noqa: E402
from gemma_bot.lekiwi.camera import (  # noqa: E402
    Cv2Rotation,
    OpenCVCamera,
    OpenCVCameraConfig,
)
from gemma_bot.lekiwi.robot import LeKiwi, LeKiwiConfig  # noqa: E402

TABLE = tables.STS_SMS_SERIES_CONTROL_TABLE
ROBOT_ID = "kiwi_parity"
CALIBRATION = {
    "arm_shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1727, "range_min": 795, "range_max": 3299},
    "arm_shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 1552, "range_min": 857, "range_max": 3099},
    "arm_elbow_flex": {"id": 3, "drive_mode": 1, "homing_offset": 943, "range_min": 946, "range_max": 3150},
    "arm_wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": -2047, "range_min": 850, "range_max": 3200},
    "arm_wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 2047, "range_min": 0, "range_max": 4095},
    "arm_gripper": {"id": 6, "drive_mode": 0, "homing_offset": -1001, "range_min": 2030, "range_max": 3501},
    "base_left_wheel": {"id": 7, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
    "base_back_wheel": {"id": 8, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
    "base_right_wheel": {"id": 9, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095},
}
ARM = [m for m in CALIBRATION if m.startswith("arm_")]


def plain(x):
    """Results compared by value and type (np.float64 vs float shows)."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float) and np.isnan(x):
        return (type(x).__name__, "nan")
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return (type(x).__name__, x)
    return x


def outcome(fn, *args, **kwargs):
    try:
        return plain(fn(*args, **kwargs))
    except Exception as e:  # noqa: BLE001 - the failure itself is what's compared
        return ("raise", type(e).__name__, str(e).replace("FeetechBus", "FeetechMotorsBus"))


def set_reg(servos, name, values: dict[int, int]):
    addr, length = TABLE[name]
    for id_, v in values.items():
        servos.set(id_, addr, length, v)


def calibrated_servos(calibrated=True) -> FakeServos:
    servos = FakeServos(range(1, 10))
    for c in CALIBRATION.values():
        id_ = c["id"]
        if calibrated:
            set_reg(servos, "Min_Position_Limit", {id_: c["range_min"]})
            set_reg(servos, "Max_Position_Limit", {id_: c["range_max"]})
            set_reg(servos, "Homing_Offset", {id_: encode_sign_magnitude(c["homing_offset"], 11)})
        set_reg(servos, "Present_Position", {id_: (c["range_min"] + c["range_max"]) // 2})
    set_reg(servos, "Present_Temperature", {6: 41})
    return servos


@pytest.fixture
def calibration_dir(tmp_path, monkeypatch):
    """The calibration file at LeRobot's path under a temporary HF_LEROBOT_CALIBRATION (read at
    each call by ours, at import by LeRobot's: its module constant patched too)."""
    root = tmp_path / "calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(root))
    monkeypatch.setattr(lr_robot_module, "HF_LEROBOT_CALIBRATION", root)
    path = root / "robots" / "lekiwi" / f"{ROBOT_ID}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(CALIBRATION, indent=4))
    return path


@pytest.fixture
def clock(monkeypatch):
    """time.perf_counter as a fixed 1/30 s step (LeKiwi's arm speeds come from it); reset per run."""
    state = {}

    def reset():
        state["it"] = itertools.count()

    def perf_counter():
        return next(state["it"]) / 30.0

    reset()
    monkeypatch.setattr(time, "perf_counter", perf_counter)
    return reset


def build(impl, servos, **config):
    with fake_sdk(servos):
        if impl == "lerobot":
            return LrLeKiwi(LrConfig(port="/dev/fake", id=ROBOT_ID, cameras={}, **config))
        return LeKiwi(LeKiwiConfig(port="/dev/fake", id=ROBOT_ID, cameras={}, **config))


def parity(scenario, clock, servos_factory=calibrated_servos, **config):
    runs = {}
    for impl in ("lerobot", "ours"):
        clock()
        servos = servos_factory()
        robot = build(impl, servos, **config)
        results = scenario(robot, servos)
        runs[impl] = (list(servos.log), results)  # a copy: a robot left connected disconnects when collected
    assert runs["ours"][0] == runs["lerobot"][0]
    assert runs["ours"][1] == runs["lerobot"][1]
    return runs["ours"]


# --- the robot ---


def test_construction_reads_the_calibration_file(calibration_dir):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    assert ours.calibration_fpath == lr.calibration_fpath == calibration_dir
    assert {m: vars(c) for m, c in ours.calibration.items()} == {m: vars(c) for m, c in lr.calibration.items()}
    assert {m: vars(c) for m, c in ours.bus.calibration.items()} == CALIBRATION
    assert (ours.arm_motors, ours.base_motors) == (lr.arm_motors, lr.base_motors)
    assert {m: (v.id, v.model, v.norm_mode.value) for m, v in ours.bus.motors.items()} == {
        m: (v.id, v.model, v.norm_mode.value) for m, v in lr.bus.motors.items()
    }
    assert ours.observation_features == lr.observation_features
    assert ours.action_features == lr.action_features
    assert str(ours) == str(lr)


def test_a_session_connect_observe_act_stop_disconnect(calibration_dir, clock):
    """connect(calibrate=False) (with configure), 62 observations (the temperature read at the
    1st and the 61st), actions on arm and base, stop_base, disconnect."""

    def scenario(robot, servos):
        out = [outcome(robot.connect, calibrate=False), outcome(lambda: robot.is_calibrated)]
        for i in range(62):
            set_reg(servos, "Present_Position", {id_: 1500 + 7 * i * id_ for id_ in range(1, 7)})
            set_reg(servos, "Present_Velocity", {7: 100 + i, 8: encode_sign_magnitude(-50 - i, 15), 9: 3 * i})
            set_reg(servos, "Present_Load", {id_: encode_sign_magnitude((-1) ** id_ * 20 * id_, 10) for id_ in range(1, 7)})
            set_reg(servos, "Present_Temperature", {6: 40 + i})
            out.append(outcome(robot.get_observation))
        for x, y, theta in [(0.1, 0.0, 0.0), (0.0, -0.2, 30.0), (0.5, 0.5, 180.0), (0.0, 0.0, 0.0)]:
            action = {f"{m}.pos": 10.0 * k - 30.0 for k, m in enumerate(ARM)}
            action["arm_gripper.pos"] = 42.5
            out.append(outcome(robot.send_action, {**action, "x.vel": x, "y.vel": y, "theta.vel": theta}))
        out.append(outcome(robot.stop_base))
        out.append(outcome(robot.disconnect))
        out.append(outcome(lambda: robot.is_connected))
        out.append(outcome(robot.get_observation))  # not connected
        return out

    log, results = parity(scenario, clock)
    reads = [e for e in log if e[0] == "sync_read" and e[1] == TABLE["Present_Temperature"][0]]
    assert len(reads) == 2
    assert results[-1][1] == "DeviceNotConnectedError"


def test_connect_with_calibrate_writes_the_file_to_mismatched_motors(calibration_dir, clock, monkeypatch):
    """LeKiwi.calibrate()'s first branch (ENTER at its prompt): the file written to the motors."""
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    def scenario(robot, servos):
        return [outcome(robot.connect), outcome(lambda: robot.is_calibrated)]

    _, results = parity(scenario, clock, servos_factory=lambda: calibrated_servos(calibrated=False))
    assert results[-1] is True


def test_send_action_clips_with_max_relative_target(calibration_dir, clock):
    """LeRobot's raises KeyError here; ours clips, and then sends what LeRobot's sends for the
    clipped action without the cap."""
    action = {f"{m}.pos": 90.0 for m in ARM} | {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 10.0}

    lr = build("lerobot", calibrated_servos(), max_relative_target=5.0)
    lr.connect(calibrate=False)
    with pytest.raises(KeyError):
        lr.send_action(action)

    servos = calibrated_servos()
    ours = build("ours", servos, max_relative_target=5.0)
    ours.connect(calibrate=False)
    present = ours.bus.sync_read("Present_Position", ours.arm_motors)
    servos.log.clear()
    sent = ours.send_action(action)
    for m in ARM:
        assert sent[f"{m}.pos"] == pytest.approx(present[m] + 5.0)
    ours_log = servos.log[1:]  # after the present-position read

    servos = calibrated_servos()
    lr = build("lerobot", servos)
    lr.connect(calibrate=False)
    servos.log.clear()
    assert lr.send_action(sent) == sent
    assert ours_log == servos.log


def test_wheel_kinematics_agree_both_ways(calibration_dir):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    for x, y, theta in itertools.product([-0.6, -0.1, 0.0, 0.05, 0.3], [-0.4, 0.0, 0.2], [-200.0, -15.0, 0.0, 90.0]):
        assert plain(ours.body_to_wheel_raw(x, y, theta)) == plain(lr._body_to_wheel_raw(x, y, theta))
        assert ours._body_to_wheel_raw(x, y, theta) == ours.body_to_wheel_raw(x, y, theta)
    for raw in itertools.product([-40000, -3000, -1, 0, 7, 4500, 32767], repeat=3):
        assert plain(ours.wheel_raw_to_body(*raw)) == plain(lr._wheel_raw_to_body(*raw))
    for degps in [-1e6, -123.4, 0.0, 0.04, 400.0, 1e6]:
        assert ours.degps_to_raw(degps) == LrLeKiwi._degps_to_raw(degps)


def test_calibration_saves_byte_identical(calibration_dir, tmp_path):
    lr, ours = build("lerobot", FakeServos([])), build("ours", FakeServos([]))
    lr._save_calibration(tmp_path / "lr.json")
    ours.save_calibration(tmp_path / "ours.json")
    assert (tmp_path / "ours.json").read_bytes() == (tmp_path / "lr.json").read_bytes()
    original = calibration_dir.read_bytes()
    ours.save_calibration()
    assert calibration_dir.read_bytes() == original == (tmp_path / "lr.json").read_bytes()
    assert ours._save_calibration is not None and ours._load_calibration is not None


def test_the_lekiwi_cameras_config_is_lerobots():
    lr, ours = LrConfig().cameras, LeKiwiConfig().cameras
    assert set(ours) == set(lr) == {"front", "wrist"}
    for role in ours:
        a, b = vars(ours[role]), vars(lr[role])
        assert {k: getattr(v, "value", v) for k, v in a.items()} == {k: getattr(v, "value", v) for k, v in b.items()}
    assert our_robot_module.TEMP_READ_EVERY == 60 and our_robot_module.READ_STATS_EVERY == 1800


# --- the camera ---


class FakeCapture:
    """cv2.VideoCapture's stand-in: its calls logged in FakeCapture.log (reads only counted),
    properties as set (or `defaults`), frames of the set size, a numbered pattern in BGR.
    fail_opens: how many opens fail first. stall: an Event that holds reads while set."""

    log: list = []
    fail_opens = 0
    defaults: dict = {}
    refuse: set = set()  # properties whose set() fails
    stall = threading.Event()

    def __init__(self, index_or_path, backend=None):
        FakeCapture.log.append(("open", str(index_or_path), int(backend)))
        self.opened = FakeCapture.fail_opens <= 0
        FakeCapture.fail_opens -= 1
        self.props = {
            cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
            cv2.CAP_PROP_FPS: 15.0,
            cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*"YUYV")),
            **FakeCapture.defaults,
        }
        self.frames = 0

    def isOpened(self):  # noqa: N802
        return self.opened

    def set(self, prop, value):
        FakeCapture.log.append(("set", prop, value))
        if prop in FakeCapture.refuse:
            return False
        self.props[prop] = float(value)
        return True

    def get(self, prop):
        FakeCapture.log.append(("get", prop))
        return self.props[prop]

    def read(self):
        while FakeCapture.stall.is_set() and self.opened:
            time.sleep(0.005)
        time.sleep(0.005)
        self.frames += 1
        h, w = int(self.props[cv2.CAP_PROP_FRAME_HEIGHT]), int(self.props[cv2.CAP_PROP_FRAME_WIDTH])
        frame = np.zeros((h, w, 3), np.uint8)
        frame[:, :, 0] = np.arange(w, dtype=np.uint8)[None, :]  # blue ramps along x
        frame[: h // 2, :, 2] = 200  # red: the top half
        return True, frame

    def release(self):
        FakeCapture.log.append(("release",))
        self.opened = False

    def getBackendName(self):  # noqa: N802
        return "FAKE"


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    FakeCapture.log, FakeCapture.fail_opens, FakeCapture.defaults, FakeCapture.refuse = [], 0, {}, set()
    FakeCapture.stall.clear()
    yield FakeCapture
    FakeCapture.stall.clear()


CAMERAS = {
    "lerobot": (LrCamera, LrCameraConfig, LrRotation),
    "ours": (OpenCVCamera, OpenCVCameraConfig, Cv2Rotation),
}


def camera(impl, rotation="NO_ROTATION", **kwargs):
    cls, cfg, rot = CAMERAS[impl]
    kwargs = {"index_or_path": "/dev/v4l/by-path/fake", "fps": 30, "width": 640, "height": 480,
              "fourcc": "MJPG", "warmup_s": 0, **kwargs}
    return cls(cfg(rotation=rot[rotation], **kwargs))


def camera_parity(capture, scenario, **kwargs):
    """Runs the scenario's steps on each camera; asserts the same calls on the capture and the
    same results (or errors)."""
    runs = {}
    for impl in ("lerobot", "ours"):
        capture.log = []
        cam = camera(impl, **kwargs)
        out = []
        for step in scenario:
            try:
                out.append(plain(step(cam)))
            except Exception as e:  # noqa: BLE001
                out.append(("raise", type(e).__name__, str(e)))
        if cam.thread is not None:
            cam.disconnect()
        runs[impl] = (list(capture.log), out)
    assert runs["ours"] == runs["lerobot"]
    return runs["ours"]


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"fourcc": None},
        {"fps": None, "width": None, "height": None},
        {"rotation": "ROTATE_90"},
        {"rotation": "ROTATE_270", "width": None, "height": None},
        {"color_mode": "bgr", "backend": 200},
    ],
    ids=["mjpg-640x480-30", "no-fourcc", "camera-defaults", "rot90", "rot270-defaults", "bgr-v4l2"],
)
def test_camera_connect_applies_the_settings_in_lerobots_order(capture, settings):
    def size(cam):
        return [cam.width, cam.height, cam.fps, cam.capture_width, cam.capture_height]

    log, out = camera_parity(capture, [lambda c: c.connect(), size, lambda c: c.is_connected], **settings)
    assert log[0][0] == "open" and out[-1] is True


def test_camera_settings_refused(capture):
    capture.refuse = {cv2.CAP_PROP_FPS}
    _, out = camera_parity(capture, [lambda c: c.connect(), lambda c: c.is_connected])
    assert out[0][:2] == ("raise", "RuntimeError") and out[1] is False


def test_camera_fourcc_refused_is_only_logged(capture):
    capture.refuse = {cv2.CAP_PROP_FOURCC}
    _, out = camera_parity(capture, [lambda c: c.connect(), lambda c: c.is_connected])
    assert out[-1] is True


def test_camera_connect_retries_until_it_opens(capture):
    """The fork's retry: two failed opens, then the third attempt connects."""
    runs = []
    for impl in ("lerobot", "ours"):
        capture.log, capture.fail_opens = [], 2
        cam = camera(impl, connect_retry_timeout_s=5, connect_retry_interval_s=0.01)
        cam.connect()
        assert cam.is_connected
        cam.disconnect()
        runs.append(list(capture.log))
    assert runs[0] == runs[1]
    assert [e[0] for e in runs[1]].count("open") == 3


def test_camera_connect_gives_up_when_the_retry_time_is_out(capture):
    runs = []
    for impl in ("lerobot", "ours"):
        capture.log, capture.fail_opens = [], 10**6
        cam = camera(impl, connect_retry_timeout_s=0.1, connect_retry_interval_s=0.03)
        with pytest.raises(ConnectionError) as e:
            cam.connect()
        assert "failed to connect after" in str(e.value)
        runs.append([x[0] for x in capture.log])
    assert set(runs[0]) == set(runs[1]) == {"open", "release"} and len(runs[1]) >= 4
    for impl in ("lerobot", "ours"):  # no retry: the first error itself
        capture.fail_opens = 1
        with pytest.raises(ConnectionError, match="Failed to open"):
            camera(impl).connect()


def test_camera_warmup_waits_for_a_frame(capture):
    for impl in ("lerobot", "ours"):
        cam = camera(impl, warmup_s=1)
        t0 = time.monotonic()
        cam.connect()
        assert time.monotonic() - t0 >= 1.0
        assert cam.latest_frame is not None
        cam.disconnect()


@pytest.mark.parametrize("rotation", ["NO_ROTATION", "ROTATE_90", "ROTATE_180", "ROTATE_270"])
@pytest.mark.parametrize("color_mode", ["rgb", "bgr"])
def test_camera_frames_rotated_and_coloured_as_lerobots(capture, rotation, color_mode):
    frames = {}
    for impl in ("lerobot", "ours"):
        cam = camera(impl, rotation=rotation, color_mode=color_mode)
        cam.connect()
        frames[impl] = (cam.read(), cam.async_read(timeout_ms=1000), cam.read_latest())
        cam.disconnect()
    for a, b in zip(frames["ours"], frames["lerobot"], strict=True):
        assert a.shape == b.shape == (480, 640, 3)  # width and height are the rotated frame's
        np.testing.assert_array_equal(a, b)


def test_camera_read_latest_goes_stale_when_frames_stop(capture):
    cam = camera("ours")
    cam.connect()
    assert cam.read_latest(max_age_ms=500) is not None
    capture.stall.set()
    time.sleep(0.15)
    with pytest.raises(TimeoutError, match="too old"):
        cam.read_latest(max_age_ms=50)
    cam.async_read(timeout_ms=30)  # the last frame before the stall, not yet consumed
    with pytest.raises(TimeoutError):
        cam.async_read(timeout_ms=30)
    capture.stall.clear()
    time.sleep(0.05)
    assert cam.read_latest(max_age_ms=500) is not None
    cam.disconnect()


def test_camera_disconnect_stops_the_read_thread(capture):
    cam = camera("ours")
    cam.connect()
    thread = cam.thread
    assert thread.is_alive()
    cam.disconnect()
    assert not thread.is_alive() and cam.thread is None and cam.videocapture is None
    assert capture.log[-1] == ("release",) and not cam.is_connected
    with pytest.raises(DeviceNotConnectedError):
        cam.read_latest()
    with pytest.raises(DeviceNotConnectedError):
        cam.disconnect()
    cam.connect()  # and it connects again, as the camera watchdog does (robot_bridge)
    assert cam.is_connected
    cam.disconnect()
    assert type(cam)(cam.config).config is cam.config  # the watchdog's replacement camera
