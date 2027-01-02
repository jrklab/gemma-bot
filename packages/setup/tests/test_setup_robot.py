"""The steps that move the arm: what starts them, what stops them, and how each is judged. No robot."""

import json
import sys
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from gemma_bot.brain.calibration import boards
from gemma_bot.models import so101_kinematics
from gemma_bot.setup import arm, computer, models, robot, server, sheet
from gemma_bot.setup.store import Store

UP = {"arm_calibration": "calibrated"}


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The page on a pretend arm: its program up, its calls noted, its tasks sleeping Python."""
    monkeypatch.setattr(robot.paths, "OWN_CALIBRATION", tmp_path / "own" / "x")
    monkeypatch.setattr(robot, "LOGS", tmp_path)
    monkeypatch.setattr(computer, "facts", lambda folder: {})
    ctx = server.App(Store(tmp_path / "setup.json"), tmp_path / "models", robot.Setup())
    ctx.calls = []
    ctx.executor.status = lambda: dict(UP)
    ctx.executor.call = lambda path, post=False, timeout=2.0: ctx.calls.append(path) or b"{}"
    ctx.tasks.log = tmp_path / "task.log"
    monkeypatch.setattr(ctx.servers, "up", lambda choice: True)
    monkeypatch.setattr(models, "in_the_way", lambda choice: [])
    monkeypatch.setattr(robot, "usable_calibration", lambda setup, st: True)
    ctx.store.answer(models="small", board_thickness_mm=1.25)
    c = TestClient(server.make_app(ctx, {"127.0.0.1:8100"}), base_url="http://127.0.0.1:8100", headers={"X-Setup-Token": ctx.token})
    yield ctx, c
    if ctx.tasks.running:
        ctx.tasks.now.proc.kill()


def _task(monkeypatch, code, judge=lambda said: (True, "done")):
    monkeypatch.setattr(robot, "pick", lambda what, small: (["-c", code], judge))


def _ended(ctx):
    for _ in range(200):
        if not ctx.tasks.running:
            return ctx.tasks.status()
        time.sleep(0.05)
    raise AssertionError("still running")


MOVE = {"clear": True, "what": "red brick", "into": "bowl", "height_mm": 25}


def test_no_move_without_the_users_word(page):
    ctx, c = page
    ctx.store.passes("board", "x")
    for move in ("calibrate", "pick", "place", "fold"):
        assert c.post(f"/api/robot/{move}", json={**MOVE, "clear": False}).status_code == 409
        assert c.post(f"/api/robot/{move}", json=MOVE, headers={"X-Setup-Token": "x"}).status_code == 403
    assert ctx.tasks.now is None


def test_nothing_moves_on_another_arms_calibration(page, monkeypatch):
    ctx, c = page
    monkeypatch.setattr(robot, "usable_calibration", lambda setup, st: False)
    for move in ("pick", "place", "keep"):
        assert c.post(f"/api/robot/{move}", json=MOVE).status_code == 409
    assert ctx.tasks.now is None


def test_one_task_at_a_time_and_a_good_one_passes_its_step(page, monkeypatch):
    ctx, c = page
    _task(monkeypatch, "import time; time.sleep(1)")
    assert c.post("/api/robot/pick", json=MOVE).status_code == 200
    assert c.post("/api/robot/pick", json=MOVE).status_code == 409
    assert c.post("/api/robot/off", json={}).status_code == 409  # not limp mid-move
    assert _ended(ctx)["ok"]
    time.sleep(0.1)
    assert ctx.store.passed["pick"]["summary"] == "done"


def test_stop_halts_the_arm_first_even_when_the_task_wont_end(page, monkeypatch):
    ctx, c = page
    monkeypatch.setattr(robot, "END_S", 0.5)
    _task(monkeypatch, "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)")
    c.post("/api/robot/pick", json=MOVE)
    time.sleep(0.5)
    c.post("/api/robot/stop", json={})
    assert ctx.calls[:2] == [robot.STOP, robot.DISABLE]
    s = _ended(ctx)
    assert not s["ok"] and "Stopped" in s["text"] and "pick" not in ctx.store.passed


def test_objects_are_plain_words_and_never_options(page):
    _, c = page
    for bad in ("--n 50", "red; rm", "", "x" * 60, "brick=1"):
        assert c.post("/api/robot/pick", json={**MOVE, "what": bad}).status_code == 409
        assert c.post("/api/robot/place", json={**MOVE, "into": bad}).status_code == 409
    assert c.post("/api/robot/place", json={**MOVE, "height_mm": 300}).status_code == 409


def test_the_arms_program_needs_its_port_camera_and_motors(page):
    ctx, c = page
    assert c.post("/api/robot/start", json={}).status_code == 409
    ctx.store.answer(port="/dev/x", camera="0")
    assert "motors" in c.post("/api/robot/start", json={}).json()["detail"]
    ctx.store.passes("motors", "x")
    assert c.post("/api/robot/start", json={}).status_code == 200  # up already: used as it is
    assert c.post("/api/robot/off", json={}).status_code == 409  # not ours to stop


def test_a_program_that_wont_start_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "LOGS", tmp_path)
    monkeypatch.setattr(robot.Setup, "port", 1)
    monkeypatch.setattr(robot.Setup, "executor", lambda self, p, c: [sys.executable, "-c", "print('no motor'); raise SystemExit(1)"])
    with pytest.raises(arm.ArmError, match="no motor"):
        robot.Executor(robot.Setup()).start("/dev/x", "0")


@pytest.mark.parametrize("summary, ok, words", [
    ({"state": "done", "minutes": 6.4, "floor": {"check": {"made": True, "pass": True, "worst_mm": 1.4, "band_mm": 3.0}}}, True, "1.4 mm"),
    ({"state": "done", "minutes": 6, "floor": {"check": {"made": True, "pass": False, "worst_mm": 5.2, "band_mm": 3.0}}}, False, "taped flat"),
    ({"state": "done", "minutes": 6, "floor": {"check": {"made": False, "why": "no touch"}}}, False, "no touch"),
    ({"state": "stopped", "reason": "PlanError: x"}, False, "PlanError"),
    (None, False, "early"),
])
def test_a_calibration_is_judged_by_its_own_check(tmp_path, summary, ok, words):
    f = tmp_path / "a folder" / "summary.json"
    f.parent.mkdir()
    if summary:
        f.write_text(json.dumps(summary))
    got = robot.judge_calibration(f"done in 6 min; summary: {f}\n" if summary else "Traceback")
    assert got[0] is ok and words in got[1]


def test_picks_and_places_are_judged_by_what_they_print():
    assert robot.judge_pick("trial 1: OK (40 s) \ntrials: 1 of 1 picks\n", "red brick")[0]
    bad = robot.judge_pick("trial 1: FAILED at close (41 s) closed on nothing\ntrials: 0 of 1 picks\n", "red brick")
    assert not bad[0] and "closed on nothing" in bad[1]
    assert robot.judge_place("\nSUCCESS: done\nlog: x", "a", "b")[0]
    assert "no bowl" in robot.judge_place("\nNOT DONE: no bowl\nlog: x", "a", "b")[1]


def test_calibrating_keeps_the_shipped_files_and_the_motors_from_before(tmp_path, monkeypatch):
    monkeypatch.setattr(robot.paths, "OWN_CALIBRATION", tmp_path / "own" / "x")
    motors = tmp_path / "motors.json"
    motors.write_text("before")
    monkeypatch.setattr(robot, "motors_file", lambda setup: motors)
    setup = robot.Setup()
    assert setup.calibration == setup.shipped  # the owner's arm, until calibrated here
    argv, _ = robot.calibrate(setup, 1.25)
    assert argv[-1] == "0.00125" and setup.calibration == setup.own == tmp_path / "own" / "so101_desk"
    assert setup.env["GEMMA_BOT_CALIBRATION"] == str(setup.own) and (setup.own / "motors_before.json").read_text() == "before"
    assert not robot.usable_calibration(setup, UP)  # its camera isn't measured yet


def test_a_calibration_that_didnt_end_isnt_picked_with(tmp_path, monkeypatch):
    monkeypatch.setattr(robot.paths, "OWN_CALIBRATION", tmp_path / "own" / "x")
    monkeypatch.setattr(robot, "motors_file", lambda setup: tmp_path / "none")
    setup = robot.Setup()
    assert robot.usable_calibration(setup, UP)
    _, judge = robot.calibrate(setup, 1.25)
    (setup.own / "calib.json").write_text((setup.shipped / "calib.json").read_text())  # complete, but from before
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"state": "stopped", "reason": "x"}))
    assert not judge(f"summary: {summary}")[0] and not robot.usable_calibration(setup, UP)
    summary.write_text(json.dumps({"state": "done", "minutes": 6, "floor": {"check": {"made": True, "pass": True, "worst_mm": 1, "band_mm": 3}}}))
    assert judge(f"summary: {summary}")[0] and robot.usable_calibration(setup, UP)


# --- the sheet's place ---


def _look(x_mm, y_mm, turned):
    """The wrist camera's ideal picture of the sheet, moved from its place: the shipped camera, no jaws."""
    setup = robot.Setup()
    cam = json.loads((setup.shipped / "calib.json").read_text())["cameras"]["value"]["wrist"]
    at = sheet.joints(setup, None)
    pose = so101_kinematics.forward_kinematics(np.radians([at[j] for j in sheet.JOINTS])) @ np.array(cam["T_tcp_cam"])
    rays = cv2.undistortPoints(np.stack(np.meshgrid(np.arange(640.0), np.arange(480.0)), -1).reshape(-1, 1, 2), np.array(cam["K"]), np.array(cam["dist"], float))
    rays = np.c_[rays.reshape(-1, 2), np.ones(640 * 480)] @ pose[:3, :3].T
    table = (pose[:3, 3] - rays * (pose[2, 3] / rays[:, 2:]))[:, :2]
    a = np.radians(turned)
    back = (table - [0.2 + x_mm / 1000, y_mm / 1000]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    board = boards.BOARDS["wrist"].generateImage((1000, 700))  # 4 px a mm, its long side along the arm's left-right
    u, v = 500 - back[:, 1] * 4000, 350 - back[:, 0] * 4000
    img = cv2.remap(board, u.reshape(480, 640).astype(np.float32), v.reshape(480, 640).astype(np.float32), cv2.INTER_AREA, borderValue=255)
    return cv2.imencode(".jpg", img)[1].tobytes(), at, setup


@pytest.mark.parametrize("x, y, turned", [(0, 0, 0), (40, 0, 0), (0, -40, 0), (0, 0, 15), (0, 0, 180)])
def test_the_sheets_place_is_read_from_one_look(x, y, turned):
    jpeg, at, setup = _look(x, y, turned)
    p = sheet.place(jpeg, at, setup.shipped, setup.shipped)
    assert (p.away_mm, p.left_mm) == (pytest.approx(x, abs=2), pytest.approx(y, abs=2))
    assert p.turned_deg == pytest.approx(turned % 180, abs=1)


def test_the_way_to_move_it_is_said_for_someone_facing_the_arm():
    far = sheet.OFF_MM + 10
    assert sheet.judge(sheet.Place(0, 0, 0))["state"] == "ok"
    assert "towards the arm" in sheet.judge(sheet.Place(far, 0, 0))["text"]
    assert "to your left" in sheet.judge(sheet.Place(0, far, 0))["text"]
    assert "away from the arm and" in sheet.judge(sheet.Place(-far, -far, 0))["text"]
    assert "° clockwise" in sheet.judge(sheet.Place(far, 0, sheet.TURNED_DEG + 5))["text"]
    assert sheet.judge(None)["state"] == "unseen"


def test_a_misplaced_sheet_holds_the_calibration_back_unless_overruled(page, monkeypatch):
    ctx, c = page
    ctx.store.passes("board", "x")
    monkeypatch.setattr(robot, "calibrate", lambda setup, mm: (["-c", "pass"], lambda said: (True, "done")))
    monkeypatch.setattr(ctx, "sheet", lambda: {"state": "off_place", "text": "Move the sheet"})
    r = c.post("/api/robot/calibrate", json=MOVE)
    assert r.status_code == 409 and r.json()["detail"] == "Move the sheet" and ctx.tasks.now is None
    assert c.post("/api/robot/calibrate", json={**MOVE, "anyway": True}).status_code == 200
    assert c.post("/api/robot/sim-sheet", json={}).status_code == 409  # a real arm's sheet is the user's to place


def test_a_practice_page_keeps_its_logs_and_files_apart_from_the_real_arms():
    real, practice = robot.Setup(), robot.Setup(5)
    assert real.logs != practice.logs and real.own != practice.own and real.port != practice.port


def test_each_kind_of_task_keeps_its_own_log(page):
    ctx, _ = page
    for name in ("calibrate", "pick"):
        ctx.tasks.start(name, ["-c", f"print('{name} ran')"], lambda said: (True, said))
        _ended(ctx)
    assert (ctx.tasks.log.parent / "calibrate.log").read_text() == "calibrate ran\n"
