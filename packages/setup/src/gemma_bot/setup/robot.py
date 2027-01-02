"""Steps 8 to 11: the arm's own program (its executor), and the tasks that move the arm, one at a time.
Each is a fixed command of this repository, run as its own process.

STOP doesn't depend on the task: it takes the executor out of automatic mode, after which it refuses the
task's commands and the arm holds where it is, and then ends the task. A task that dies stops the arm too:
the executor gives up a command 1.5 s after the last heartbeat."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from gemma_bot.brain import paths
from gemma_bot.brain.calibration import own_files
from gemma_bot.protocol import DISABLE, STATUS, STOP, frame
from gemma_bot.setup.arm import ArmError

START_S = 60.0  # the executor's start: the motors' set-up, and the camera's (up to 10 s of retries)
END_S = 10.0  # a task's own clean-up after STOP; then it's killed
UNFINISHED = "unfinished"  # in the arm's own folder from a calibration's start to its end
NAME = re.compile(r"[A-Za-z][A-Za-z -]{1,39}")  # an object as the page may name it
LOGS = paths.RUNS / "setup"


@dataclass(frozen=True)
class Setup:
    """Which arm: the real one, or (sim) a simulated new arm to practise on."""

    sim: int | None = None

    @property
    def robot(self) -> str:
        return "so101_desk" if self.sim is None else "so101_sim"

    @property
    def port(self) -> int:
        return 8000 if self.sim is None else 8001

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def shipped(self) -> Path:
        return paths.ROOT / "configs" / self.robot

    @property
    def logs(self) -> Path:
        """Each arm's own: a practice page beside a real one wiped its log (Jan 1 2027), which tells how a task went."""
        return LOGS / self.own.name

    @property
    def own(self) -> Path:
        """This arm's own calibration folder (paths.OWN_CALIBRATION for its robot)."""
        name = self.robot if self.sim is None else f"{self.robot}_new{self.sim}"
        return paths.OWN_CALIBRATION.parent / name

    @property
    def calibration(self) -> Path:
        """The folder the brain reads now, by its own rule (paths.CALIB_DIR)."""
        return self.own if self.sim is not None or (self.own / "calib.json").exists() else self.shipped

    @property
    def env(self) -> dict[str, str]:
        e = {**os.environ, "GEMMA_BOT_ROBOT": self.robot, "GEMMA_BOT_EXECUTOR_URL": self.url, "PYTHONUNBUFFERED": "1",
             "GEMMA_BOT_CALIBRATION": str(self.calibration)}
        return e

    def executor(self, port: str | None, camera: str | None) -> list[str]:
        if self.sim is not None:
            scene = self.shipped / "scenes" / "calibration.toml"
            return [sys.executable, "-m", "gemma_bot.sim.server", "--scene", str(scene), "--new-arm", str(self.sim),
                    "--allow-uncalibrated", "--host", "127.0.0.1"]
        return [sys.executable, "-m", "gemma_bot.so101_desk.server", "--allow-uncalibrated", "--host", "127.0.0.1",
                "--port-name", str(port), "--wrist-camera", str(camera)]


class Executor:
    """The arm's program: started here, or already running (then used, and left running)."""

    def __init__(self, setup: Setup):
        self.setup = setup
        self.proc: subprocess.Popen | None = None
        self.log = setup.logs / "executor.log"

    def call(self, path: str, post: bool = False, timeout: float = 2.0) -> bytes:
        req = urllib.request.Request(self.setup.url + path, method="POST" if post else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def status(self) -> dict | None:
        try:
            return json.loads(self.call(STATUS))
        except (OSError, ValueError):
            return None

    @property
    def ours(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, port: str | None, camera: str | None) -> None:
        if self.status() is not None:
            return
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", self.setup.port)) == 0 and not self.ours:
                raise ArmError(f"Another program is using port {self.setup.port}. Close it, then try again.")
        if not self.ours:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "w") as out:
                self.proc = subprocess.Popen(self.setup.executor(port, camera), stdin=subprocess.DEVNULL, stdout=out,
                                             stderr=subprocess.STDOUT, env=self.setup.env, start_new_session=True)
        end = time.monotonic() + START_S
        while self.status() is None:
            if self.proc.poll() is not None or time.monotonic() > end:
                said = self.log.read_text()[-1500:]
                self.stop()
                raise ArmError("The arm's program didn't start. Check the arm's power and its two USB cables, then try again.\n" + said)
            time.sleep(0.5)

    def halt(self) -> None:
        """No more automatic moves: the arm holds where it is."""
        for path in (STOP, DISABLE):
            with contextlib.suppress(OSError):
                self.call(path, post=True)

    def stop(self) -> None:
        """Ends it, if started here. The motors go limp: an arm left up drops."""
        if self.ours:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(END_S)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc = None


@dataclass
class Task:
    """A command that moves the arm. judge(output) -> (did it work, in words)."""

    name: str
    argv: list[str]
    judge: callable
    proc: subprocess.Popen | None = None
    stopped: bool = False
    began: float = field(default_factory=time.monotonic)
    result: dict | None = None


class Tasks:
    def __init__(self, setup: Setup, executor: Executor, on_pass):
        self.setup, self.executor, self.on_pass = setup, executor, on_pass
        self.lock = threading.Lock()
        self.now: Task | None = None
        self.log = setup.logs / "task.log"

    @property
    def running(self) -> bool:
        return self.now is not None and self.now.result is None

    def start(self, name: str, argv: list[str], judge) -> None:
        with self.lock:
            if self.running:
                raise ArmError("The arm is busy. Wait until it's done, or press STOP.")
            if self.executor.status() is None:
                raise ArmError("The arm's program isn't running. Start it first, in the step \"Start the arm\".")
            self.log = self.log.with_name(f"{name}.log")  # a pick leaves the calibration's to be read
            self.log.parent.mkdir(parents=True, exist_ok=True)
            task = Task(name, argv, judge)
            with open(self.log, "w") as out:
                task.proc = subprocess.Popen([sys.executable, *argv], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                             env=self.setup.env, cwd=paths.ROOT, start_new_session=True)
            self.now = task
        threading.Thread(target=self._watch, args=(task,), daemon=True).start()

    def _watch(self, task: Task) -> None:
        task.proc.wait()
        said = self.output()
        if task.stopped:
            ok, words = False, "Stopped. The arm is holding where it is."
        else:
            ok, words = task.judge(said)
        task.result = {"ok": ok, "text": words, "log": said[-4000:]}
        if ok:
            self.on_pass(task.name, words)

    def output(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def stop(self) -> None:
        """STOP: the arm first, whatever the task is doing, then the task."""
        task = self.now
        if task is not None and task.result is None:
            task.stopped = True
        self.executor.halt()
        if task is not None and task.result is None:
            with contextlib.suppress(ProcessLookupError):
                task.proc.send_signal(signal.SIGINT)
            threading.Thread(target=self._end, args=(task,), daemon=True).start()

    def _end(self, task: Task) -> None:
        try:
            task.proc.wait(END_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(task.proc.pid, signal.SIGKILL)
        self.executor.halt()  # again: nothing it sent while ending is left running

    def status(self) -> dict:
        t = self.now
        if t is None:
            return {"state": "idle"}
        out = {"name": t.name, "state": "running" if t.result is None else "done", "stage": stage(self.output())}
        return out if t.result is None else {**out, **t.result}


STAGES = (("=== 1. coarse", "1 of 3: finding the ends of each joint's turn"), ("=== 2-3. fine", "2 of 3: looking at the sheet from many sides, to place the camera and correct the joints"),
          ("=== 4. the floor", "3 of 3: touching the sheet gently in three places, to check the height"))


def stage(said: str) -> str | None:
    """Where a calibration is, in words."""
    return next((words for mark, words in reversed(STAGES) if mark in said), None)


# --- the tasks ---


def usable_calibration(setup: Setup, status: dict | None) -> bool:
    """Whether this arm can pick as it is: its motors match their saved file, and its camera and table are measured.
    Not from a calibration that began and didn't end: the motors' new zeros beside the camera's old place (Jan 1 2027)."""
    if (setup.own / UNFINISHED).exists():
        return False
    try:
        calib = json.loads((setup.calibration / "calib.json").read_text())
    except (OSError, ValueError):
        return False
    return (status or {}).get("arm_calibration") == "calibrated" and {"cameras", "floor_tcp_z_m"} <= set(calib)


def motors_file(setup: Setup) -> Path:
    name = setup.robot if setup.sim is None else f"{setup.robot}_new{setup.sim}"
    return Path.home() / ".cache/huggingface/lerobot/calibration/robots" / setup.robot / f"{name}.json"


def calibrate(setup: Setup, thickness_mm: float) -> tuple[list[str], callable]:
    """The full calibration, into this arm's own folder; the motors' file from before kept beside it."""
    _, made = own_files.start(setup.shipped, setup.own)
    if made and motors_file(setup).exists():
        shutil.copy2(motors_file(setup), setup.own / "motors_before.json")
    (setup.own / UNFINISHED).touch()

    def judge(said: str) -> tuple[bool, str]:
        ok, words = judge_calibration(said)
        if ok:
            (setup.own / UNFINISHED).unlink(missing_ok=True)
        return ok, words

    return ["-m", "gemma_bot.brain.calibration.calibrate_all", "--board-thickness", f"{thickness_mm / 1000:.5f}"], judge


def judge_calibration(said: str) -> tuple[bool, str]:
    found = re.findall(r"summary: (\S.*summary\.json)", said)
    try:
        s = json.loads(Path(found[-1]).read_text())
    except (IndexError, OSError, ValueError):
        return False, "The calibration ended early."
    if s.get("state") != "done":
        return False, f"The calibration stopped: {s.get('reason', 'no reason given')}"
    check = (s.get("floor") or {}).get("check") or {}
    if not check.get("made"):
        return False, f"The calibration finished, but couldn't be checked: {check.get('why', 'no touch on the sheet')}."
    if not check["pass"]:
        return False, (f"The camera and the arm disagree by {check['worst_mm']:.1f} mm about the height of the sheet (at most "
                       f"{check['band_mm']:.0f}). Is it taped flat, and its thickness right?")
    return True, f"Calibrated in {s['minutes']:.0f} min: the camera and the arm agree within {check['worst_mm']:.1f} mm"


def _named(what: str) -> str:
    what = " ".join(what.split())
    if not NAME.fullmatch(what):
        raise ArmError("Name the object in a few plain words, for example: red brick.")
    return what


def pick(what: str, small: bool) -> tuple[list[str], callable]:
    """One pick, put back down, the arm folded."""
    return (["-m", "gemma_bot.brain.run_skills", "trials", _named(what), "--n", "1", *(["--small"] if small else [])],
            lambda said: judge_pick(said, what))


def judge_pick(said: str, what: str) -> tuple[bool, str]:
    if "trials: 1 of 1 picks" in said:
        return True, f"Picked up the {what} and put it back down"
    why = re.findall(r"^trial 1: FAILED at \S+ \(\d+ s\) (.*)$", said, re.M)
    return False, f"It didn't pick up the {what}" + (f": {why[-1]}" if why else ".")


def place(what: str, into: str, height_mm: float, small: bool) -> tuple[list[str], callable]:
    what, into = _named(what), _named(into)
    if not 5 <= height_mm <= 60:  # lower than the arm's hover (70 mm) by the brick's own height
        raise ArmError("The bowl should be 5 to 60 mm tall: measure its height in millimetres.")
    return (["-m", "gemma_bot.brain.plan_brain", f"put the {what} in the {into}", "--height", f"{into}={height_mm / 1000:.3f}",
             *(["--small"] if small else [])], lambda said: judge_place(said, what, into))


def judge_place(said: str, what: str, into: str) -> tuple[bool, str]:
    if re.search(r"^SUCCESS:", said, re.M):
        return True, f"Put the {what} in the {into}"
    why = re.findall(r"^NOT DONE: (.*)$", said, re.M)
    return False, "Not done" + (f": {why[-1]}" if why else ".")


def fold() -> tuple[list[str], callable]:
    return ["-m", "gemma_bot.setup.moves", "fold"], lambda said: (
        (True, "Folded") if said.rstrip().endswith("folded") else (False, "The arm couldn't fold from here. Hold it, then press \"Motors off\"."))


def sim_scene(executor: Executor, board_away: bool) -> None:
    """The simulated table set as the page asks of the user's: the sheet, or the brick and the bowl."""
    far, where = 1.5, {"calibration board": (0.20, 0.0), "red brick": (0.45, 0.20), "grey paper bowl": (0.45, -0.20)}
    if board_away:
        where = {"calibration board": (far, 0.0), "red brick": (0.20, 0.05), "grey paper bowl": (0.17, -0.09)}
    for name, (x, y) in where.items():
        body = json.dumps({"name": name, "x": x, "y": y, "yaw_deg": 20.0 if name == "red brick" else 0.0}).encode()
        urllib.request.urlopen(urllib.request.Request(executor.setup.url + "/v1/sim/place", body, {"Content-Type": "application/json"}),
                               timeout=5).close()


def wrist_picture(executor: Executor) -> bytes:
    return executor.call(frame("wrist"), timeout=3.0)
