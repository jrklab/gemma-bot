"""The setup page: gemma-bot set up on an SO-101 by clicking through steps, each passed by a check.

    uv run gemma-bot-setup          # opens http://127.0.0.1:8100

It runs programs on this computer, so only this computer's own browser may use it: it listens on
127.0.0.1, answers only to that name (another site's page can't point its name here), and takes a
command only with the token in the page it served. What it runs is fixed; the page sends choices,
each checked against what was offered. Steps 1 to 7 don't move the arm. Each move in the later ones needs
its own click, with the user's word that the table is clear, and STOP ends any of them.

    uv run gemma-bot-setup --sim 1  # practice: a simulated new arm (number 1) instead of a real one"""

from __future__ import annotations

import argparse
import contextlib
import logging
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gemma_bot.brain import paths
from gemma_bot.setup import arm, cameras, computer, models, robot, sheet
from gemma_bot.setup.store import DEFAULT, Store

STATIC = Path(__file__).parent / "static"
TARGETS = paths.ROOT / "packages/brain/src/gemma_bot/brain/calibration/targets"  # the printable board
PORT = 8100
SIM_BOARD_MM = 1.25  # the simulated sheet's thickness (gemma_bot.sim.model BOARD_THICKNESS_M)
# The board's squares are 25 mm (targets/make_boards.py): four of them, and how far off a print may
# be. Scaled "to fit" a page comes out 3-6% small; a ruler reads to about half a millimetre.
FOUR_SQUARES_MM, PRINT_TOLERANCE_MM = 100.0, 1.0
THICKNESS_MM = (0.1, 10.0)  # paper alone, to a thick board
STEPS = ("computer", "models", "board", "connect", "motors", "camera", "gemma", "robot", "calibrate", "pick", "place")
MOVES = ("calibrate", "pick", "place")  # what a calibration, and then a pick, rests on, in order


class Choice(BaseModel):
    value: str


class Move(BaseModel):
    clear: bool  # the user's word, for this move: hands and things out of the arm's reach
    what: str = ""
    into: str = ""
    height_mm: float = 0.0
    anyway: bool = False  # calibrate with the sheet not found where it belongs


class Start(BaseModel):
    stop: list[int] = []  # the programs the page named on its button, by pid


class Board(BaseModel):
    paper: str
    four_squares_mm: float
    thickness_mm: float
    flat: bool


class App:
    """What the page's requests act on."""

    def __init__(self, store: Store, folder: Path = models.FOLDER, setup: robot.Setup = robot.Setup()):  # noqa: B008 - frozen
        self.store = store
        self.folder = folder
        self.token = secrets.token_urlsafe(24)
        self.pictures = Path(tempfile.mkdtemp(prefix="gemma-bot-setup-"))
        self.found_cameras: list[dict] = []
        self.looking = threading.Lock()
        self.download = models.Download(self._downloaded, folder)
        self.servers = models.Servers(self._gemma_ready)
        self.motors = arm.Motors(self._motors_pass)
        self.setup = setup
        self.executor = robot.Executor(setup)
        store.unpass("robot")  # running or not is seen afresh at each start
        self.tasks = robot.Tasks(setup, self.executor, self._moved)

    @property
    def choice(self) -> str | None:
        return self.store.answers.get("models")

    def _downloaded(self, choice: str) -> None:
        if choice == self.choice:
            self.store.passes("models", "Both models downloaded and checked" if choice == "both" else "The small model downloaded and checked")

    def _gemma_ready(self, choice: str, answers: list) -> None:
        self.store.passes("gemma", f"Gemma runs here and answers in {max(s for _, s in answers):.1f} s")

    def _motors_pass(self, rows: list[dict]) -> None:
        self.store.passes("motors", f"Six motors, each in its place, on {min(r['volts'] for r in rows):.1f} V")

    def _moved(self, name: str, words: str) -> None:
        if name in MOVES:
            self.store.passes(name, words)

    def robot_state(self) -> dict:
        st = self.executor.status()
        return {"up": st is not None, "ours": self.executor.ours, "calibration": (st or {}).get("arm_calibration"),
                "usable": robot.usable_calibration(self.setup, st), "task": self.tasks.status()}

    def sheet(self) -> dict:
        """Where the calibration sheet lies, in words (sheet.judge)."""
        status = self.executor.status()
        if status is None or self.tasks.running:
            return {"state": "off"}
        try:
            jpeg = robot.wrist_picture(self.executor)
        except OSError:
            return {"state": "off"}
        return sheet.judge(sheet.place(jpeg, sheet.joints(self.setup, status), self.setup.calibration, self.setup.shipped))

    def state(self) -> dict:
        return {
            "steps": STEPS,
            "sim": self.setup.sim,
            "passed": self.store.passed,
            "answers": self.store.answers,
            "download": self.download.status,
            "servers": self.servers.status,
            "left_bytes": models.missing_bytes(self.choice, self.folder) if self.choice else None,
            "sizes": {c: sum(f.size for f in models.files(c)) for c in ("both", "small")},
        }

    def close(self) -> None:
        self.download.stop()
        self.motors.close()
        if self.tasks.running:
            self.tasks.stop()
        if self.executor.ours:
            if sys.stdin.isatty() and self.setup.sim is None:
                with contextlib.suppress(EOFError, KeyboardInterrupt):
                    input("\nThe arm's motors are about to switch off. If it isn't folded on the table, hold it. Then press Enter. ")
            self.executor.stop()
        self.servers.stop()


def make_app(ctx: App, hosts: set[str]) -> FastAPI:
    app = FastAPI(title="gemma-bot setup", docs_url=None, redoc_url=None, openapi_url=None)
    store = ctx.store

    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        if request.headers.get("host", "") not in hosts:
            return JSONResponse({"detail": "not this page's address"}, 403)
        if request.method not in ("GET", "HEAD") and not secrets.compare_digest(
                request.headers.get("x-setup-token", ""), ctx.token):
            return JSONResponse({"detail": "This page is from an earlier start. Reload it."}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"  # no other site may wrap it and steer the clicks
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(arm.ArmError)
    async def said(_: Request, e: arm.ArmError):
        return JSONResponse({"detail": str(e)}, 409)

    @app.get("/")
    def page():
        return HTMLResponse((STATIC / "index.html").read_text().replace("{{token}}", ctx.token))

    @app.get("/api/state")
    def state():
        return ctx.state()

    # 1. the computer
    @app.post("/api/computer")
    def check_computer():
        f = computer.facts(ctx.folder)
        return {"facts": f, **computer.judge(f)}

    @app.post("/api/computer/choose")
    def choose_models(c: Choice):
        f = computer.facts(ctx.folder)
        v = computer.judge(f)
        if v["problems"]:
            raise HTTPException(409, " ".join(v["problems"]))
        if c.value not in ("both", "small"):
            raise HTTPException(422, "both or small")
        if c.value == "both" and v["models"] != "both":
            raise HTTPException(409, "This computer doesn't have the memory for both models.")
        need = models.missing_bytes(c.value, ctx.folder) / computer.GIB + 2  # convention: room to spare
        if f["disk_free_gib"] < need:
            raise HTTPException(409, f"Not enough free disk space: {need:.0f} GB needed, {f['disk_free_gib']:.0f} GB free.")
        if c.value != ctx.choice:
            ctx.download.stop()
            store.unpass("models", "gemma")
        store.answer(models=c.value)
        store.passes("computer", f"{f['memory_gib']:.0f} GB of memory: " + ("both models" if c.value == "both" else "the small model"))
        return ctx.state()

    # 2. Gemma's files
    @app.post("/api/models/download")
    def download():
        if not ctx.choice:
            raise HTTPException(409, "Do step 1 first: it decides which models you need.")
        if ctx.download.running and ctx.download.stop_asked.is_set():
            raise HTTPException(409, "The download is just stopping. Try again in a moment.")
        store.unpass("models")
        ctx.download.start(ctx.choice)
        return ctx.state()

    @app.post("/api/models/pause")
    def pause():
        ctx.download.stop()
        return ctx.state()

    # 3. the board
    @app.get("/api/board/{paper}.pdf")
    def board_pdf(paper: str):
        if paper not in ("a4", "letter"):
            raise HTTPException(404)
        return FileResponse(TARGETS / f"wrist_charuco_10x7_25mm_{paper}.pdf", media_type="application/pdf")

    @app.get("/api/board.png")
    def board_png():
        return FileResponse(TARGETS / "wrist_charuco_10x7_25mm_preview.png")

    @app.post("/api/board")
    def board(b: Board):
        off = b.four_squares_mm - FOUR_SQUARES_MM
        if b.paper not in ("a4", "letter"):
            raise HTTPException(422, "a4 or letter")
        if not abs(off) <= PRINT_TOLERANCE_MM:
            raise HTTPException(409, f"Four squares should measure 100 mm, yours measure {b.four_squares_mm:g} mm. Print it again with "
                                "the scale at 100% (\"actual size\"), not \"fit to page\".")
        if not THICKNESS_MM[0] <= b.thickness_mm <= THICKNESS_MM[1]:
            raise HTTPException(409, "The thickness should be in millimetres, for example 1.25 for paper on thin card.")
        if not b.flat:
            raise HTTPException(409, "Glue the sheet flat first: a curled sheet was the largest error in our own calibration.")
        store.answer(paper=b.paper, board_thickness_mm=b.thickness_mm)
        store.passes("board", f"Printed to size, {b.thickness_mm:g} mm thick")
        return ctx.state()

    # 4. the USB port
    @app.get("/api/ports")
    def ports():
        found = arm.ports()
        return {"ports": found, "chosen": store.answers.get("port")}

    @app.post("/api/ports/choose")
    def choose_port(c: Choice):
        if c.value not in [p["device"] for p in arm.ports()]:
            raise HTTPException(409, "That port is gone. Plug the arm in again.")
        if hint := arm.access_hint(c.value):
            raise HTTPException(409, hint)
        ctx.motors.close()  # the motor check's hold on the port
        arm.refuse_if_busy(c.value)
        store.unpass("connect")
        found = arm.identify(c.value)
        if found["danger"]:
            raise HTTPException(409, found["danger"])
        if c.value != store.answers.get("port") or found["version"] != store.answers.get("motor_volts"):
            store.unpass("motors")
        store.answer(port=c.value, motor_volts=found["version"])
        kind = f"{found['version']} V motors" if found["version"] else "Motors found"
        store.passes("connect", f"{kind}, getting {found['volts']:.1f} V")
        return {**ctx.state(), "warn": found["warn"]}

    # 5. the motors
    @app.post("/api/motors/start")
    def motors_start():
        if not store.answers.get("port"):
            raise HTTPException(409, "Choose the arm's USB port first, in the step before.")
        store.unpass("motors")
        ctx.motors.open(store.answers["port"])
        return ctx.motors.read()

    @app.post("/api/motors/read")
    def motors_read():
        return ctx.motors.read()

    @app.post("/api/motors/stop")
    def motors_stop():
        ctx.motors.close()
        return ctx.state()

    # 6. the camera
    @app.post("/api/cameras")
    def look():
        if arm.executor_running():
            raise HTTPException(409, "The robot's own program is running (port 8000) and is using the camera. Fold the arm, stop that "
                                "program with Ctrl-C in its window, then try again.")
        if not ctx.looking.acquire(blocking=False):
            raise HTTPException(409, "Already looking: wait a few seconds.")
        try:
            ctx.found_cameras, said = cameras.look_apart(ctx.pictures)
        except subprocess.TimeoutExpired:
            ctx.found_cameras, said = [], ""
        finally:
            ctx.looking.release()
        return {"cameras": [{**x, "called": cameras.called(x["camera"])} for x in ctx.found_cameras], "log": said}

    @app.get("/api/cameras/{n}.jpg")
    def picture(n: int):
        f = ctx.pictures / f"{n}.jpg"
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f)

    @app.post("/api/cameras/choose")
    def choose_camera(c: Choice):
        cam = next((x for x in ctx.found_cameras if x["camera"] == c.value), None)
        if cam is None:
            raise HTTPException(409, "Take the pictures again, then choose one.")
        if cam["dark"]:
            raise HTTPException(409, "That picture is black. Take off the lens cap, or allow Terminal to use the camera, then look again.")
        store.answer(camera=c.value)
        store.passes("camera", f"The wrist camera is {cameras.called(c.value)}")
        return ctx.state()

    # 8. the arm's program
    @app.get("/api/robot")
    def robot_state():
        return ctx.robot_state()

    @app.get("/api/robot/wrist.jpg")
    def wrist():
        try:
            return Response(robot.wrist_picture(ctx.executor), media_type="image/jpeg")
        except OSError:
            raise HTTPException(503, "no picture") from None

    @app.post("/api/robot/start")
    def robot_start():
        if ctx.setup.sim is None and not (store.answers.get("port") and store.answers.get("camera")):
            raise HTTPException(409, "Choose the arm's USB port and its camera first (steps 4 and 6).")
        if ctx.setup.sim is None and "motors" not in store.passed:
            raise HTTPException(409, "Check the motors first (step 5): a motor in the wrong place would move the wrong way.")
        ctx.motors.close()
        ctx.executor.start(store.answers.get("port"), store.answers.get("camera"))
        store.passes("robot", "The arm's program is running")
        return ctx.robot_state()

    @app.post("/api/robot/off")
    def robot_off():
        if ctx.tasks.running:
            raise HTTPException(409, "The arm is moving. Press STOP first.")
        if ctx.executor.status() is not None and not ctx.executor.ours:
            raise HTTPException(409, "The arm's program wasn't started by this page. Stop it with Ctrl-C in its own window.")
        ctx.executor.stop()
        store.unpass("robot")
        return ctx.robot_state()

    @app.post("/api/robot/stop")
    def stop():
        ctx.tasks.stop()
        return ctx.robot_state()

    # 9 to 11. the moves
    def go(name: str, m: Move, command) -> dict:
        if not m.clear:
            raise HTTPException(409, "First clear the table around the arm and keep your hands away, then tick the box.")
        if ctx.tasks.running:
            raise arm.ArmError("The arm is busy. Wait until it's done, or press STOP.")
        ctx.tasks.start(name, *command())
        return ctx.robot_state()

    def ready_to_pick() -> None:
        if not ctx.robot_state()["usable"]:
            raise HTTPException(409, "Calibrate the arm first.")
        if not ctx.choice or not ctx.servers.up(ctx.choice) or models.in_the_way(ctx.choice):
            raise HTTPException(409, "Gemma isn't running. Start it in step 7.")

    @app.post("/api/robot/keep")
    def keep():
        if not ctx.robot_state()["usable"]:
            raise HTTPException(409, "This arm isn't calibrated yet.")
        store.passes("calibrate", "Calibrated before; kept as it is")
        return ctx.state()

    @app.get("/api/robot/sheet")
    def sheet_state():
        return ctx.sheet()

    @app.post("/api/robot/sim-sheet")
    def sim_sheet():
        """Practice: what the user does by hand."""
        if ctx.setup.sim is None:
            raise HTTPException(409, "Only the simulated arm's sheet can be placed from here.")
        if ctx.tasks.running:
            raise HTTPException(409, "The arm is moving. Press STOP first.")
        robot.sim_scene(ctx.executor, board_away=False)
        return ctx.sheet()

    @app.post("/api/robot/calibrate")
    def calibrate(m: Move):
        if "board" not in store.passed:
            raise HTTPException(409, "Print and measure the sheet first (step 3).")

        def command():
            store.unpass(*MOVES)
            return robot.calibrate(ctx.setup, store.answers["board_thickness_mm"])
        if ctx.executor.status() is None:
            raise HTTPException(409, "Start the arm's program first (step 8).")
        if m.clear and not m.anyway and not ctx.tasks.running:
            seen = ctx.sheet()
            if seen["state"] != "ok":
                raise HTTPException(409, seen.get("text") or "The wrist camera gives no picture, so the sheet can't be checked.")
        return go("calibrate", m, command)

    @app.post("/api/robot/pick")
    def pick(m: Move):
        ready_to_pick()

        def command():
            if ctx.setup.sim is not None:
                robot.sim_scene(ctx.executor, board_away=True)
            return robot.pick(m.what, ctx.choice == "small")
        return go("pick", m, command)

    @app.post("/api/robot/place")
    def place(m: Move):
        ready_to_pick()

        def command():
            if ctx.setup.sim is not None:
                robot.sim_scene(ctx.executor, board_away=True)
            return robot.place(m.what, m.into, m.height_mm, ctx.choice == "small")
        return go("place", m, command)

    @app.post("/api/robot/fold")
    def fold(m: Move):
        return go("fold", m, robot.fold)

    # 7. Gemma, running
    @app.get("/api/gemma/others")
    def gemma_others():
        return {"others": models.in_the_way(ctx.choice) if ctx.choice else []}

    @app.post("/api/gemma/start")
    def gemma_start(s: Start):
        if not ctx.choice or "models" not in store.passed:
            raise HTTPException(409, "Download the models first (step 2).")
        others = models.in_the_way(ctx.choice)
        if {o["pid"] for o in others} - set(s.stop):  # only what the user was shown is ended
            raise HTTPException(409, "Another program is running where Gemma should. Look at the button again: it now names it.")
        ctx.servers.start(ctx.choice, others)
        return ctx.state()

    @app.post("/api/gemma/stop")
    def gemma_stop():
        ctx.servers.stop()
        return ctx.state()

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page, print its address only")
    ap.add_argument("--sim", type=int, default=None, metavar="N", help="practise on a simulated new arm, number N; nothing real moves")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(f"Port {args.port} is in use: the setup page is probably open already, at {url}. To start it afresh, "
                             "press Ctrl-C in its window first, or give this one another port with --port.")
    if args.sim is None:
        ctx = App(Store())
    else:  # its own progress; the steps about the real arm's cables are passed for it
        ctx = App(Store(DEFAULT.with_name(f"setup-sim{args.sim}.json")), setup=robot.Setup(args.sim))
        ctx.store.answer(board_thickness_mm=SIM_BOARD_MM)
        for step in ("board", "connect", "motors", "camera"):
            ctx.store.passes(step, "Simulated")
    app = make_app(ctx, {f"127.0.0.1:{args.port}", f"localhost:{args.port}"})
    print(f"\n  gemma-bot setup: {url}\n  Leave this window open while you use the page. Ctrl-C stops it (and Gemma, if the page started it).\n")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
