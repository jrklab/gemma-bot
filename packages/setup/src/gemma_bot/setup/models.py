"""Steps 2 and 7: Gemma 4's files fetched and checked, the model servers started and asked a question.

The files are the ones every robot run used (computer.md, section 5), each pinned to its repository's
commit and checked by its SHA-256 (the tested copies' own, equal to Hugging Face's, Jan 1 2027)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gemma_bot.brain import paths
from gemma_bot.brain.gemma import LlamaCpp, server_problem

FOLDER = Path(os.environ.get("GEMMA_BOT_MODELS", Path.home() / "models" / "gguf"))  # start_models.sh's
HUB = "https://huggingface.co"
CHUNK = 1 << 20
TRIES = 6  # in a row without a byte; any progress starts the count again
LOAD_S = 330  # start_models.sh gives each server 300 s


@dataclass(frozen=True)
class ModelFile:
    name: str
    repo: str
    commit: str
    there: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{HUB}/{self.repo}/resolve/{self.commit}/{self.there}"


_26B = ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841")
LARGE = (
    ModelFile("gemma-4-26B_gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", *_26B, "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
              16947541728, "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"),
    ModelFile("gemma-4-26B_mmproj-F16.gguf", *_26B, "mmproj-F16.gguf",
              1193058784, "418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f"),
)
SMALL = (
    ModelFile("gemma-4-E2B_gemma-4-E2B-it-Q4_K_M.gguf", "unsloth/gemma-4-E2B-it-GGUF",
              "0314792d7f1f7e229411f620751375812bb9faf2", "gemma-4-E2B-it-Q4_K_M.gguf",
              3106738272, "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"),
    ModelFile("gemma-4-E2B_mmproj-F16.gguf", "unsloth/gemma-4-E2B-it-qat-GGUF",
              "66a399f68ddd113b06dff02fca9523e55465d11d", "mmproj-F16.gguf",
              985654080, "13c8966d1635d02e6727f27402880614906fa291850c07feda18dbcddf2291b6"),
)


def files(choice: str) -> tuple[ModelFile, ...]:
    """The small model's first: with both chosen, something works soonest."""
    return SMALL if choice == "small" else SMALL + LARGE


class DownloadError(Exception):
    """What went wrong, in words for the page."""


class Stopped(Exception):  # noqa: N818 - not an error: the user's Pause
    pass


def missing_bytes(choice: str, folder: Path = FOLDER) -> int:
    """How much is still to download."""
    left = 0
    for f in files(choice):
        part = folder / (f.name + ".part")
        if not (folder / f.name).exists():
            left += f.size - min(f.size, part.stat().st_size if part.exists() else 0)
    return left


def _sha256(path: Path, stop: threading.Event) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(16 * CHUNK):
            if stop.is_set():
                raise Stopped
            h.update(block)
    return h.hexdigest()


def fetch(f: ModelFile, folder: Path, progress, stop: threading.Event, wait=time.sleep) -> None:
    """One file, resumed from its .part, in place under its name only once its SHA-256 matches.
    progress(bytes so far, "download" | "check")."""
    dest, part = folder / f.name, folder / (f.name + ".part")
    if dest.exists():
        progress(f.size, "check")
        if dest.stat().st_size == f.size and _sha256(dest, stop) == f.sha256:
            return
        raise DownloadError(f"{dest} is there already, but it isn't the file gemma-bot was tested with (or its "
                            "download never finished). Move it out of that folder, then press Download again.")
    folder.mkdir(parents=True, exist_ok=True)
    idle = 0
    while (have := part.stat().st_size if part.exists() else 0) < f.size:
        if stop.is_set():
            raise Stopped
        try:
            req = urllib.request.Request(f.url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=30) as r, open(part, "ab" if r.status == 206 else "wb") as out:
                have = have if r.status == 206 else 0
                while block := r.read(CHUNK):
                    out.write(block)
                    have, idle = have + len(block), 0
                    progress(have, "download")
                    if stop.is_set():
                        raise Stopped
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise DownloadError(f"Hugging Face refused the download (HTTP {e.code}): {f.url}") from None
            idle += 1
        except OSError:
            idle += 1
        else:
            idle += 1  # ended early or nothing came: counted until bytes come again
        if idle >= TRIES:
            raise DownloadError("The download keeps stopping. Check the internet connection, then press Download: "
                                "it carries on where it stopped.")
        if idle > 1:
            wait(2**idle)
    progress(f.size, "check")
    if part.stat().st_size != f.size or _sha256(part, stop) != f.sha256:
        part.unlink()
        raise DownloadError(f"{f.name} arrived damaged and was removed. Press Download to fetch it again.")
    part.rename(dest)


class Download:
    """The files fetched in the background, one after another."""

    def __init__(self, on_done, folder: Path = FOLDER):
        self.folder, self.on_done = folder, on_done
        self.stop_asked = threading.Event()
        self.thread: threading.Thread | None = None
        self.status: dict = {"state": "idle"}

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, choice: str) -> None:
        if self.running:
            return
        self.stop_asked.clear()
        self.status = {"state": "running"}
        self.thread = threading.Thread(target=self._run, args=(choice,), daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_asked.set()

    def _run(self, choice: str) -> None:
        todo = files(choice)
        total, before = sum(f.size for f in todo), 0
        seen: deque = deque(maxlen=400)  # (time, bytes): the speed over the last chunks
        try:
            for i, f in enumerate(todo, 1):
                def progress(have: int, what: str, f=f, i=i, before=before) -> None:
                    now = time.monotonic()
                    if what == "download":
                        seen.append((now, before + have))
                    else:
                        seen.clear()
                    dt = seen[-1][0] - seen[0][0] if len(seen) > 1 else 0
                    rate = (seen[-1][1] - seen[0][1]) / dt if dt > 0.5 else None
                    self.status = {"state": "running", "what": what, "file": f.name, "number": i, "of": len(todo),
                                   "done": before + have, "total": total, "per_s": rate}
                fetch(f, self.folder, progress, self.stop_asked)
                before += f.size
            self.status = {"state": "done", "done": total, "total": total}
            self.on_done(choice)
        except Stopped:
            self.status = {**self.status, "state": "paused"}
        except (DownloadError, OSError) as e:
            self.status = {**self.status, "state": "failed", "error": str(e)}


# start_models.sh's ports, and the name (--alias) each of its servers gives itself
ALIAS = {"http://127.0.0.1:8081": "gemma4-26b", "http://127.0.0.1:8082": "gemma4-e2b"}
URLS = {"both": tuple(ALIAS), "small": ("http://127.0.0.1:8082",)}


def served(url: str) -> str | None:
    """The name of the model a server has, None when nothing answers there."""
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=2) as r:
            return str(json.load(r)["data"][0]["id"])
    except urllib.error.HTTPError:
        return None  # a server still loading its model
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def _listeners(port: int) -> list[tuple[int, str]]:
    """(pid, command) of this user's programs that listen on a port."""
    if not shutil.which("lsof"):
        return []
    out = subprocess.run(["lsof", "-nP", "-a", "-u", str(os.getuid()), f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpc"],
                         capture_output=True, text=True, timeout=10).stdout
    found, pid = [], 0
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("c"):
            found.append((pid, line[1:]))
    return found


def in_the_way(choice: str) -> list[dict]:
    """The programs on the ports Gemma needs that aren't Gemma: {"pid", "name", "port"}. Another healthy
    model there would be taken for Gemma by start_models.sh (on the owner's Mac, Jan 1 2027: qwen3-4b on
    :8081 and hy-mt2-1.8b on :8082, neither of which sees)."""
    found = []
    for url in URLS[choice]:
        name, port = served(url), int(url.rsplit(":", 1)[1])
        if name != ALIAS[url]:
            found += [{"pid": pid, "name": name or command, "port": port} for pid, command in _listeners(port)]
    return found


def stop_others(others: list[dict], wait_s: float = 15.0) -> str | None:
    """Ends these programs, politely only (SIGTERM). What's wrong when one is still there after."""
    for o in others:
        try:
            os.kill(o["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass  # gone already
        except PermissionError:
            return f"{o['name']} (port {o['port']}) belongs to another user, so this page can't stop it."
    end = time.monotonic() + wait_s
    while left := [(o, pid) for o in others for pid, _ in _listeners(o["port"])]:
        if time.monotonic() > end:
            o, pid = left[0]
            return (f"{o['name']} (port {o['port']}) didn't stop. Close it where it was started, then try again." if pid == o["pid"] else
                    f"{o['name']} stopped, but something started again on port {o['port']}. Close the app that runs it, then try again.")
        time.sleep(0.2)
    return None


def ask_colour(url: str) -> tuple[str, float]:
    """A red square shown to the model, its colour asked: the picture's path through the vision
    projector, which a text question would leave untested. (the answer, seconds)"""
    img = np.full((480, 640, 3), 255, np.uint8)
    cv2.rectangle(img, (200, 120), (440, 360), (0, 0, 220), -1)
    a = LlamaCpp(url).generate("What colour is the square? Answer with one word.",
                               [cv2.imencode(".jpg", img)[1].tobytes()], max_tokens=8)
    return a.text.strip(), a.ms / 1000


class Servers:
    """tools/start_models.sh, run and watched. Servers that were already up are used, and left
    running: only what this page started is stopped by it."""

    def __init__(self, on_ready, script: Path = paths.ROOT / "tools" / "start_models.sh",
                 log: Path = paths.RUNS / "models" / "setup-page.log"):
        self.on_ready, self.script, self.log = on_ready, script, log
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.status: dict = {"state": "idle"}

    def up(self, choice: str) -> bool:
        return not any(server_problem(u, timeout=1.0) for u in URLS[choice])

    def start(self, choice: str, stop: list[dict] = ()) -> None:
        """stop: the programs the user agreed to end first (in_the_way's)."""
        if self.thread is not None and self.thread.is_alive():
            return
        self.status = {"state": "starting"}
        self.thread = threading.Thread(target=self._run, args=(choice, list(stop)), daemon=True)
        self.thread.start()

    def _run(self, choice: str, stop: list[dict]) -> None:
        try:
            if stop and (problem := stop_others(stop)):
                self.status = {"state": "failed", "error": problem}
                return
            if other := in_the_way(choice):
                self.status = {"state": "failed", "error": "Another program is running where Gemma should: "
                               + ", ".join(f"{o['name']} (port {o['port']})" for o in other) + "."}
                return
            if not self.up(choice):
                self.stop()
                self.status = {"state": "starting"}
                self.log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log, "w") as out:
                    self.proc = subprocess.Popen([str(self.script), *(["--small"] if choice == "small" else [])],
                                                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                                 start_new_session=True)
                end = time.monotonic() + LOAD_S
                while not self.up(choice):
                    if self.proc.poll() is not None or time.monotonic() > end:
                        tail = self.log.read_text()[-800:].strip()
                        self.stop()
                        self.status = {"state": "failed", "error": "Gemma didn't start.", "log": tail}
                        return
                    time.sleep(1)
            self.status = {"state": "asking"}
            answers = [ask_colour(u) for u in URLS[choice]]
            if all("red" in text.lower() for text, _ in answers):
                self.status = {"state": "ready", "seconds": [round(s, 1) for _, s in answers], "ours": self.ours}
                self.on_ready(choice, answers)
            else:
                self.status = {"state": "failed", "error": "Gemma is running, but it didn't recognise a red square: it "
                               f"said {' and '.join(repr(t) for t, _ in answers)}."}
        except Exception as e:  # noqa: BLE001 - whatever it is, the page says so
            self.status = {"state": "failed", "error": f"{type(e).__name__}: {e}"}

    @property
    def ours(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        """Ends what start() started (the script's own trap stops both servers), nothing else."""
        if self.ours:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)  # its own session: the script and its servers
        self.proc = None
        self.status = {"state": "idle"}
