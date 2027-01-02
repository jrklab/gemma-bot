"""What the user has answered and which steps have passed, kept between visits in
~/.config/gemma-bot/setup.json (GEMMA_BOT_SETUP_FILE names another)."""

from __future__ import annotations

import datetime
import json
import os
import threading
from pathlib import Path

DEFAULT = Path.home() / ".config" / "gemma-bot" / "setup.json"


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or Path(os.environ.get("GEMMA_BOT_SETUP_FILE", DEFAULT))
        self._lock = threading.Lock()
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        self.answers: dict = dict(data.get("answers") or {})
        self.passed: dict = dict(data.get("passed") or {})

    def answer(self, **values) -> None:
        with self._lock:
            self.answers.update(values)
            self._save()

    def passes(self, step: str, summary: str) -> None:
        with self._lock:
            self.passed[step] = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "summary": summary}
            self._save()

    def unpass(self, *steps: str) -> None:
        with self._lock:
            for s in steps:
                self.passed.pop(s, None)
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"answers": self.answers, "passed": self.passed}, indent=2) + "\n")
        tmp.replace(self.path)  # whole or not at all: a stop half-way loses nothing
