#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
#
# Ported from LeRobot (huggingface/lerobot, fork jrklab/lerobot@548f2ec)
# lerobot/teleoperators/keyboard/teleop_keyboard.py (KeyboardTeleop: what leader_keyboard_client.py
# uses of it).

"""The operator's keyboard for leader_keyboard_client.py, read with pynput: the keys held down now.

LeRobot's KeyboardTeleop, behaving as it does (test_parity_leader_with_lerobot.py at fbb75e2, deleted with LeRobot):
- connect() starts a pynput listener; without pynput, or on Linux without DISPLAY, it starts none
  and is_connected stays False (the client then stops with its "needs a graphical session" error).
- get_action() is {char: None} for each character key held down (special keys are ignored).
- Releasing ESC stops the listener; get_action() and disconnect() then raise
  DeviceNotConnectedError, as LeRobot's do.

pynput is imported at connect(), not at import (LeRobot imports it with its module), so this module
imports without it (pip extra `operator` of gemma-bot-lekiwi); no calibration directory is made
(LeRobot's Teleoperator base made an empty teleoperators/keyboard/).
"""

from __future__ import annotations

import logging
import os
import sys
from queue import Queue

from gemma_bot.feetech.bus import check_if_already_connected, check_if_not_connected

logger = logging.getLogger(__name__)


def _import_pynput_keyboard():
    """pynput.keyboard, or None where it can't run (LeRobot's import guard)."""
    try:
        if ("DISPLAY" not in os.environ) and ("linux" in sys.platform):
            logger.info("No DISPLAY set. Skipping pynput import.")
            return None
        from pynput import keyboard

        return keyboard
    except Exception as e:  # noqa: BLE001 - as LeRobot's: any import failure means no keyboard
        logger.info(f"Could not import pynput: {e}")
        return None


class KeyboardListener:
    """The keys held down on this computer's keyboard."""

    def __init__(self, id: str | None = None):  # noqa: A002 - LeRobot's config field name
        self.id = id
        self.event_queue: Queue = Queue()
        self.current_pressed: dict = {}
        self.listener = None
        self._keyboard = None  # the pynput.keyboard module, once connected

    def __str__(self) -> str:
        return f"{self.id} {self.__class__.__name__}"

    @property
    def is_connected(self) -> bool:
        return (
            self._keyboard is not None
            and isinstance(self.listener, self._keyboard.Listener)
            and self.listener.is_alive()
        )

    @check_if_already_connected
    def connect(self) -> None:
        self._keyboard = _import_pynput_keyboard()
        if self._keyboard is not None:
            logger.info("pynput is available - enabling local keyboard listener.")
            self.listener = self._keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            self.listener.start()
        else:
            logger.info("pynput not available - skipping local keyboard listener.")
            self.listener = None

    def _on_press(self, key):
        if hasattr(key, "char"):
            self.event_queue.put((key.char, True))

    def _on_release(self, key):
        if hasattr(key, "char"):
            self.event_queue.put((key.char, False))
        if key == self._keyboard.Key.esc:
            logger.info("ESC pressed, disconnecting.")
            self.disconnect()

    def _drain_pressed_keys(self):
        while not self.event_queue.empty():
            key_char, is_pressed = self.event_queue.get_nowait()
            self.current_pressed[key_char] = is_pressed

    @check_if_not_connected
    def get_action(self) -> dict[str, None]:
        """{char: None} for each key held down (a dict, as LeRobot's; the client tests membership)."""
        self._drain_pressed_keys()
        action = {key for key, val in self.current_pressed.items() if val}
        return dict.fromkeys(action, None)

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.listener is not None:
            self.listener.stop()
