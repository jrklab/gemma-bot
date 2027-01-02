"""Steps 4 and 5: the servo board's USB port, and the six motors. Only pings and reads: nothing here
writes to a motor, so nothing moves and no torque changes."""

from __future__ import annotations

import contextlib
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from serial.tools import list_ports

from gemma_bot.feetech import FeetechBus, Motor, MotorNormMode

# id -> (the name the executor gives it, what the page calls it)
JOINTS = {
    1: ("arm_shoulder_pan", "Base (turns left and right)"),
    2: ("arm_shoulder_lift", "Shoulder"),
    3: ("arm_elbow_flex", "Elbow"),
    4: ("arm_wrist_flex", "Wrist (up and down)"),
    5: ("arm_wrist_roll", "Wrist (twist)"),
    6: ("arm_gripper", "Gripper"),
}
TICKS = 4096
TURN_DEG = 15.0  # a joint turned by hand this far counts as moved
STILL_DEG = 8.0  # ...and the one asked for, when another turned, moved less than this
# The servo comes in a 7.4 V and a 12 V version. Both say model 777; what differs is the voltage limit
# stored in each (Max_Voltage_Limit, 0.1 V): 80 on all six of our 7.4 V arm's (read Jan 1 2027), 140 on
# a 12 V SO-101 (github.com/Javgilavi/liminal, ws4/single_arm). It can be rewritten, so a value near
# neither is left unnamed.
VERSION_LIMITS = {"7.4": (70, 95), "12": (120, 150)}
# What the supply may read, in volts. 7.4: so101_desk.md, 7.4-9 V, read a little low under the cable.
# 12: a 12 V supply give or take a volt, under the 14 V limit.
SUPPLY_V = {"7.4": (7.0, 9.0), "12": (11.0, 13.0)}
IDLE_S = 6.0  # the page reads about once a second: this long without it and the port is let go
EXECUTOR = ("127.0.0.1", 8000)


class ArmError(Exception):
    """What's wrong, in words for the page."""


def _stable(device: str, by_id: Path = Path("/dev/serial/by-id")) -> str:
    """Linux's /dev/serial/by-id name for it: the same across replugs. macOS has none."""
    if by_id.is_dir():
        for link in sorted(by_id.iterdir()):
            if os.path.realpath(link) == os.path.realpath(device):
                return str(link)
    return device


def ports() -> list[dict]:
    """The USB serial ports there are."""
    found = []
    for p in list_ports.comports():
        if p.vid is None:  # not USB: Bluetooth, the debug console
            continue
        found.append({"device": _stable(p.device), "about": p.product or p.description or "USB serial device",
                      "allowed": os.access(p.device, os.R_OK | os.W_OK)})
    return sorted(found, key=lambda p: p["device"])


def executor_running() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(EXECUTOR) == 0


def _others_on(port: str) -> list[str]:
    """Programs that have the port open, this one left out: macOS lets two open it at once, and
    their bytes would mix on the bus."""
    if not shutil.which("lsof"):
        return []
    out = subprocess.run(["lsof", "-Fpc", "--", os.path.realpath(port)], capture_output=True, text=True, timeout=10).stdout
    names, pid = [], None
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("c") and pid != os.getpid():
            names.append(line[1:])
    return names


def refuse_if_busy(port: str) -> None:
    if executor_running():
        raise ArmError("The robot's own program is running (port 8000) and is using the arm. With the arm folded, press "
                       "\"Motors off\" in the step \"Start the arm\", or Ctrl-C in that program's own window, then try again.")
    if others := _others_on(port):
        raise ArmError(f"Another program is using the arm's USB port: {', '.join(others)}. Close it, then try again.")


def _bus(port: str) -> FeetechBus:
    return FeetechBus(port, {name: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, (name, _) in JOINTS.items()})


def _turned(a: int, b: int) -> float:
    """How far apart two readings are, the short way round, in degrees."""
    d = abs(a - b) % TICKS
    return min(d, TICKS - d) * 360.0 / TICKS


class Motors:
    """The six motors watched while the page asks, and each joint turned by hand in order: that the
    motor at each joint has that joint's ID, which the calibration, moving the arm by itself, relies on."""

    def __init__(self, on_pass, make_bus=_bus, clock=time.monotonic):
        self.on_pass, self.make_bus, self.clock = on_pass, make_bus, clock
        self.lock = threading.RLock()
        self.bus: FeetechBus | None = None
        self.reset()

    def reset(self) -> None:
        self.moved: list[int] = []
        self.start_at: dict[int, int] = {}
        self.wrong: str | None = None
        self.asked_at = self.clock()
        self.passed = False

    def open(self, port: str) -> None:
        with self.lock:
            self.close()
            refuse_if_busy(port)
            self.reset()
            bus = self.make_bus(port)
            try:
                bus.connect(handshake=False)
            except ConnectionError:
                raise ArmError("The arm's USB port couldn't be opened. Is it still plugged in? If it is, unplug it, plug "
                               "it in again and choose it in the step before.") from None
            self.bus = bus
            threading.Thread(target=self._let_go_when_idle, args=(bus,), daemon=True).start()

    def close(self) -> None:
        with self.lock:
            if self.bus is not None:
                bus, self.bus = self.bus, None
                with contextlib.suppress(Exception):  # unplugged: there's nothing left to close
                    bus.disconnect(disable_torque=False)  # True would write to the motors

    def _let_go_when_idle(self, bus) -> None:
        while True:
            time.sleep(1)
            with self.lock:
                if self.bus is not bus:
                    return
                if self.clock() - self.asked_at > IDLE_S:
                    self.close()
                    return

    def read(self) -> dict:
        with self.lock:
            if self.bus is None:
                raise ArmError("The motor check isn't running.")
            self.asked_at = self.clock()
            try:
                rows = [self._motor(i) for i in JOINTS]
                strangers = []
                if not all(r["found"] for r in rows):
                    strangers = sorted(set(self.bus.broadcast_ping() or {}) - set(JOINTS))
            except (OSError, TypeError) as e:  # pyserial's, when the cable is pulled mid-read
                self.close()
                raise ArmError("The arm's USB connection was lost. Plug it in again, then start the check again.") from e
            found = sum(r["found"] for r in rows)
            there = [r for r in rows if r["found"]]
            power = supply([r["limit"] for r in there], [r["volts"] for r in there]) if there else None
            danger = power["danger"] if power else None
            if not danger:
                self._turn(rows)
            out = {
                "motors": rows,
                "found": found,
                "danger": danger,
                "hint": None if danger else self._hint(rows, found, strangers, power),
                "turn": None if danger or found < len(JOINTS) or len(self.moved) == len(JOINTS) else self._next(),
                "wrong": self.wrong,
                "done": not danger and found == len(JOINTS) and len(self.moved) == len(JOINTS),
            }
            if out["done"] and not self.passed:
                self.passed = True
                self.on_pass(rows)
            return out

    def _motor(self, i: int) -> dict:
        name, label = JOINTS[i]
        row = {"id": i, "label": label, "found": False, "moved": i in self.moved}
        if self.bus.ping(name, num_retry=2) is None:
            return row
        try:
            r = {k: self.bus.read(reg, name, normalize=False, num_retry=2) for k, reg in
                 (("ticks", "Present_Position"), ("dv", "Present_Voltage"), ("temp", "Present_Temperature"),
                  ("torque", "Torque_Enable"), ("limit", "Max_Voltage_Limit"))}
        except (ConnectionError, RuntimeError):
            return row  # answered once, then not: shown as missing, the next read may find it
        return {**row, "found": True, "ticks": r["ticks"] % TICKS, "deg": round(r["ticks"] % TICKS * 360 / TICKS),
                "volts": r["dv"] / 10, "temp": r["temp"], "holding": bool(r["torque"]), "limit": r["limit"]}

    def _next(self) -> int:
        return next(i for i in JOINTS if i not in self.moved)

    def _turn(self, rows: list[dict]) -> None:
        now = {r["id"]: r["ticks"] for r in rows if r["found"]}
        if len(now) < len(JOINTS):  # from the start once they're all there
            self.start_at = {}
            return
        if not self.start_at:
            self.start_at = now
        if len(self.moved) == len(JOINTS):
            return
        ask = self._next()
        by = {i: _turned(t, self.start_at[i]) for i, t in now.items()}
        most = max(by, key=by.get)
        if most == ask and by[ask] >= TURN_DEG:
            self.moved.append(ask)
            rows[ask - 1]["moved"] = True
            self.start_at, self.wrong = now, None
        elif by[most] >= TURN_DEG and by[ask] < STILL_DEG:
            self.wrong = (f"Motor {most} turned, not motor {ask}. If you turned the {JOINTS[ask][1].split(' (')[0].lower()}, "
                          f"the motor there has ID {most} instead of {ask}: give the motors their right IDs before going "
                          "on. If you turned another joint, just try again.")
            self.start_at = now

    @staticmethod
    def _hint(rows: list[dict], found: int, strangers: list[int], power: dict | None) -> str | None:
        if found == 0:
            return NO_MOTOR
        if found < len(JOINTS):
            gone = [r["id"] for r in rows if not r["found"]]
            hint = f"Motor {', '.join(map(str, gone))} isn't answering. "
            if gone == list(range(gone[0], len(JOINTS) + 1)):
                hint += f"Every motor from {gone[0]} on is missing, so look first at the cable going into motor {gone[0]}."
            else:
                hint += "Check its cables, and that no two motors were given the same ID."
            if strangers:
                hint += f" A motor with ID {', '.join(map(str, strangers))} answered: it may be the missing one, with the wrong ID."
            return hint
        if any(r["holding"] for r in rows):
            return "The motors are holding still, so the joints won't turn by hand. Support the arm, switch its power off and on, then start again."
        return power["warn"]


def version(limits: list[int]) -> str | None:
    """Which servo version these voltage limits say, None when they say neither or don't agree."""
    found = {next((v for v, (lo, hi) in VERSION_LIMITS.items() if lo <= x <= hi), None) for x in limits}
    return found.pop() if len(found) == 1 else None


def supply(limits: list[int], volts: list[float]) -> dict:
    """The arm's version, and whether its supply suits it: {"version", "danger", "warn"}. Danger is a
    supply that can burn the motors; a weak one only makes the arm weak."""
    v, low, high = version(limits), min(volts), max(volts)
    out = {"version": v, "volts": low, "danger": None, "warn": None}
    kinds = {version([x]) for x in limits}
    if high > SUPPLY_V["7.4"][1] and "7.4" in kinds:
        out["danger"] = (f"Unplug the arm's power now. It has 7.4 V motors, and they are getting {high:.1f} V, which can burn them. "
                         "Use a 7.4 V supply.")
    elif {"7.4", "12"} <= kinds:
        out["danger"] = ("This arm mixes 7.4 V and 12 V motors, and no supply suits both. Unplug its power and check the labels "
                         "on the motors.")
    elif v == "12" and high > SUPPLY_V["12"][1]:
        out["danger"] = f"Unplug the arm's power now. Its 12 V motors are getting {high:.1f} V. Use a 12 V supply."
    elif v is None:
        out["warn"] = (f"The motors don't say whether they are the 7.4 V or the 12 V version. They are getting {low:.1f} V: check that "
                       "this matches the label on the motors.")
    elif low < SUPPLY_V[v][0]:
        out["warn"] = (f"This arm has {v} V motors, but they are getting only {low:.1f} V. Use a {v} V supply: below that the arm is "
                       "weak and misses its picks.")
    return out


NO_MOTOR = ("No motor answers. Is the arm's power supply plugged in and switched on? USB alone doesn't power the "
            "motors. If it is, check the cable from the servo board to the first motor, and that you chose the "
            "right USB port.")


def identify(port: str, make_bus=_bus) -> dict:
    """Which version of the arm is on this port and whether its supply suits it, read from the
    motors that answer."""
    refuse_if_busy(port)
    bus = make_bus(port)
    limits, volts = [], []
    try:
        bus.connect(handshake=False)
        for name, _ in JOINTS.values():
            if bus.ping(name, num_retry=2) is None:
                continue
            with contextlib.suppress(ConnectionError, RuntimeError):  # the motor check says which one is failing
                pair = [bus.read(reg, name, normalize=False, num_retry=2) for reg in ("Max_Voltage_Limit", "Present_Voltage")]
                limits.append(pair[0])
                volts.append(pair[1] / 10)
    except (OSError, TypeError):  # ConnectionError among them; TypeError is pyserial's, unplugged mid-read
        raise ArmError("The arm's USB port couldn't be read. Unplug it, plug it in again, and choose it again.") from None
    finally:
        with contextlib.suppress(Exception):
            bus.disconnect(disable_torque=False)  # True would write to the motors
    if not limits:
        raise ArmError(NO_MOTOR)
    return supply(limits, volts)


def access_hint(port: str) -> str | None:
    if os.access(port, os.R_OK | os.W_OK):
        return None
    if sys.platform.startswith("linux"):
        return "You don't have permission to use this port. In a terminal, run: sudo usermod -aG dialout $USER . Then log out and in again."
    return "This port can't be opened. Unplug it and plug it in again."
