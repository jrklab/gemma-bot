#!/usr/bin/env python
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

"""Talk to the brain: say a task, hear the plan, say "go", hear how it goes; "stop" halts it.

    cd ~/Work/gemma-bot && uv run voice-brain

Run it in Terminal, which may use the microphone (Claude's sessions can't). Press Enter, then
speak: listening ends after a second of quiet. The plan is read back; answer "go" or "cancel"
(no Enter needed). On the desk arm, which can't measure a container's height, a plan that puts
something in a container whose height it wasn't given (--height) asks for it first: answer in
centimetres ("two and a half", "2.5 centimetres", "两厘米半"); it is kept for the session's later
tasks. During the task, say "stop" at any time: the robot halts as with Ctrl-C. The
gamepad's RB and the web page's STOP stay the emergency stops: speech takes a second or two.

Speech to text: whisper.cpp (whisper-cli, the small model: on the owner's voice through the Anker
PowerConf it got every task command exactly in ~0.3 s, Nov 11; Gemma E2B 4 of 9). The words go to
the planner as a typed goal does (plan_brain.py, which works as before without any of this).
Speech out: macOS `say` on the PowerConf, or `spd-say` on Linux (Voice). Answers with fixed
choices (go/cancel, stop) take the nearest allowed word: whisper heard "Go." as "Goal." on the same recordings.
"""

from __future__ import annotations

import _thread
import argparse
import contextlib
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

from gemma_bot.brain import body, paths
from gemma_bot.brain.arm import Arm
from gemma_bot.brain.client import OperatorTookOverError, Robot, RobotError
from gemma_bot.brain.gemma import LlamaCpp, require_servers
from gemma_bot.brain.geometry import Geometry
from gemma_bot.brain.plan_brain import FAST_URL, HEIGHT_HELP, PLANNER_URL, SMALL_HELP, given_heights
from gemma_bot.brain.planner import Step
from gemma_bot.brain.primitives import Skills
from gemma_bot.brain.runlog import Log, run_dir
from gemma_bot.brain.task_loop import PlanBrain

RATE = 16000  # whisper's rate, and the PowerConf's own
BLOCK_S = 0.03  # the voice-activity check's step
QUIET_S = 1.0  # an utterance ends after this much quiet once speech began
MAX_UTTERANCE_S = 15.0
SPEECH_OVER_NOISE = 3.0  # a block is speech when this much louder than the room's noise
MIN_SPEECH_RMS = 300.0  # and at least this loud (int16), so a silent room doesn't count its hiss
ANSWER_WAIT_S = 8.0  # how long a go/cancel answer is waited for
HEIGHT_TRIES = 2  # a container's height asked this many times before the task is cancelled
# A spoken container height is believed within these (m): the desk arm's containers, a paper bowl
# 2.5 cm, a cup ~9 cm (Nov 17); a misheard number (2.5 heard as 25 m) is asked again instead.
HEIGHT_RANGE_M = (0.005, 0.30)
WHISPER_MODEL = Path.home() / "models" / "whisper" / "ggml-small.bin"
LEAD_IN_MS = 300  # silence said before each sentence, while the speaker fades in
DEVICE_NAME = "PowerConf"  # the Anker speakerphone, microphone and speaker; else the defaults

logger = logging.getLogger(__name__)


# --- hearing ---


class Mic:
    """The microphone, always open: utterances cut from it by loudness against the room's noise."""

    def __init__(self, device: int | None):
        import sounddevice as sd  # only where there's a microphone (not in the tests)

        self.blocks: queue.Queue = queue.Queue()
        self.noise = MIN_SPEECH_RMS / SPEECH_OVER_NOISE
        self.stream = sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            device=device,
            blocksize=int(RATE * BLOCK_S),
            callback=lambda data, frames, t, status: self.blocks.put(data[:, 0].copy()),
        )
        self.stream.start()

    def drain(self) -> None:
        while not self.blocks.empty():
            self.blocks.get()

    def utterance(
        self, wait_s: float | None = None, stop: threading.Event | None = None
    ) -> np.ndarray | None:
        """The next thing said: from its first loud block to QUIET_S of quiet after it. None if
        nothing was said within wait_s (None: no limit) or `stop` was set."""
        self.drain()
        start = time.monotonic()
        got: list[np.ndarray] = []
        quiet = 0.0
        while True:
            if stop is not None and stop.is_set():
                return None
            try:
                b = self.blocks.get(timeout=0.2)
            except queue.Empty:
                continue
            # Loudness about the block's mean: a microphone's DC offset isn't sound (HP-15z's
            # built-in digital microphone, Nov 28: mean 2423, the room 13 about it; raw, every
            # block read "loud" and each utterance ran to MAX_UTTERANCE_S).
            rms = float(np.std(b.astype(np.float64)))
            loud = rms > max(MIN_SPEECH_RMS, SPEECH_OVER_NOISE * self.noise)
            if not got:
                if loud:
                    got.append(b)
                else:  # the room's noise, followed slowly
                    self.noise = 0.95 * self.noise + 0.05 * rms
                    if wait_s is not None and time.monotonic() - start > wait_s:
                        return None
                continue
            got.append(b)
            quiet = 0.0 if loud else quiet + BLOCK_S
            if quiet >= QUIET_S or len(got) * BLOCK_S >= MAX_UTTERANCE_S:
                return np.concatenate(got)


def transcribe(audio: np.ndarray, lang: str) -> str:
    """whisper.cpp's text of 16 kHz int16 audio, as spoken_text: "" for no speech."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        with wave.open(f.name, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(audio.tobytes())
        p = subprocess.run(  # without -np: its log (stderr) names the language it detected
            ["whisper-cli", "-m", str(WHISPER_MODEL), "-f", f.name, "-l", lang, "-nt"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    return spoken_text(p.stdout, p.stderr, lang)


# What whisper writes for sounds that aren't speech: "[BLANK_AUDIO]", "[Pause]", "(music)".
NOT_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)")
# The languages spoken to it (--lang auto): the fixed answers' (ANSWERS)
SPOKEN = ("en", "zh")


def spoken_text(out: str, log: str, lang: str) -> str:
    """The words in whisper's output, "" when there are none to plan from: only its marks for
    sounds that aren't speech, or (lang auto) a language nobody speaks to it. Both were planned
    as tasks before (Nov 21): "[BLANK_AUDIO]" became pick the pink block and place it in the
    bowl, and a mutter heard as Japanese ("わー、一個と一個と") a pick, a pick and a place."""
    text = " ".join(line.strip() for line in out.splitlines() if line.strip())
    if not re.search(r"[A-Za-z0-9一-鿿]", NOT_SPEECH.sub("", text)):
        return ""
    found = re.search(r"auto-detected language: (\w+)", log)
    if lang == "auto" and found and found.group(1) not in SPOKEN:
        return ""
    return text


def _edits(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


# The fixed answers, each with the words that say it. Transcribed in the language spoken, not
# translated: whisper's translation turned 积木 into "film" and "ink" (Nov 11, the owner's recordings).
ANSWERS = {"go": ("go", "start", "开始"), "cancel": ("cancel", "取消"), "stop": ("stop", "停")}


def nearest(text: str, options: list[str]) -> str | None:
    """Which of `options` (ANSWERS' keys) a short answer was: the nearest of their words by
    letters, if clearly nearer than the other options' and no further from it than the word's own
    length; None for anything else (a sentence, an unclear word). "Goal" is 2 letters from "go",
    5 from "cancel"."""
    said = re.sub(r"[^a-z一-鿿 ]", "", text.lower()).strip()
    if not said or len(said.split()) > 2:
        return None
    best = {o: min((_edits(said, w), len(w)) for w in ANSWERS[o]) for o in options}
    ranked = sorted((d, o) for o, (d, _) in best.items())
    d, option = ranked[0]
    clear = len(ranked) == 1 or ranked[1][0] - d >= 2
    return option if clear and d <= best[option][1] else None


# A spoken number's words (whisper mostly writes digits, but not always) and units, to metres.
_EN_NUMBERS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}
_EN_NUMBERS.update({"thirty": 30, "forty": 40, "fifty": 50})
_ZH_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = [  # longest first: "millimetre" before "metre", 厘米 before 米
    (("millimet", "毫米", "mm"), 0.001),
    (("centimet", "厘米", "公分", "cm"), 0.01),
    (("inch", "英寸"), 0.0254),
    (("met", "米"), 1.0),
]


def _zh_number(s: str) -> float | None:
    """A Chinese numeral up to 99 with 点 (decimal point) or a trailing 半 (and a half): 两 2,
    十二 12, 二十五 25, 二点五 2.5, 两个半 2.5."""
    s = s.replace("个", "")
    half = s.endswith("半")
    s = s.removesuffix("半")
    whole, _, frac = s.partition("点")
    if "十" in whole:
        tens, _, ones = whole.partition("十")
        n = (_ZH_DIGITS.get(tens, 0) if tens else 1) * 10 + (_ZH_DIGITS.get(ones, 0) if ones else 0)
    elif whole and all(c in _ZH_DIGITS for c in whole):
        n = int("".join(str(_ZH_DIGITS[c]) for c in whole))
    elif not whole and half:
        n = 0
    else:
        return None
    if frac:
        if not all(c in _ZH_DIGITS for c in frac):
            return None
        n = float(f"{n}.{''.join(str(_ZH_DIGITS[c]) for c in frac)}")
    return n + (0.5 if half else 0.0)


def parse_height(text: str) -> float | None:
    """A spoken height in metres: "2.5 centimetres", "about 3 cm", "25 millimetres", "two and a
    half", "two point five", "两厘米半", "二点五厘米"; centimetres when no unit is said. None when
    no number is heard or it falls outside HEIGHT_RANGE_M."""
    t = text.lower().replace(",", ".")
    scale = next((f for words, f in _UNITS if any(w in t for w in words)), 0.01)
    value = None
    if m := re.search(r"\d+(?:\.\d+)?", t):
        value = float(m.group())
        if re.search(r"\d\s*(and a half|半)", t):
            value += 0.5
    elif m := re.search(r"[零一二两三四五六七八九十点个半]+", t):
        value = _zh_number(m.group())
        if value is not None and "半" not in m.group() and "半" in t[m.end():]:
            value += 0.5  # 两厘米半: the half after the unit
    else:
        words = re.findall(r"[a-z]+", t)
        nums = [i for i, w in enumerate(words) if w in _EN_NUMBERS]
        if nums:
            i = nums[0]
            value = float(_EN_NUMBERS[words[i]])
            if i + 1 < len(words) and words[i + 1] in _EN_NUMBERS and _EN_NUMBERS[words[i]] >= 20:
                value += _EN_NUMBERS[words[i + 1]]  # twenty five
            if "point" in words[i:]:
                j = words.index("point", i)
                if j + 1 < len(words) and words[j + 1] in _EN_NUMBERS:
                    value += _EN_NUMBERS[words[j + 1]] / 10
            if "half" in words[i:]:
                value += 0.5
        elif "half" in words:
            value = 0.5
    if value is None:
        return None
    metres = value * scale
    return metres if HEIGHT_RANGE_M[0] <= metres <= HEIGHT_RANGE_M[1] else None


def needed_heights(steps: list[Step], heights: dict[str, float], robot) -> list[str]:
    """The containers whose height the plan needs and nobody has given: without a base (the desk
    arm) a place-in holds the object over the rim at a known height (chains.place_in_by_arm), and
    its wrist camera alone can't measure one. A robot with a base measures its own."""
    if body.has_base(robot):
        return []
    out: list[str] = []
    for s in steps:
        if s.verb != "pick" and s.rel == "in" and s.target and s.target not in heights and s.target not in out:
            out.append(s.target)
    return out


def _cm(metres: float) -> str:
    return f"{round(metres * 100, 1):g} centimetres"


# --- speaking ---


class Voice:
    """Speech out, one sentence after another: macOS `say`, on the speakerphone when it's there;
    elsewhere speech-dispatcher's `spd-say` (on Ubuntu's desktop by default, espeak-ng behind
    it; HP-15z, Nov 28) on the default output, PipeWire's choice."""

    def __init__(self):
        self.mac = sys.platform == "darwin"
        self.device = None
        if self.mac:
            devices = subprocess.run(["say", "-a", "?"], capture_output=True, text=True).stdout
            self.device = next((ln.split(None, 1)[0] for ln in devices.splitlines() if DEVICE_NAME in ln), None)
        elif shutil.which("spd-say") is None:
            raise SystemExit("voice-brain: no speech output: install speech-dispatcher "
                             "(sudo apt install speech-dispatcher), or use plan-brain")
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            text = self.q.get()
            if self.mac:
                # A moment of silence first: the speakerphone fades in when a sentence opens its
                # stream, and the first word came out low (owner, Nov 11).
                subprocess.run(
                    ["say"] + (["-a", self.device] if self.device else []) + [f"[[slnc {LEAD_IN_MS}]] {text}"]
                )
            else:
                subprocess.run(["spd-say", "--wait", text])
            self.q.task_done()

    def say(self, text: str, wait: bool = False) -> None:
        print(f"  robot: {text}")
        self.q.put(text)
        if wait:
            self.q.join()


def plan_words(steps: list[Step]) -> str:
    """The plan as a sentence: "pick the tennis ball, put it in the box, then ..."."""
    rel = {"in": "in", "on": "on", "next_to": "next to"}
    parts = []
    for s in steps:
        if s.verb == "pick":
            parts.append(f"pick the {s.obj}")
        elif s.verb == "put_down":
            parts.append("put it down" if parts else f"put the {s.obj} down")
        else:
            parts.append(f"put it {rel.get(s.rel, s.rel)} the {s.target}")
    pairs = [", ".join(parts[i : i + 2]) for i in range(0, len(parts), 2)]
    return ", then ".join(pairs)


class SpokenLog(Log):
    """The run log, and how the task goes, said as it happens."""

    def __init__(self, out: Path, voice: Voice):
        super().__init__(out)
        self.voice = voice

    def ev(self, kind: str, **kw) -> None:
        super().ev(kind, **kw)
        if kind == "step_result":
            verb, rest = kw["step"].split(" ", 1)
            names = re.findall(r'"([^"]+)"', rest)
            if kw.get("ok"):
                if verb == "pick":
                    self.voice.say(f"Got the {names[0]}.")
                elif verb == "put_down":
                    self.voice.say(f"The {names[0]} is down.")
                else:
                    self.voice.say(f"The {names[0]} is {'next to' if 'next_to' in rest else 'in'} the {names[-1]}.")
            else:
                self.voice.say(f"Couldn't {verb.replace('_', ' ')} the {names[0]}. Trying again.")
        elif kind == "turn_to_remembered":
            self.voice.say(f"Turning to the {kw['obj']}.")


# --- the task ---


def ask_height(voice: Voice, mic: Mic, lang: str, container: str) -> float | None:
    """The container's height asked aloud and the answer heard (parse_height), up to HEIGHT_TRIES
    times; None when no believable number is heard."""
    question = f"How tall is the {container}? Say it in centimetres."
    for _ in range(HEIGHT_TRIES):
        voice.say(question, wait=True)
        audio = mic.utterance(wait_s=ANSWER_WAIT_S)
        heard = transcribe(audio, lang) if audio is not None else ""
        metres = parse_height(heard)
        print(f"  you: {heard!r} -> {metres if metres is None else _cm(metres)}")
        if metres is not None:
            return metres
        question = f"I didn't get a height. How tall is the {container}, in centimetres?"
    return None


def run_task(robot: Robot, args, voice: Voice, mic: Mic, goal: str) -> None:
    out = run_dir(paths.RUNS, "voice")
    log = SpokenLog(out, voice)
    log.ev("heard", text=goal)
    with robot:
        arm = Arm(robot)
        sk = Skills(
            robot,
            arm,
            Geometry.load(),
            log,
            main=LlamaCpp(args.vision_url),
            fast=LlamaCpp(args.fast_url, "gemma4-e2b"),
        )
        given_heights(sk, args.height)
        sk.heights.update(args.heights_said)  # told earlier this session
        pb = PlanBrain(sk, args.planner, log, robot)
        voice.say("Planning.")
        steps, why = pb.prepare(goal)
        if steps is None:
            voice.say(f"I can't do that. {why}")
            return
        for container in needed_heights(steps, sk.heights, robot):
            metres = ask_height(voice, mic, args.lang, container)
            if metres is None:
                log.ev("answer", height_for=container, metres=None)
                voice.say(f"I can't put anything in the {container} without its height. Cancelled.")
                pb.fold()
                return
            sk.heights[container] = args.heights_said[container] = metres
            log.ev("object_height", obj=container, height_m=round(metres, 4), by="the owner (spoken)")
            voice.say(f"The {container}: {_cm(metres)}.")
        voice.say(f"The plan: {plan_words(steps)}. Say go, or cancel.", wait=True)
        answer = None
        audio = mic.utterance(wait_s=ANSWER_WAIT_S)
        if audio is not None:
            heard = transcribe(audio, args.lang)
            answer = nearest(heard, ["go", "cancel"])
            print(f"  you: {heard!r} -> {answer}")
        log.ev("answer", answer=answer)
        if answer != "go":
            voice.say("Cancelled." if answer == "cancel" else "I didn't hear go. Cancelled.")
            pb.fold()
            return
        voice.say("Going.")
        stopped = threading.Event()
        done = threading.Event()

        def listen_for_stop() -> None:
            while not done.is_set():
                audio = mic.utterance(stop=done)
                if audio is None:
                    return
                heard = transcribe(audio, args.lang)
                if nearest(heard, ["stop"]) == "stop":
                    print(f"  you: {heard!r} -> stop")
                    stopped.set()
                    with contextlib.suppress(RobotError, OSError):
                        robot.stop()
                    if not done.is_set():  # the task still running: end it as Ctrl-C would
                        _thread.interrupt_main()
                    return

        listener = threading.Thread(target=listen_for_stop, daemon=True)
        listener.start()
        t0 = time.monotonic()
        ok, summary = False, ""
        try:
            ok, summary = pb.run(goal, steps=steps)
        except KeyboardInterrupt:
            summary = "stopped"
        except OperatorTookOverError as e:
            summary = f"stopped: {e}"
        except OSError as e:
            summary = f"robot unreachable ({e})"
        finally:
            done.set()
        log.ev("result", success=ok, summary=summary)
        if stopped.is_set():
            voice.say("Stopped.")
            return
        if "stopped" in summary or "unreachable" in summary:
            voice.say(f"Stopped: {summary}.")
            return
        try:
            why = pb.fold()
            if not why and ok:
                why = pb.park()
        except (OSError, RobotError) as e:
            why = str(e)
        took = time.monotonic() - t0
        if ok:
            voice.say(
                f"Done, in {int(took // 60)} minutes {int(took % 60)} seconds."
                if took >= 60
                else f"Done, in {int(took)} seconds."
            )
        else:
            voice.say(f"I couldn't finish. {summary}")
        if why:
            voice.say(f"The arm or base stayed where it was: {why}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="LeKiwi web service URL (default: the first that answers)")
    ap.add_argument("--planner-url", default=PLANNER_URL)
    ap.add_argument("--vision-url", default=PLANNER_URL)
    ap.add_argument("--fast-url", default=FAST_URL)
    ap.add_argument("--small", action="store_true", help=SMALL_HELP)
    ap.add_argument("--height", action="append", default=[], metavar="OBJECT=M", help=HEIGHT_HELP)
    ap.add_argument(
        "--lang", default="auto", help="whisper's language: auto (English or Chinese, as spoken), en, zh"
    )
    args = ap.parse_args()
    args.heights_said = {}  # container heights told aloud, kept for the session's later tasks
    logging.basicConfig(level=logging.WARNING)
    if not WHISPER_MODEL.exists():
        sys.exit(f"no whisper model at {WHISPER_MODEL}")
    import sounddevice as sd

    from gemma_bot.brain.planner import Planner

    if args.small:
        args.planner_url = args.vision_url = args.fast_url
    require_servers(args.planner_url, args.vision_url, args.fast_url)
    args.planner = Planner(LlamaCpp(args.planner_url, "gemma4-e2b" if args.small else "gemma4-26b"))
    device = next(
        (
            i
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0 and DEVICE_NAME in d["name"]
        ),
        None,
    )
    mic, voice = Mic(device), Voice()
    print(f"microphone: {sd.query_devices(device if device is not None else sd.default.device[0])['name']}")
    if sys.platform == "darwin":  # no idle sleep mid-task, as plan_brain
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    robot = Robot(args.robot)
    voice.say("Ready.")
    while True:
        try:
            if input("\nEnter, then say a task (q Enter quits): ").strip().lower() == "q":
                return 0
        except (EOFError, KeyboardInterrupt):
            return 0
        print("  listening...")
        audio = mic.utterance(wait_s=ANSWER_WAIT_S)
        if audio is None:
            voice.say("I didn't hear anything.")
            continue
        goal = transcribe(audio, args.lang)
        print(f"  you: {goal!r}")
        if not goal:
            voice.say("I didn't catch that.")
            continue
        try:
            run_task(robot, args, voice, mic, goal)
        except (RobotError, OSError) as e:
            voice.say(f"Robot error: {e}")


if __name__ == "__main__":
    sys.exit(main())
