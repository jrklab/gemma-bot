"""voice_brain.py without a microphone: the fixed answers, the plan read back, an utterance cut
from the microphone's blocks by loudness."""

import queue

import numpy as np
import pytest

from gemma_bot.brain import voice_brain as vb
from gemma_bot.brain.common.planner import Step, parse_plan


@pytest.mark.parametrize(
    ("heard", "options", "want"),
    [
        ("Goal.", ["go", "cancel"], "go"),  # whisper's "Go." on the owner's recording, Nov 11
        ("Go!", ["go", "cancel"], "go"),
        ("Start!", ["go", "cancel"], "go"),
        ("Cancel.", ["go", "cancel"], "cancel"),
        ("开始。", ["go", "cancel"], "go"),
        ("取消", ["go", "cancel"], "cancel"),
        ("Pick the tennis ball and put it in the box.", ["go", "cancel"], None),  # a sentence
        ("Go watch tonight.", ["go", "cancel"], None),  # Gemma E2B's "Go."
        ("Hello", ["go", "cancel"], None),
        ("", ["go", "cancel"], None),
        ("Stop!", ["stop"], "stop"),
        ("停。", ["stop"], "stop"),
        ("Going.", ["stop"], None),  # the robot's own "Going." heard back
        ("Got the red brick.", ["stop"], None),
    ],
)
def test_a_short_answer_is_the_nearest_allowed_word(heard, options, want):
    assert vb.nearest(heard, options) == want


def test_the_plan_is_read_back_as_a_sentence():
    steps = parse_plan(
        'pick "tennis ball"\nplace "tennis ball" in "box"\npick "red brick"\nplace "red brick" in "bowl"\ndone'
    )
    assert (
        vb.plan_words(steps)
        == "pick the tennis ball, put it in the box, then pick the red brick, put it in the bowl"
    )


def _mic(blocks):
    m = vb.Mic.__new__(vb.Mic)
    m.blocks, m.noise = queue.Queue(), 50.0
    m.drain = lambda: None  # the blocks below are what is "heard" from now on
    for b in blocks:
        m.blocks.put(b)
    return m


def _sound(n, amplitude, offset=0):
    """A block of sound: `amplitude` either side of the microphone's `offset`."""
    return (offset + amplitude * (-1) ** np.arange(n)).astype(np.int16)


def test_an_utterance_runs_from_the_first_loud_block_to_a_second_of_quiet():
    n = int(vb.RATE * vb.BLOCK_S)
    quiet, loud = _sound(n, 20), _sound(n, 3000)
    gap = int(vb.QUIET_S / vb.BLOCK_S) + 1
    m = _mic([quiet] * 10 + [loud] * 20 + [quiet] * 5 + [loud] * 5 + [quiet] * gap + [loud] * 3)
    got = m.utterance()
    # both bursts (the short pause inside it), then the quiet that ended it; not the later burst
    assert len(got) == n * (20 + 5 + 5 + gap)


def test_nothing_said_in_time_is_none():
    n = int(vb.RATE * vb.BLOCK_S)
    m = _mic([_sound(n, 20)] * 10)
    assert m.utterance(wait_s=0.0) is None


def test_a_microphones_offset_is_not_sound():
    # HP-15z's built-in microphone, Nov 28: mean 2423, the room 13 about it
    n = int(vb.RATE * vb.BLOCK_S)
    m = _mic([_sound(n, 13, offset=2423)] * 10)
    assert m.utterance(wait_s=0.0) is None


@pytest.mark.parametrize(
    ("heard", "metres"),
    [
        ("2.5 centimetres.", 0.025),
        ("About 3 cm.", 0.03),
        ("2.5", 0.025),  # centimetres when no unit is said, as the question asks
        ("25 millimeters", 0.025),
        ("9 centimeters tall", 0.09),
        ("Two and a half centimetres.", 0.025),
        ("two point five", 0.025),
        ("Twenty five millimetres.", 0.025),
        ("2 and a half", 0.025),
        ("两厘米半", 0.025),
        ("二点五厘米。", 0.025),
        ("两个半厘米", 0.025),
        ("十二厘米", 0.12),
        ("25毫米", 0.025),
        ("Three inches.", 0.0762),
        ("2,5 cm", 0.025),  # a decimal comma
        ("25 metres", None),  # outside HEIGHT_RANGE_M: asked again
        ("I don't know.", None),
        ("", None),
    ],
)
def test_a_spoken_height_is_read_in_metres(heard, metres):
    got = vb.parse_height(heard)
    assert got == (None if metres is None else pytest.approx(metres)), heard


class _Desk:
    """A robot described without a base (the desk arm)."""

    def __init__(self, base):
        from gemma_bot import protocol

        self.description = protocol.Description.from_dict(
            {"protocol": 1, "embodiment": "x", "joint_units": "deg", "arm_model": "so101_new_calib",
             "joints": [], "max_joint_speed_dps": 60, "heartbeat_timeout_s": 1.5,
             "gripper": {"name": "arm_gripper", "min_deg": 0, "max_deg": 100},
             "cameras": [{"role": "wrist", "mount": "arm"}],
             **({"base": {"kind": "omni", "max_speed_mps": 0.2, "max_turn_dps": 60, "max_move_m": 1.0,
                         "max_turn_deg": 180, "pos_tol_m": 0.01, "turn_tol_deg": 2}} if base else {})})


def test_the_desk_arm_asks_for_each_unknown_container_height_once():
    steps = parse_plan(
        'pick "pink block"\nplace "pink block" in "grey paper bowl"\npick "cream block"\n'
        'place "cream block" in "grey paper bowl"\npick "red block"\nplace "red block" next_to "white cup"\n'
        'pick "green block"\nplace "green block" in "white cup"\ndone'
    )
    desk = _Desk(base=False)
    assert vb.needed_heights(steps, {}, desk) == ["grey paper bowl", "white cup"]
    assert vb.needed_heights(steps, {"white cup": 0.09}, desk) == ["grey paper bowl"]
    assert vb.needed_heights(steps, {}, _Desk(base=True)) == []  # a base: it measures its own


def test_the_height_question_is_asked_again_then_given_up(monkeypatch):
    said, answers = [], iter(["Hmm.", "two and a half centimetres"])

    class Voice:
        def say(self, text, wait=False):
            said.append(text)

    class Mic:
        def utterance(self, wait_s):
            return np.zeros(10, np.int16)

    monkeypatch.setattr(vb, "transcribe", lambda audio, lang: next(answers))
    assert vb.ask_height(Voice(), Mic(), "auto", "grey paper bowl") == pytest.approx(0.025)
    assert said == ["How tall is the grey paper bowl? Say it in centimetres.",
                    "I didn't get a height. How tall is the grey paper bowl, in centimetres?"]
    answers = iter(["no idea", "pass"])
    assert vb.ask_height(Voice(), Mic(), "auto", "grey paper bowl") is None


def test_sounds_that_arent_speech_are_nothing_heard():
    # whisper's marks, planned as tasks before (Nov 21: "[BLANK_AUDIO]" became a pick and a place)
    for out in ("[BLANK_AUDIO]", " [Pause]\n", "(music)", "[ Silence ] (wind)", "", " . "):
        assert vb.spoken_text(out, "", "auto") == "", out
    assert vb.spoken_text(" pick the red brick\n", "", "en") == "pick the red brick"
    assert vb.spoken_text("把红色的积木捡起来", "", "auto") == "把红色的积木捡起来"


def test_a_language_nobody_speaks_to_it_is_nothing_heard():
    ja = "whisper_full_with_state: auto-detected language: ja (p = 0.61)"
    assert vb.spoken_text("わー、一個と一個と", ja, "auto") == ""
    en = "whisper_full_with_state: auto-detected language: en (p = 0.95)"
    assert vb.spoken_text("pick the red brick", en, "auto") == "pick the red brick"
    assert vb.spoken_text("pick the red brick", ja, "en") == "pick the red brick"  # a set language is trusted


def test_a_put_down_is_read_back():
    assert vb.plan_words([Step("put_down", "red brick")]) == "put the red brick down"
    assert vb.plan_words([Step("pick", "red brick"), Step("put_down", "red brick")]) == "pick the red brick, put it down"
