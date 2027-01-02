# The computer that runs the brain

The brain, both vision models and voice run on one computer. For the SO-101 desk arm, that
computer also runs the arm's executor over USB. For LeKiwi, the executor runs on the robot's
Raspberry Pi instead ([lekiwi.md](lekiwi.md)).

Every robot needs this page first. Then set up the robot you have: [so101_desk.md](so101_desk.md)
or [lekiwi.md](lekiwi.md). The two are independent; you need only one.

> **Tested:** macOS on Apple Silicon, everything. Ubuntu 24.04 (Nov 28, an HP laptop: Ryzen 7
> 4700U, 16 GB, no NVIDIA GPU, so E2B on the CPU with `--small`): sections 2-7 and 9 as written
> below, the desk arm's picks, and spoken tasks on the desk arm with [`voice-brain`](../../packages/brain/src/gemma_bot/brain/voice_brain.py)
> ([so101_desk.md](so101_desk.md)).

> **For the SO-101 desk arm there is a setup page** that does sections 2-6 by clicking. It installs
> what is missing, then opens in your browser:
> ```bash
> /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/jrklab/gemma-bot/main/install.sh)"
> ```
> In a checkout, `./install.sh` does the same, and `uv run gemma-bot-setup` opens the page again. It
> checks the computer, downloads Gemma, and checks the arm's motors and camera (none of which moves the
> arm), then calibrates the arm, picks a brick and puts one in a bowl. Each of those moves waits for its own
> click, and STOP (or Esc) ends it. To practise first, on a simulated new arm:
> `uv run gemma-bot-setup --sim 1`.

## 1. What you need

| | macOS (tested) | Ubuntu 24.04 (tested with `--small`: the sim, desk-arm picks, voice) |
|---|---|---|
| Machine | Apple Silicon (M1 or later) | an NVIDIA GPU, or the CPU alone (tested: much slower, see [section 9](#9-check-the-whole-chain-in-simulation)) |
| Memory, both models (default) | **32 GB** or more | **~26 GB** of GPU memory for the two models |
| Memory, small option (`--small`, E2B only) | **16 GB** (untested) | **~6 GB** of GPU memory, or **16 GB** of RAM on the CPU (tested) |
| Free disk | ~23 GB for both models, ~4 GB for E2B only | the same |
| For voice | a microphone and a speaker (an Anker PowerConf speakerphone is picked automatically if it's plugged in) | macOS, or Ubuntu's desktop (see [step 7](#7-voice-optional)) |

How much memory the models take, measured on a 32 GB Mac with the servers in [section 6](#6-start-the-two-model-servers)
running (Nov 28; the weights, the image projector, and the server's own working memory):

| Model server | Weights | Projector | Working memory | Total |
|---|---|---|---|---|
| [Gemma 4](https://ai.google.dev/gemma) 26B-A4B (main) | 16.9 GB | 1.2 GB | 2.2 GB | **~20 GB** |
| Gemma 4 E2B (fast) | 3.1 GB | 1.0 GB | 1.2 GB | **~5.3 GB** |

Both together take **~26 GB**, so the default needs a 32 GB Mac with large apps closed. The
brain, the executor and the voice tools add well under 1 GB. If your computer has less memory,
use the small option ([section 6.1](#61-the-small-option-e2b-only)): E2B alone, ~5.3 GB.

## 2. Base tools

**macOS**
```bash
xcode-select --install                                   # compilers and git
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv: Python and the project's packages
```

**Ubuntu**
```bash
sudo apt update && sudo apt install -y git curl build-essential cmake libportaudio2
curl -LsSf https://astral.sh/uv/install.sh | sh          # into ~/.local/bin: open a new terminal after it
```

## 3. The repository and its Python environment

```bash
mkdir -p ~/Work && cd ~/Work
git clone https://github.com/jrklab/gemma-bot.git gemma-bot
cd gemma-bot
uv sync --all-packages --extra voice --extra demos   # Python 3.12, every package, voice and the demo tools
uv run pytest -q -p no:cacheprovider   # no robot or model needed. All should pass
```

The tests take ~3 min on an M-series Mac and ~8 min on a laptop CPU (Ryzen 7 4700U).

`--extra voice` adds `sounddevice` (the microphone), `--extra demos` the tools that read a
recorded demo. Don't use `--all-extras` on macOS: it includes the PiPER's [`real` extra](../../embodiments/piper/pyproject.toml), whose
RealSense package ([`pyrealsense2`](https://github.com/realsenseai/librealsense)) has no macOS build, and the install stops.

## 4. llama.cpp, the model server

**macOS:** `brew install llama.cpp` (tested with 0.7.0).

**Ubuntu:** build it [from source](https://github.com/ggml-org/llama.cpp) (~5 min on a laptop CPU). With an NVIDIA GPU, add
`-DGGML_CUDA=ON` to the first `cmake` (it needs the NVIDIA driver and CUDA toolkit first); without
one it runs on the CPU (tested). No sudo: the link goes in `~/.local/bin`, which uv's installer put
on your PATH.
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release            # NVIDIA: add -DGGML_CUDA=ON
cmake --build build --config Release -j "$(nproc)" --target llama-server
mkdir -p ~/.local/bin && ln -sf ~/llama.cpp/build/bin/llama-server ~/.local/bin/llama-server
llama-server --version
```

## 5. The Gemma 4 models

The brain uses two of them:
- **[Gemma 4](https://ai.google.dev/gemma) 26B-A4B** (main): plans the task, finds objects it hasn't seen yet, and picks the
  right one among similar objects.
- **Gemma 4 E2B** (fast): the repeated looks while the arm closes in. Its boxes are checked
  against the colour the main model's box showed.

With the small option (section 6.1) you need only the two E2B files.

Each needs its GGUF file and its vision projector (`mmproj`). Put them in `~/models/gguf`
under these names, which the commands below use:

| File here | Hugging Face repo | File there | Size |
|---|---|---|---|
| `gemma-4-26B_gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | 16.9 GB |
| `gemma-4-26B_mmproj-F16.gguf` | `unsloth/gemma-4-26B-A4B-it-GGUF` | `mmproj-F16.gguf` | 1.2 GB |
| `gemma-4-E2B_gemma-4-E2B-it-Q4_K_M.gguf` | [`unsloth/gemma-4-E2B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) | `gemma-4-E2B-it-Q4_K_M.gguf` | 3.1 GB |
| `gemma-4-E2B_mmproj-F16.gguf` | [`unsloth/gemma-4-E2B-it-qat-GGUF`](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF) | `mmproj-F16.gguf` | 1.0 GB |

These are the files the robots were tested with, downloaded Oct 25-26, 2026. The E2B
projector comes from the QAT repo. It works with the non-QAT E2B model, and that's the pair
used in every run.

```bash
mkdir -p ~/models/gguf && cd ~/models/gguf
get() { curl -fL -C - -o "$3" "https://huggingface.co/$1/resolve/main/$2"; }   # resumes if cut off
get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_M.gguf gemma-4-26B_gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
get unsloth/gemma-4-26B-A4B-it-GGUF mmproj-F16.gguf                   gemma-4-26B_mmproj-F16.gguf
get unsloth/gemma-4-E2B-it-GGUF     gemma-4-E2B-it-Q4_K_M.gguf        gemma-4-E2B_gemma-4-E2B-it-Q4_K_M.gguf
get unsloth/gemma-4-E2B-it-qat-GGUF mmproj-F16.gguf                   gemma-4-E2B_mmproj-F16.gguf
ls -la ~/models/gguf    # sizes as in the table
```
If a download asks you to log in, accept the model's licence on its Hugging Face page, then
add `-H "Authorization: Bearer <your HF token>"` to the `curl` line.

## 6. Start the two model servers

The brain needs these running **every session**, before any brain command; the robot guides'
"Start a session" step begins with them. One command starts both, waits until they're ready,
and keeps them running until Ctrl-C, which stops them and frees their memory:
```bash
cd ~/Work/gemma-bot
tools/start_models.sh            # 26B-A4B on :8081 and E2B on :8082; wait for "models ready"
tools/start_models.sh --small    # E2B alone (section 6.1)
```
Each server's output goes to `runs/models/<alias>.log`. If a server isn't running, or is still
loading its model, the brain's commands (`plan-brain`, `voice-brain`, `run-skills`,
`teach_grasp`) stop with `Model server not ready` before they touch the robot.

**By hand,** the same two servers [`tools/start_models.sh`](../../tools/start_models.sh) starts. Run each in its own terminal and
leave both running:

```bash
llama-server -m ~/models/gguf/gemma-4-26B_gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mmproj ~/models/gguf/gemma-4-26B_mmproj-F16.gguf --alias gemma4-26b --port 8081 \
  -ngl 99 --jinja -np 1 -c 4096 --swa-full --cache-ram 0 --image-min-tokens 70 --image-max-tokens 70

llama-server -m ~/models/gguf/gemma-4-E2B_gemma-4-E2B-it-Q4_K_M.gguf \
  --mmproj ~/models/gguf/gemma-4-E2B_mmproj-F16.gguf --alias gemma4-e2b --port 8082 \
  -ngl 99 --jinja -np 1 -c 4096 --swa-full --cache-ram 0 --image-min-tokens 70 --image-max-tokens 70
```

Check both are up. Each should print `{"status":"ok"}`:
```bash
curl -s http://127.0.0.1:8081/health; echo; curl -s http://127.0.0.1:8082/health; echo
```
Stop each with Ctrl-C in its terminal when you're done; that frees its memory.

### 6.1 The small option: E2B only

Start only the second server (E2B, port 8082; `tools/start_models.sh --small`), and add `--small` to [`plan-brain`](../../packages/brain/src/gemma_bot/brain/plan_brain.py),
[`voice-brain`](../../packages/brain/src/gemma_bot/brain/voice_brain.py) and [`run-skills`](../../packages/brain/src/gemma_bot/brain/run_skills.py). Every model role (the plan, the first sighting of each object,
the choice among similar objects, and the repeat looks) then goes to E2B:
```bash
GEMMA_BOT_ROBOT=so101_sim uv run plan-brain --small "put the dark green brick in the grey paper bowl" \
  --height "grey paper bowl=0.025"
```

It takes ~5.3 GB instead of ~26 GB, and it does less well. In the simulations, same scenes
and seeds (Nov 28):

| Test | Both models | `--small` |
|---|---|---|
| Desk arm: brick into the bowl, 30 trials ([`tools/sim_trials.py`](../../tools/sim_trials.py)) | 28 of 30 | **21 of 30** |
| Desk arm: picks of 6 objects, 5 each ([`tools/sim_pick_shapes.py`](../../tools/sim_pick_shapes.py)) | 28 of 30 | **25 of 30** |
| LeKiwi: ball into the box and brick into the bowl, 10 trials ([`tools/sim_lekiwi_trials.py`](../../tools/sim_lekiwi_trials.py)) | 7 of 10 | **2 of 10** |

**Use it on the desk arm only.** There, the brain still knew every time it had failed (its
verdict matched the sim's truth in 30 of 30), so a miss is reported, not claimed as done. Most of
the bowl misses were places off the bowl (6) and reaches refused at the wrist's joint limit (3).

**On LeKiwi it can't be trusted.** It reported success for 5 of its 8 failures. LeKiwi checks a
place with the front camera: asked for the brick or the ball when it was out of sight, E2B boxed
the bowl or the box itself, and that counted as the object sitting in it. With both models, 1 of
the 3 failures was reported as success (a ball released when the box's marker was lost, out of
the camera's view). Runs: `runs/20261128T081739-sim-lekiwi-trials` (both) and
`runs/20261128T081742-sim-lekiwi-trials` (`--small`).

**Plans from spoken or typed tasks** (Nov 29): the same 15 tasks given to each model with
one wrist frame, a green and a yellow brick (`runs/20261128T224352-voice/001_plan_wrist.jpg`),
plans only, nothing moved. Speech to text is the same whisper model either way; only the
plan changes. E2B planned the plain tasks as well as the 26B: pick ("pick", "grab", "pick …
and hold it"), put down ("drop the brick you hold", "put it down", "place it on the table"),
place next to, and the Chinese pick and put-down. Its known limits:
- **"On" another object becomes "in":** "put the green brick on the yellow brick" planned
  `place "green brick" in "yellow brick"`, which the robot then tries. The 26B refuses it
  (the robot can't stack). Say "next to" with `--small`.
- **A pick of what it already holds:** holding the green brick, "pick the green brick" planned
  `pick`, refused before anything moves. "Put the brick you hold next to the yellow brick"
  began with a `pick` too; the task loop drops a leading pick of the held object, so that task
  still runs.
- **Loose names:** "next to the green one" kept "green one" as the object's name, which the
  finding step then has to match.

It plans in about 0.2-0.4 s against 0.45-0.9 s for the 26B. With `--small`, E2B also finds
and checks objects, where most of the simulation's drop above comes from.

On a real robot, `--small` has run the desk arm from Ubuntu: picks (10 of 12) and spoken tasks
with `voice-brain` ([so101_desk.md](so101_desk.md)); not placing, and never LeKiwi. Use it to get started on a
smaller computer; use both models for real work.

## 7. Voice (optional)

[`voice-brain`](../../packages/brain/src/gemma_bot/brain/voice_brain.py) hears you with [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and answers with the macOS `say` command, or
`spd-say` on Ubuntu.

**macOS**
```bash
brew install whisper-cpp                       # provides whisper-cli (tested with 1.9.5)
mkdir -p ~/models/whisper
curl -L -o ~/models/whisper/ggml-small.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
```
The first time you run `voice-brain`, macOS asks to let Terminal use the microphone. Allow it.
Run voice from Terminal: other apps, including Claude Code's own sessions, may not get the
microphone.

**Ubuntu** (no sudo; ~1 min to build on a laptop CPU):
```bash
git clone --depth 1 https://github.com/ggml-org/whisper.cpp ~/whisper.cpp && cd ~/whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j "$(nproc)" --target whisper-cli
ln -sf ~/whisper.cpp/build/bin/whisper-cli ~/.local/bin/whisper-cli
mkdir -p ~/models/whisper
curl -L -o ~/models/whisper/ggml-small.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
```
- **Speech out** is `spd-say` (speech-dispatcher), part of Ubuntu's desktop. Without it:
  `sudo apt install speech-dispatcher`. Check with `spd-say "hello"`, and **unmute the
  speaker**: on the HP laptop it was muted, and nothing was heard.
- **The microphone** is the default input (Settings → Sound). A laptop's own microphone
  worked; its hum (a constant offset) is ignored.
- On the Ryzen laptop's CPU, whisper takes about 3 s for a 3 s sentence (~0.3 s on an M-series
  Mac).

## 8. Device access on Ubuntu

To reach the servo board without `sudo`, add yourself to the serial group (`dialout`), then log
out and back in. The user logged in at the desktop can use the cameras without the `video`
group; add `video` too on a machine nobody is logged in to ([so101_desk.md](so101_desk.md),
step 2):
```bash
sudo usermod -aG dialout $USER
ls /dev/ttyACM* /dev/ttyUSB*          # the servo board
ls /dev/serial/by-id/                 # a name for it that stays the same across replugs
```

## 9. Check the whole chain in simulation

Before touching a robot, with the model servers running (section 6), run a simulated desk arm
with a brick and a bowl:
```bash
uv run so101-sim-server                                                   # terminal 1: http://127.0.0.1:8001
GEMMA_BOT_ROBOT=so101_sim uv run run-skills pick "dark green brick" --no-drive   # terminal 2
```
The pick leaves the brick in the jaws. Stop the sim (Ctrl-C in terminal 1) and start it again,
so the brick is back on the table, then:
```bash
GEMMA_BOT_ROBOT=so101_sim uv run plan-brain "put the dark green brick in the grey paper bowl" \
  --height "grey paper bowl=0.025"
```
Add `--small` to both if you run E2B alone. If these end in `ok=True` and `SUCCESS`, the computer
is ready. The logs and frames are in `runs/<time>-skills-pick/` and `runs/<time>-plan/`. With
`--small`, a `NOT DONE` now and then is expected (about 1 in 3 for this task, section 6.1); run it
again.

On Ubuntu without a screen (over SSH), the sim renders offscreen with EGL by itself. On the
Ryzen 7 4700U laptop with E2B on the CPU, the pick took 67 s and the bowl task 146 s (`SUCCESS`;
an earlier try ended `NOT DONE` after 6 min, a place refused at the wrist's limit). On an M-series
Mac with both models the bowl task takes about a minute.

On a computer with no GPU at all (CI), the sim draws in software, which is slow with shadows: a
camera frame took about 610 ms on 2 cores, so `GEMMA_BOT_SIM_SHADOWS=0` turns them off (about
120 ms), with `MUJOCO_GL=osmesa`. The [CI workflow](../../.github/workflows/checks.yml) sets both.
