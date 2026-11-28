# Setup 1: the computer that runs the brain

The brain, both vision models and voice run on one computer. For the SO-101 desk arm, that
computer also runs the arm's executor over USB. For LeKiwi, the executor runs on the robot's
Raspberry Pi instead ([lekiwi.md](lekiwi.md)).

When you've finished this page, go on to [so101_desk.md](so101_desk.md) or [lekiwi.md](lekiwi.md).

> **Tested:** macOS on Apple Silicon. **Untested:** Ubuntu. Its steps below are the usual ones for
> each tool, but no robot run has been made from Ubuntu yet. Tell us what you had to change.

## 1. What you need

| | macOS (tested) | Ubuntu 22.04 / 24.04 (untested) |
|---|---|---|
| Machine | Apple Silicon (M1 or later) | an NVIDIA GPU (or enough RAM to run on the CPU, much slower) |
| Memory, both models (default) | **32 GB** or more | **~26 GB** of GPU memory for the two models |
| Memory, small option (`--small`, E2B only) | **16 GB** (untested) | **~6 GB** of GPU memory |
| Free disk | ~23 GB for both models, ~4 GB for E2B only | the same |
| For voice | a microphone and a speaker (an Anker PowerConf speakerphone is picked automatically if it's plugged in) | voice needs macOS for now (see step 7) |

How much memory the models take, measured on a 32 GB Mac with the servers in section 6
running (Nov 28; the weights, the image projector, and the server's own working memory):

| Model server | Weights | Projector | Working memory | Total |
|---|---|---|---|---|
| Gemma 4 26B-A4B (main) | 16.9 GB | 1.2 GB | 2.2 GB | **~20 GB** |
| Gemma 4 E2B (fast) | 3.1 GB | 1.0 GB | 1.2 GB | **~5.3 GB** |

Both together take **~26 GB**, so the default needs a 32 GB Mac with large apps closed. The
brain, the executor and the voice tools add well under 1 GB. If your computer has less memory,
use the small option (section 6.1): E2B alone, ~5.3 GB.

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
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 3. The repository and its Python environment

```bash
mkdir -p ~/Work && cd ~/Work
git clone <this repository's URL> gemma-bot
cd gemma-bot
uv sync --all-packages --all-extras    # Python 3.12, every package, and the extras (voice, demos)
uv run pytest -q -p no:cacheprovider   # ~3 min; no robot or model needed. All should pass
```

`--all-extras` adds `sounddevice` (needed by voice) and the demo tools. Install it on the
computer that runs the brain.

## 4. llama.cpp, the model server

**macOS:** `brew install llama.cpp` (tested with 0.7.0).

**Ubuntu (NVIDIA):** build it with CUDA. This needs the NVIDIA driver and CUDA toolkit installed first.
```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j
sudo ln -s ~/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
```

## 5. The Gemma 4 models

The brain uses two of them:
- **Gemma 4 26B-A4B** (main): plans the task, finds objects it hasn't seen yet, and picks the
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

Run each in its own terminal and leave both running:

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

### 6.1 The small option: E2B only

Start only the second server (E2B, port 8082), and add `--small` to `plan-brain`,
`voice-brain` and `run-skills`. Every model role (the plan, the first sighting of each object,
the choice among similar objects, and the repeat looks) then goes to E2B:
```bash
GEMMA_BOT_ROBOT=so101_sim uv run plan-brain --small "put the dark green brick in the grey paper bowl" \
  --height "grey paper bowl=0.025"
```

It takes ~5.3 GB instead of ~26 GB, and it does less well. In the simulations, same scenes
and seeds (Nov 28):

| Test | Both models | `--small` |
|---|---|---|
| Desk arm: brick into the bowl, 30 trials (`tools/sim_trials.py`) | 28 of 30 | **21 of 30** |
| Desk arm: picks of 6 objects, 5 each (`tools/sim_pick_shapes.py`) | 28 of 30 | **25 of 30** |
| LeKiwi: ball into the box and brick into the bowl, 10 trials (`tools/sim_lekiwi_trials.py`) | 7 of 10 | **2 of 10** |

**Use it on the desk arm only.** There, the brain still knew every time it had failed (its
verdict matched the sim's truth in 30 of 30), so a miss is reported, not claimed as done. Most of
the bowl misses were places off the bowl (6) and reaches refused at the wrist's joint limit (3).

**On LeKiwi it can't be trusted.** It reported success for 5 of its 8 failures. LeKiwi checks a
place with the front camera: asked for the brick or the ball when it was out of sight, E2B boxed
the bowl or the box itself, and that counted as the object sitting in it. With both models, 1 of
the 3 failures was reported as success (a ball released when the box's marker was lost, out of
the camera's view). Runs: `runs/20261128T081739-sim-lekiwi-trials` (both) and
`runs/20261128T081742-sim-lekiwi-trials` (`--small`).

`--small` has not been tried on a real robot. Use it to get started on a smaller computer; use
both models for real work.

## 7. Voice (optional)

`voice-brain` hears you with whisper.cpp and answers with the macOS `say` command.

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

**Ubuntu:** not supported yet. Speech out uses macOS's `say`, and there's no Linux fallback.
Use `plan-brain` (typed tasks) instead.

## 8. Device access on Ubuntu (untested)

To reach the servo board and cameras without `sudo`, add yourself to the serial and video
groups, then log out and back in:
```bash
sudo usermod -aG dialout,video $USER
ls /dev/ttyACM* /dev/ttyUSB*          # the servo board
ls /dev/serial/by-id/                 # a name for it that stays the same across replugs
```

## 9. Check the whole chain in simulation

Before touching a robot, run a simulated desk arm with a brick and a bowl:
```bash
uv run so101-sim-server                                                   # terminal 1: http://127.0.0.1:8001
GEMMA_BOT_ROBOT=so101_sim uv run run-skills pick "dark green brick" --no-drive   # terminal 2
GEMMA_BOT_ROBOT=so101_sim uv run plan-brain "put the dark green brick in the grey paper bowl" \
  --height "grey paper bowl=0.025"
```
If these end in `ok=True` and `SUCCESS`, the computer is ready. The logs and frames are in
`runs/<time>-skills-pick/` and `runs/<time>-plan/`.
