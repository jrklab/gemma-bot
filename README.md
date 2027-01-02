# gemma-bot

Say a task in plain words, such as "put the red brick in the paper bowl", and a robot does it.
[Gemma 4](https://ai.google.dev/gemma) models running on a Mac plan the task and find the objects in the cameras. Code with
measured numbers runs each step and checks every move against a sensor.

The same brain drives several robots. Each robot has its own **executor** that moves its motors
and refuses anything unsafe. The brain and the executors talk only over an HTTP protocol
(`/v1`), so either side can run on another computer, and a simulated robot can stand in for a
real one.

| The desk arm: a brick into a bowl | LeKiwi: a brick into a bowl | LeKiwi: a tennis ball into a box |
|---|---|---|
| [![The desk arm putting a light green brick in a paper bowl](docs/setup/so101_desk_demo.jpg)](https://youtu.be/wsCvKKtQy0Y) | [![LeKiwi putting a red brick in a paper bowl](docs/setup/lekiwi_demo_brick.jpg)](https://youtu.be/6YS1kqHdCO8) | [![LeKiwi putting a tennis ball in a box](docs/setup/lekiwi_demo_ball.jpg)](https://youtu.be/KieGWsDwWtI) |

Typed tasks, in real time: the brain's output and the robot's cameras (Dec 1).

```
  "put the red brick in the bowl"
              │
   ┌──────────▼───────────┐   HTTP /v1    ┌──────────────────────────┐
   │ brain (the Mac)      │ ────────────▶ │ executor (one per robot) │
   │ plan → chains →      │ ◀──────────── │ safety checks, 30 Hz      │
   │ actions → primitives │ status, frames│ playback, cameras, motors │
   └──────────┬───────────┘               └──────────────────────────┘
              │ images
   Gemma 4 26B (:8081, plans, finds new objects)
   Gemma 4 E2B (:8082, fast repeat looks)        llama.cpp servers on the Mac
```

## Robots

| Robot | Executor | Runs on | Status |
|---|---|---|---|
| **[SO-101](https://github.com/TheRobotStudio/SO-ARM100) desk arm**: a fixed arm, wrist camera only | [`so101-desk-server`](embodiments/so101_desk/src/gemma_bot/so101_desk/server.py) | the Mac (USB) | in use: picks, places in a bowl or next to an object, puts down |
| **[LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)**: an SO-101 on an omni-wheel base | [`lekiwi-server`](embodiments/lekiwi/src/gemma_bot/lekiwi/server.py) | its Raspberry Pi (systemd) | in use: drives to, picks and places objects on the floor |
| **[AgileX PiPER](https://global.agilex.ai/products/piper)** with a [RealSense D405](https://www.realsenseai.com/) | [`piper-server`](embodiments/piper/src/gemma_bot/piper/server.py) | a Linux laptop | on hardware only read-only so far (`--read-only`: status, cameras); its motion is untested |
| **Simulated** desk arm, LeKiwi, PiPER ([MuJoCo](https://mujoco.org/)) | [`so101-sim-server`](embodiments/sim/src/gemma_bot/sim/server.py), [`lekiwi-sim-server`](embodiments/sim/src/gemma_bot/sim/server.py), [`piper-sim-server`](embodiments/sim/src/gemma_bot/sim/piper_server.py) | any computer | used to test brain changes on tens of seeded scenes before a robot run |

Only the SO-101 desk arm and LeKiwi are tested on hardware.

The brain picks the robot with `GEMMA_BOT_ROBOT` (`lekiwi` by default; `so101_desk`, `so101_sim`,
`lekiwi_sim`, `piper`, `piper_sim`). Each robot's values live in [`configs/<robot>/`](configs).

## Get a robot running

Step-by-step guides take a first-time user from a bare computer to a pick-and-place task, typed
or spoken. Set up the computer first, then the robot you have; the two robot guides are
independent.

- **[The computer](docs/setup/computer.md)** (macOS; Ubuntu tested with `--small`: the
  simulation, desk-arm picks, voice): [uv](https://docs.astral.sh/uv/), the repository, [llama.cpp](https://github.com/ggml-org/llama.cpp) and the Gemma 4 models,
  voice, and a check in simulation. Every robot needs it.
- Then either robot (or both):
  - **[The SO-101 desk arm](docs/setup/so101_desk.md):** parts, wiring, the executor,
    calibration, first moves, then typed and spoken tasks
    ([video](https://youtu.be/wsCvKKtQy0Y): a typed task, in real time).
  - **[LeKiwi](docs/setup/lekiwi.md):** the Raspberry Pi and its service, the link, the
    gamepad, calibration, first moves, then typed and spoken tasks (videos:
    [a red brick into a bowl](https://youtu.be/6YS1kqHdCO8), [a tennis ball into a box](https://youtu.be/KieGWsDwWtI)).

Each guide has a one-time setup (Part A) and what to do every session (Part B). Once set
up, a session is three steps:
1. **Start the model servers,** and leave them running: [`tools/start_models.sh`](tools/start_models.sh) (wait for
   `models ready`; Ctrl-C stops them and frees their memory).
2. **Start or connect the robot:** start the desk arm's executor, or power on LeKiwi and bring
   up its link.
3. **Give it a task:**
   ```bash
   GEMMA_BOT_ROBOT=so101_desk uv run plan-brain "put the red brick in the grey paper bowl" --height "grey paper bowl=0.025"
   uv run plan-brain "put the red block next to the green block"       # LeKiwi (the default robot)
   uv run voice-brain                                                  # say it instead (macOS, Ubuntu)
   ```

The two models need ~26 GB of memory together (a 32 GB Mac). On a smaller computer, run only
E2B (`tools/start_models.sh --small`) and add `--small` to the brain's commands (~5 GB). It's
for the desk arm only, and succeeds less often: 21 of 30 against 28 of 30 bowl tasks in the
simulation. With LeKiwi it fails most tasks and can't be
trusted to say so ([computer.md](docs/setup/computer.md), section 6.1).

Every run writes its log and camera frames to `runs/<time>-<what>/` (not in git). `log.jsonl`
has one event per line: each look, box, move and grip.

## Repository layout

| Path | What it is |
|---|---|
| [`packages/brain`](packages/brain) | the brain: planner, task loop, skills, vision, voice, calibration. Commands [`plan-brain`](packages/brain/src/gemma_bot/brain/plan_brain.py), [`voice-brain`](packages/brain/src/gemma_bot/brain/voice_brain.py), [`run-skills`](packages/brain/src/gemma_bot/brain/run_skills.py) |
| [`packages/protocol`](packages/protocol) | the `/v1` paths and the robot `Description` (`/v1/describe`): what a robot has |
| [`packages/models`](packages/models) | SO-101 kinematics and joint angles, shared by the brain and the executors |
| [`packages/feetech`](packages/feetech) | the [Feetech](https://www.feetechrc.com/) STS3215 servo bus and calibration files |
| [`packages/executor`](packages/executor) | the executor every robot runs: the `/v1` server, safety checks and playback ([`auto_control.py`](packages/executor/src/gemma_bot/executor/auto_control.py)), the cameras, the web page (status, camera feeds, jogs, STOP, recording), gamepad, VR |
| [`embodiments/lekiwi`](embodiments/lekiwi) | LeKiwi: its robot class (arm and omni base), [`lekiwi-server`](embodiments/lekiwi/src/gemma_bot/lekiwi/server.py), the leader arm and keyboard client |
| [`embodiments/so101_desk`](embodiments/so101_desk) | the desk arm: LeKiwi's robot class without the base, on the shared executor |
| [`embodiments/piper`](embodiments/piper) | the PiPER: its own bridge (CAN arm, D405 camera) on the shared executor |
| [`embodiments/sim`](embodiments/sim) | the simulated robots (MuJoCo): the desk arm, LeKiwi and the PiPER, behind the same executor code |
| [`configs/<robot>/`](configs) | per-robot values: hand-set in `robot.toml` (each with its reason), measured in `calib.json`; sim scenes in `scenes/` |
| [`tools/`](tools) | [`start_models.sh`](tools/start_models.sh) (the model servers), sim trial runners ([`sim_trials.py`](tools/sim_trials.py), [`sim_pick_shapes.py`](tools/sim_pick_shapes.py), …) and robot checks |
| [`packages/setup`](packages/setup) | the setup page for a first SO-101 (`gemma-bot-setup`; `install.sh` installs and opens it) |
| [`docs/setup/`](docs/setup) | the setup guides: the computer, the desk arm, LeKiwi |
| [`docs/simulation.md`](docs/simulation.md) | the simulation's design, phases and findings |

## How the brain works, in short

A task becomes a plan of verbs ("pick", "place in", "place next to", "put down") with one call to the 26B
model. Each verb expands into a chain of actions, each built from a few primitives:

- **primitives** ([`primitives.py`](packages/brain/src/gemma_bot/brain/primitives.py)): find an object, servo on it, move, grip;
- **goals** ([`goals.py`](packages/brain/src/gemma_bot/brain/goals.py)): what "done" looks like in an image;
- **actions and chains** ([`actions.py`](packages/brain/src/gemma_bot/brain/actions.py), [`chains.py`](packages/brain/src/gemma_bot/brain/chains.py)): hover, reach, align, centre, land, close,
  lift, release. These hold no numbers of their own.

Every number is a `Param` in [`params.py`](packages/brain/src/gemma_bot/brain/params.py), with its source and the data behind it. Vision uses
no colour tables: an object's colour is sampled from the box the main model chose, and later
boxes from the fast model must match it. More in [`packages/brain/README.md`](packages/brain/README.md).

## Developing and reviewing

```bash
uv run pytest -q -p no:cacheprovider     # all tests, no robot or model needed (~3 min)
uv run ruff check packages embodiments   # lint
uv run pre-commit install                # once: ruff, typos, gitleaks and file checks on each commit
```

The same checks run on every pull request ([`.github/workflows/checks.yml`](.github/workflows/checks.yml)); how to propose a
change is in [`CONTRIBUTING.md`](CONTRIBUTING.md).

What a change is expected to carry, and what to check when reviewing one:

- **Numbers live in [`params.py`](packages/brain/src/gemma_bot/brain/params.py)**, each with its source (`SPEC`, `RULE`, `DEMO`, `CALIB`,
  `ROBOT`) and the data behind it. A test fails on a bare number in the skill layers; a chosen
  constant needs a `# convention` comment.
- **Measured over hand-set.** A rule stays only if a pick-and-place run shows it's needed.
- **Evidence in the message.** Comments and commit messages say what changed and why, with the
  measured numbers and the run ids (`runs/<id>`) behind them.
- **One change per robot test.** Brain changes are tried in the sim first:
  [`tools/sim_trials.py`](tools/sim_trials.py) `--n 30` (brick into bowl) and
  [`tools/sim_pick_shapes.py`](tools/sim_pick_shapes.py) `--n 5` (pens, a pencil, an eraser,
  bricks), with the same seeds before and after. Each needs its own sim executor running; the
  script's docstring has the commands.
- **Robot differences go through the description** ([`gemma_bot.brain.body`](packages/brain/src/gemma_bot/brain/body.py): `has_base`,
  `has_camera`), never through robot names.
- **Robot scripts are never named `*_test.py`**, or pytest would run them on the robot.

## Background

gemma-bot started in [`examples/lekiwi`](https://github.com/jrklab/lerobot/tree/548f2ec/examples/lekiwi) of a [LeRobot](https://github.com/huggingface/lerobot) [fork](https://github.com/jrklab/lerobot) and moved here with its history on
2026-11-15. LeRobot was dropped on 2026-11-21: the servo bus, LeKiwi's robot and camera, and
the leader arm were ported into this repo and checked packet for packet against the fork
([`NOTICE`](NOTICE)). Calibration files keep LeRobot's format and location, and recordings keep
the [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) format.

Apache-2.0 ([`LICENSE`](LICENSE)); code derived from LeRobot is listed in [`NOTICE`](NOTICE).
