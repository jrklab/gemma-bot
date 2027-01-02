This file guides AI agents working in this repository.

## Project

gemma-bot runs a Gemma-driven "brain" on a computer (macOS; Ubuntu tested) against one robot executor per embodiment. They
talk over an HTTP protocol (`/v1`, `/v1/describe`) even when both run on the same computer.

- **LeKiwi:** a mobile base with an SO-101 arm. Its executor runs on its Raspberry Pi.
- **The desk SO-101:** a fixed arm with a wrist camera only, USB to the brain's computer (the
  Mac; also run from Ubuntu, Nov 28).

The phases and decisions are in a design doc outside the repo; the git history has the rest.

## Setup and checks

```bash
uv sync --all-packages                    # one environment: brain, executors, protocol, models
uv run pytest -q -p no:cacheprovider      # all tests (~3 min); testpaths in pyproject.toml
uv run ruff check packages embodiments    # lint
pre-commit run --all-files                # ruff, typos, gitleaks, file checks (also on commit)
```

- **Don't run `ruff format`** on files that aren't already formatted (the owner's rule).
- **Pre-commit may stop a commit:** the end-of-file hook can fix a file and stop the commit.
  Re-add and commit again as a **new** commit. Don't `--amend` blindly: that rewrites the
  previous commit.

## Layout

- `packages/protocol`: `gemma_bot.protocol`, the `/v1` paths and the robot `Description`.
- `packages/feetech`: `gemma_bot.feetech`, the Feetech (STS3215) servo bus and the motors'
  calibration files (LeRobot's path and format, `~/.cache/huggingface/lerobot/calibration`).
- `packages/models`: SO-101 kinematics (`so101_kinematics`), `joint_angles`, the arm's
  constants.
- `packages/brain`: `gemma_bot.brain`. The layers:
  - `primitives.py`: the `Skills` moves, servo and find;
  - `actions.py`: actions;
  - `chains.py`: what the planner's verbs (pick, place) expand to;
  - `params.py`: every number, each with its source;
  - `geometry.py`: the camera and arm model;
  - `planner.py`, `task_loop.py`: the plan and its run;
  - `arm.py`, `client.py`, `gemma.py`, `vision.py`, `runlog.py`: the arm model, the executor's
    HTTP client, the model servers' client, looks and boxes, the run log;
  - `calibration/`: the calibration tools; `checks/`: one-off robot checks;
  - `run_skills.py` (`run-skills`), `plan_brain.py`, `voice_brain.py`.
- `packages/executor`: `gemma_bot.executor`, the executor every robot runs. `server.py` (the `/v1`
  server and the web page) takes an `Embodiment` record; `auto_control.py` validates and runs
  commands; `robot_bridge.py` is the 30 Hz loop; `static/` is the web page.
- `packages/setup`: `gemma_bot.setup`, the setup page for a first SO-101 (`gemma-bot-setup`, :8100 on
  127.0.0.1 only; `install.sh` leads to it). Steps 1-7 never move the arm; the later ones
  (`robot.py`: the executor, then one task at a time) do, each on its own click. `--sim N`: a simulated new arm.
- `embodiments/lekiwi`: `gemma_bot.lekiwi`, LeKiwi's robot class (`robot.py`) and executor
  (`lekiwi-server`, on the Pi), the leader arm and keyboard client.
- `embodiments/so101_desk`: `gemma_bot.so101_desk`, the desk arm: the shared executor on
  LeKiwi's robot class without the base (`so101-desk-server`). `NOTES.md` there is the desk arm's
  working log (results, decisions, open issues); read it first for desk work.
- `embodiments/sim`: `gemma_bot.sim`, the MuJoCo robots (desk arm, LeKiwi, PiPER) behind the same
  executor (`so101-sim-server`, `lekiwi-sim-server`, `piper-sim-server`).
- `embodiments/piper`: `gemma_bot.piper`, the AgileX PiPER's executor (read-only on hardware so far).
- `configs/<robot>/`: per-robot values. `robot.toml` holds hand-set values with their reasons;
  `calib.json` and `floor_touches.json` hold measured ones (an arm with its own
  files in `~/.config/gemma-bot/calibration/<robot>` uses those: `paths.CALIB_DIR`). The robot is selected by
  `GEMMA_BOT_ROBOT` (default `lekiwi`; the desk arm is `so101_desk`), through
  `gemma_bot.brain.paths`.
- `runs/`: every robot run's log (`log.jsonl`) and its frames. Not in git.
- No LeRobot. The Feetech bus (`packages/feetech`, `gemma_bot.feetech`) and LeKiwi's robot,
  cameras and leader arm (`embodiments/lekiwi`) were ported from the fork
  `jrklab/lerobot@548f2ec` and checked packet for packet against it before it was dropped
  (`NOTICE`). Servo changes go in `gemma_bot.feetech`.

## Running on the robots

- **The desk arm's executor** on macOS must run in the owner's Terminal, because macOS camera
  access is Terminal-only: `uv run so101-desk-server --allow-uncalibrated`. On Ubuntu it runs
  over ssh too (docs/setup/so101_desk.md, step 3). Brain tools then use
  `GEMMA_BOT_ROBOT=so101_desk`, e.g. `GEMMA_BOT_ROBOT=so101_desk uv run run-skills reach "light green block"`.
  - If the wrist camera stalls (fresh frames give HTTP 504 while old frames still come
    back), only a restart of that executor brings it back.
- **LeKiwi's executor** runs on the Pi as a systemd service. Reach it with `ssh lekiwi`
  (cable) or `ssh lekiwi-hub`.
- **Vision models:** llama.cpp servers on the Mac, the main model at :8081 and the fast one
  at :8082. Start both with `tools/start_models.sh` (`--small`: E2B only) and wait for
  `models ready`; Ctrl-C stops them and frees ~26 GB. The brain's commands refuse to start
  without them (`Model server not ready`).
- **Confirm with the owner** before any new kind of robot motion, before restarting services,
  and before changing network config. Commit and push only when asked.
- **Robot scripts are not tests:** never name them `*_test.py`, or pytest runs them on the
  robot.

## Conventions

- **Numbers live in `params.py`,** each `Param` with its source (`SPEC`, `RULE`, `DEMO`,
  `CALIB`, `ROBOT`) and the data behind it. `test_brain_code_holds_no_stray_numbers` fails
  on a bare number in the skill layers; a convention needs a `# convention` comment.
- **Robot differences go through the description,** not robot names. Skills ask
  `gemma_bot.brain.body` what the robot has (`has_base`, `has_camera`); per-robot values go
  in `configs/<robot>/robot.toml`.
- **Prefer measured over hand-crafted.** The owner prefers values from data, and removing
  hand-crafted rules unless a pick-and-place run shows they're needed (the desk arm's
  ablation, Nov 16, is the model). Measurements are there to verify things, not to tune
  constants; change one thing per robot test.
- **Comments and commit messages** say what changed and why, with the measured numbers and
  run ids.
