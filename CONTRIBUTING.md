# Contributing to gemma-bot

Thanks for your interest. gemma-bot is a small project run on real robots, so changes are
judged by what they do on a robot (or in the sim), with the numbers to show it.

## Before you start

- **Security problems:** report them privately, as [`SECURITY.md`](SECURITY.md) says, not in
  an issue. It also says how to run the executors safely.
- **Bugs and questions:** open an issue. Say which robot (LeKiwi, the desk SO-101, the PiPER,
  or a sim), which computer, and attach the run's log (`runs/<id>/log.jsonl`) if there is one.
- **Bigger changes** (a new skill, a new robot, a change to the `/v1` protocol): open an issue
  first, so we can agree on the approach before you write it.

## Setting up

Follow the setup guide for your computer ([`docs/setup/computer.md`](docs/setup/computer.md)),
then:

```bash
uv sync --all-packages
uv run pre-commit install                # ruff, typos, gitleaks and file checks on each commit
uv run pytest -q -p no:cacheprovider     # all tests, no robot or model needed (~3 min)
```

The same checks run on every pull request ([`.github/workflows/checks.yml`](.github/workflows/checks.yml)).

## What a change should carry

The rules in the README's [Developing and reviewing](README.md#developing-and-reviewing) apply.
In short:

- **Numbers live in [`params.py`](packages/brain/src/gemma_bot/brain/params.py),** each with its source and the data behind it.
- **Measured over hand-set:** a rule stays only if a pick-and-place run shows it's needed.
- **Evidence in the message:** say what changed and why, with the measured numbers and run ids.
  Brain changes are tried in the sim first, with the same seeds before and after.
- **Robot differences go through the robot's description** (`has_base`, `has_camera`), never
  through robot names.
- **Robot scripts are never named `*_test.py`,** or pytest would run them on the robot.
- **Formatting:** `ruff check` must pass. Don't run `ruff format` over files that aren't
  already formatted; it would bury the change in the diff.

## Working on a real robot

- **Start without motors:** every executor has `--mock`, and the sim executors
  ([`so101-sim-server`](embodiments/sim/src/gemma_bot/sim/server.py), [`lekiwi-sim-server`](embodiments/sim/src/gemma_bot/sim/server.py), [`piper-sim-server`](embodiments/sim/src/gemma_bot/sim/piper_server.py)) run the same `/v1` protocol.
- **First moves are small,** with the arm in reach of the stop: the web page's stop, or
  stopping the executor. Prop LeKiwi's wheels off the ground for its first run with motors.
- **Calibration files** stay in [LeRobot](https://github.com/huggingface/lerobot)'s location and format
  (`~/.cache/huggingface/lerobot/calibration`); don't commit your robot's files.

## Adding a robot

A robot is an executor package under [`embodiments/`](embodiments): its robot class and an `Embodiment`
record passed to the shared executor ([`gemma_bot.executor.server`](packages/executor/src/gemma_bot/executor/server.py), see
[`packages/executor/README.md`](packages/executor/README.md)), plus its values in
[`configs/<robot>/`](configs). [`embodiments/so101_desk`](embodiments/so101_desk) is the smallest example.

## Licence

gemma-bot is Apache-2.0 ([`LICENSE`](LICENSE)). By contributing you agree that your
contribution is licensed under it. Code ported from another project keeps its licence header
and names its source; add it to [`NOTICE`](NOTICE).
