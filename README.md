# gemma-bot

A robot brain that drives more than one robot. A brain plans and sees (Gemma models on the Mac);
an executor per robot moves its motors and refuses what isn't safe. They talk only over an HTTP
protocol (`/v1`, `packages/protocol`), so either can run on another computer. LeRobot is the
library for the robots' motors and classes.

Robots: LeKiwi (SO-101 arm on an omni base, Raspberry Pi executor). Next: a fixed SO-101 on a desk.

| | |
|---|---|
| `packages/brain` | the brain: planner, task loop, skills, perception, voice, calibration ([README](packages/brain/README.md)); commands `plan-brain`, `voice-brain`, `run-skills` |
| `packages/protocol` | the executor protocol: `/v1` paths, the robot description (`/v1/describe`) |
| `packages/models` | robot models both sides share: SO-101 kinematics, joint angles, constants |
| `embodiments/lekiwi` | LeKiwi's executor on its Pi (`gemma_bot.lekiwi`, command `lekiwi-server`): auto mode, web page, gamepad, VR; its scripts and docs ([notes](embodiments/lekiwi/lekiwi_web_server.md)) |
| `configs/<robot>/` | each robot's own values (`robot.toml`) and calibration (`calib.json`, demos) |
| `tools/scene_cam` | a room camera for watching runs |

```bash
uv sync --all-packages --all-extras   # one environment with everything (Python 3.12)
uv run pytest                          # the brain's and LeKiwi's tests, no robot needed
uv run pre-commit install              # once: ruff, typos, gitleaks and file checks before each commit
uv run plan-brain --robot http://10.42.0.1:8000 "pick the tennis ball and put it in the box"
```

Moved from `examples/lekiwi` of the LeRobot fork (jrklab/lerobot, branch `gemma-bot-phase1`) with
its history on 2026-11-15. The layout is being reorganised into packages; see the design doc.

Apache-2.0, as LeRobot (`LICENSE`).
