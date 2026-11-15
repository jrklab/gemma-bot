# gemma-bot

A robot brain that drives more than one robot. A brain plans and sees (Gemma models on the Mac);
an executor per robot moves its motors and refuses what isn't safe. They talk only over an HTTP
protocol (`/v1`, `packages/protocol`), so either can run on another computer. LeRobot is the
library for the robots' motors and classes.

Robots: LeKiwi (SO-101 arm on an omni base, Raspberry Pi executor). Next: a fixed SO-101 on a desk.

| | |
|---|---|
| `gemma_brain/` | the brain: planner, task loop, skills, perception, voice, calibration ([README](gemma_brain/README.md)) |
| `web_server/` | LeKiwi's executor on the Pi: auto mode, web page, gamepad, VR ([notes](lekiwi_web_server.md)) |
| `packages/protocol` | the executor protocol: `/v1` paths, the robot description (`/v1/describe`) |
| `packages/models` | robot models both sides share: SO-101 kinematics, joint angles, constants |
| `configs/` | each robot's own values the skills use (`lekiwi.toml`) |
| `scene_cam/` | a room camera for watching runs |

Moved from `examples/lekiwi` of the LeRobot fork (jrklab/lerobot, branch `gemma-bot-phase1`) with
its history on 2026-11-15. The layout is being reorganised into packages; see the design doc.

Apache-2.0, as LeRobot (`LICENSE`).
