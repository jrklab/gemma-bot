# gemma_bot.executor: the executor every robot runs

The brain never drives motors itself. It sends commands over HTTP (`/v1`, `gemma_bot.protocol`)
to the robot's executor, which checks each one and plays it back. This package is that
executor, shared by every robot:

| File | What it does |
|---|---|
| `server.py` | the FastAPI server: the `/v1` protocol, the web page, its WebSocket, the camera feeds; `Embodiment`, the record a robot's package fills in to describe its robot |
| `auto_control.py` | auto mode: validates each command (reach, speed, joint limits, the floor guard), turns it into a trajectory, and watches it (the brain's heartbeat, contacts, stalls) |
| `robot_bridge.py` | the 30 Hz loop: reads the motors and cameras, plays trajectories and jogs, stall detection, the camera watchdog; `MockLeKiwi` for `--mock` |
| `camera.py`, `camera_controls.py`, `camera_controls_uvc.py` | the OpenCV cameras, and their image controls (v4l2 on Linux, UVC over USB on macOS) |
| `episode_recorder.py` | records teleop episodes in the LeRobotDataset v3.0 format, and uploads them |
| `gamepad_input.py` | a Bluetooth or USB gamepad (Linux only: evdev) |
| `static/` | the web page (`index.html`, `app.js`) and the Quest VR page (`vr.html`, `vr.js`) |

Each robot's package describes its robot as an `Embodiment` and calls `server.main`:

| Robot | Package | Command |
|---|---|---|
| LeKiwi | `embodiments/lekiwi` (`gemma_bot.lekiwi.server`) | `lekiwi-server` |
| SO-101 desk arm | `embodiments/so101_desk` | `so101-desk-server` |
| AgileX PiPER | `embodiments/piper` | `piper-server` |
| The simulated robots | `embodiments/sim` | `so101-sim-server`, `lekiwi-sim-server`, `piper-sim-server` |

So every robot serves the same web page at `http://<host>:<port>/`: its status, the camera feeds,
jogs, STOP and recording. The page reads `/v1/describe` for what the robot has. How to use the
page, the gamepad and VR: [`embodiments/lekiwi/CONTROLS.md`](../../embodiments/lekiwi/CONTROLS.md).

Started as LeKiwi's executor; it moved here on 2026-11-29 so the other robots don't depend on
LeKiwi's package for it.
