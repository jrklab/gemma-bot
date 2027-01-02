# The SO-101 desk arm

A fixed [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm on a table, with one camera on its wrist, connected to the computer by USB.
At the end of this page, it picks up a brick and puts it in a bowl from a typed or spoken task.

[![The desk arm putting the light green brick in the grey paper bowl, from a typed task](so101_desk_demo.jpg)](https://youtu.be/wsCvKKtQy0Y)

[The video](https://youtu.be/wsCvKKtQy0Y) shows a typed task in real time (Dec 1, run
`20261201T213720-plan`, 61 s): the brain's output on the left, trimmed to its key lines, and the
wrist camera on the right. The command was
`plan-brain "put the light green brick in the grey paper bowl" --height "grey paper bowl=0.025"`,
as in [step 6](#6-pick-and-place-from-a-typed-task).

**Before you start:** finish [computer.md](computer.md) first, including its check in
simulation. This page doesn't need LeKiwi's ([lekiwi.md](lekiwi.md)); the two robots are set up
independently.

**Or click through it:** the setup page (`uv run gemma-bot-setup`, or the one-line install in
[computer.md](computer.md)) covers printing the board, connecting the arm, checking its motors and
camera, the calibration, a first pick, and a pick and place. Tried on one real arm so far
(Jan 2 2027: the calibration, a pick, and a brick put into a bowl), and on simulated ones.

**The page has two parts:**
- **[Part A, one-time setup](#part-a-one-time-setup):** the parts, wiring and calibration (steps 1-4).
- **[Part B, every session](#part-b-every-session):** what you do each time you use the arm. Start
  the model servers and the executor, run tasks, then shut them down (steps 5-8).
- **[Reference](#reference):** single moves for checking and debugging, safety, limits and
  troubleshooting (steps 9-12).

> **Tested:** macOS, everything. Ubuntu 24.04 (Nov 28, an HP laptop: Ryzen 7 4700U, 16 GB, no
> NVIDIA GPU, E2B alone on the CPU with `--small`): the executor and picks, 10 of 12, with the
> arm calibrated on the Mac, and spoken tasks with [`voice-brain`](../../packages/brain/src/gemma_bot/brain/voice_brain.py). Calibration and placing
> weren't run there. The steps that differ on Ubuntu are marked.

## Part A: one-time setup

### 1. What you need

| Part | Used here | Notes |
|---|---|---|
| SO-101 follower arm | [TheRobotStudio's SO-101](https://github.com/TheRobotStudio/SO-ARM100), six STS3215 servos, **7.4 V** version | motor IDs 1-6: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. The jaws are **red** ([`configs/so101_desk/robot.toml`](../../configs/so101_desk/robot.toml), `jaw_colour`) |
| Servo power supply | **7.4-9 V**, not below 7.4 V, for the 7.4 V servos; **12 V** for the 12 V ones | the arm ran on 6 V until Nov 16; 7.4 V is what's tested now. **12 V burns 7.4 V servos.** Not sure which you have? Power them with 7.4 V: the setup page reads the version from the servos (`Max_Voltage_Limit`: 80 on ours, 140 on a 12 V arm). Picks with a 12 V SO-101 are untested |
| USB servo board | a [Cereb](https://github.com/MoissanClub/Cereb) node in wired mode (ESP32-C3, 1 Mbit/s pass-through); a Feetech USB adapter also worked | it shows up as `/dev/cu.usbmodem<N>` on a Mac |
| Wrist camera | Innomaker U20CAM (USB id 0c45:6366), on the gripper | the same camera as LeKiwi's wrist |
| Table | a flat, matte surface | the table is the arm's floor. **Avoid glossy surfaces under a lamp:** a reflection next to a white object confuses the vision |
| Calibration board | the wrist [ChArUco](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html) board, 10 × 7 squares of 25 mm | print [`packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_a4.pdf`](../../packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_a4.pdf) (or [`_letter.pdf`](../../packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_letter.pdf)) at **100 %** |
| Objects | LEGO 2 × 4 bricks (dark green, red, pink, yellow), a paper bowl about 2.5 cm tall, a marker pen | name objects by their true colour |

The arm's base is fixed to the table with **two clamps**, as [LeRobot's SO-101 guide](https://huggingface.co/docs/lerobot/so101) recommends.

### 2. Assemble and wire

1. Build the arm following [TheRobotStudio's SO-101 guide](https://github.com/TheRobotStudio/SO-ARM100), including giving each motor its ID
   (1-6, in the order above). If a motor still has its factory ID, [set it from this repository](../../embodiments/lekiwi/scripts/calibrate_joint.py),
   with the servo board connected to that motor only:
   ```bash
   uv run python embodiments/lekiwi/scripts/calibrate_joint.py --robot-type so101_follower \
     --joint wrist_flex --robot-id so101_desk --port /dev/cu.usbmodem<N> --setup-id-only
   ```
   `--joint` is the motor's name: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`,
   `wrist_roll` or `gripper` (IDs 1-6). Setting an ID writes no calibration. When the script
   suggests running it again to calibrate, don't: calibrate in [step 4](#4-calibrate).
2. Clamp the arm's base to the table with two clamps. Leave a clear, flat area in front of it, about 25 cm out
   and ±15 cm to the sides.
3. Connect the servo board to the computer by USB, and the supply that matches your servos (7.4 V here) to the servo bus.
   Connect the wrist camera by USB.
4. Find the servo board's port:
   - **macOS:** `ls /dev/cu.usb*`, for example `/dev/cu.usbmodem1101`.
   - **Ubuntu:** `ls /dev/serial/by-id/`. Use the full `/dev/serial/by-id/...` path; it stays the same across replugs.

   The name can change after a power cycle or a different USB socket. If the executor says
   "could not open port", list the ports again.
5. Find the wrist camera's index ([`tools/find_cameras.py`](../../tools/find_cameras.py)):
   ```bash
   uv run python tools/find_cameras.py      # writes runs/cameras.jpg, one tile per camera
   ```
   On a Mac with a built-in camera, the wrist camera was index `0`.
   - **Ubuntu:** use its stable path instead: `ls /dev/v4l/by-id/`, the one ending in
     `-video-index0` (`index1` is the same camera's metadata, with no picture), for example
     `/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0`.
   - **Ubuntu access:** the camera belongs to the `video` group, the servo board to `dialout`.
     The user logged in at the desktop can use the camera anyway, even from an SSH session; on a
     machine nobody is logged in to, add yourself to `video` (`sudo usermod -aG video $USER`,
     then log in again). Check with `ls -l /dev/ttyACM* /dev/video*` and `id`.

### 3. Start the executor

[The executor](../../embodiments/so101_desk/src/gemma_bot/so101_desk/server.py) is the program that drives the motors and refuses unsafe moves. On macOS, run it
in the **Terminal app** and leave it running there; macOS lets only Terminal use the camera.

```bash
cd ~/Work/gemma-bot
uv run so101-desk-server --allow-uncalibrated --port-name /dev/cu.usbmodem<N> --wrist-camera 0
```

**Ubuntu:** any terminal, or over SSH, with the two paths from [step 2](#2-assemble-and-wire):
```bash
uv run so101-desk-server --allow-uncalibrated \
  --port-name /dev/serial/by-id/<servo board> --wrist-camera /dev/v4l/by-id/<camera>-video-index0
```

- `--allow-uncalibrated` lets it start before the arm is calibrated. The calibration in step 4
  then runs through the executor.
- At start it sets the motors' gains with their torque briefly off. **Have the arm folded at
  rest on the table when you start it.**
- Wait for `Application startup complete`. If you see `address already in use`, another
  executor is still running: stop it with Ctrl-C in its window, or `kill -INT <PID>` (find the
  PID with `lsof -nP -iTCP:8000 -sTCP:LISTEN`).

Every later session starts it the same way ([step 5](#5-start-a-session)).

Open **http://127.0.0.1:8000** in a browser: you should see the wrist camera, the arm, and a
**STOP** button (Esc or Space also stop everything). Check the motors are being read:
```bash
curl -s http://127.0.0.1:8000/v1/status | python3 -m json.tool | head -30
```
The `joints` and `loads` should change a little between reads, and `arm_calibration` reads
`provisional` until step 4 is done.

### 4. Calibrate

**First, once per arm:** the calibration files in `configs/so101_desk` are our arm's. Give yours its own,
in `~/.config/gemma-bot/calibration/so101_desk`, which every command then reads and writes:
```bash
GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.own_files
```

All calibration runs with `GEMMA_BOT_ROBOT=so101_desk`. Nobody moves the arm by hand: it
finds its joints' ends itself, then uses the board to measure its camera and the table.

**4.1 Prepare the board and the scene**
- Glue the [printed board](../../packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_a4.pdf) flat onto stiff card, and **tape it flat** to the table. A curled
  board was most of the fit error: taped flat, the error dropped from 4.3 to 1.2 px.
- Centre it 20 cm in front of the arm's base, printed side up, its long side left to right.
- Measure its thickness with a ruler (card plus paper; 1.25 mm here).
- Fold the arm at rest. Clear everything else from its reach, and avoid glare on the board.

**4.2 Checks only, no motion**
```bash
GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.calibrate_all \
  --board-thickness 0.00125 --check-only
```

**4.3 [The full calibration](../../packages/brain/src/gemma_bot/brain/calibration/calibrate_all.py)** (several minutes; the arm moves on its own)
```bash
GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.calibrate_all \
  --board-thickness 0.00125
```
Without a base, it runs three steps: **coarse** (each joint's ends, probed gently), **fine**
(the camera and the joint zeros, fitted from board views), and **floor** (the arm touches the
table at a few points between 16 and 24 cm out). It writes:
- the motor calibration: `~/.cache/huggingface/lerobot/calibration/robots/so101_desk/so101_desk.json`;
- [`configs/so101_desk/calib.json`](../../configs/so101_desk/calib.json) (camera, table height) and [`configs/so101_desk/floor_touches.json`](../../configs/so101_desk/floor_touches.json);
- a summary and backups in `runs/<time>-calibrate_all/`.

Afterwards, `arm_calibration` in `/v1/status` reads `calibrated`.

**Moving a calibrated arm to another computer:** [`configs/so101_desk/`](../../configs/so101_desk) comes with the repository,
but the motor calibration file above doesn't. Copy it to the same path on the new computer
(from a Mac to Ubuntu, Nov 28: `scp` it into `~/.cache/huggingface/lerobot/calibration/robots/so101_desk/`).
Without it the executor starts `provisional`; with it, nothing needs recalibrating.

**4.4 [Teach the grasp point](../../packages/brain/src/gemma_bot/brain/calibration/teach_grasp.py)** (where a held brick sits in the wrist image)
```bash
GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.teach_grasp "red brick" --write --close
```
It asks the main model where the brick is, so start the model servers first
(`tools/start_models.sh`, [step 5](#5-start-a-session)). The open gripper lands over the table.
Put the brick between the jaws by hand, its middle on the jaws and its side close to the fixed
jaw with a little room, then press Enter. `--close` closes and lifts, to check it holds.

**4.5 The fixed jaw's place in the image (optional on the desk).** The fixed jaw is rigid with
the wrist camera, so its tip and inner edge sit at the same place in every wrist frame.
[`calibrate_jaws.py`](../../packages/brain/src/gemma_bot/brain/calibration/calibrate_jaws.py) takes the median of that place over frames saved by earlier runs. It needs
no robot, and it writes `wrist_jaws` to `calib.json`. A pick then opens the jaws by the
object's width plus the gap between the taught grasp point and the fixed jaw, so the object
clears the fixed jaw. Without it, that gap counts as 0. The desk arm opens its jaws fully
(44.5 mm) for every pick, so it can skip this. Once a few picks have saved frames, run it on
**this arm's runs only**. Sim runs share `runs/`, and their frames would skew the median:
```bash
GEMMA_BOT_ROBOT=so101_desk uv run python -m gemma_bot.brain.calibration.calibrate_jaws \
  --runs 'runs/<desk run id>-skills-pick'          # check the median and its spread, then add --write
```

## Part B: every session

### 5. Start a session

Do these in order, each time. Leave each of the first two running in its own terminal. The
brain's commands check the model servers before anything moves. If one isn't up, they stop
with `Model server not ready` and the command to start it.

1. **Start the model servers** ([computer.md, section 6](computer.md#6-start-the-two-model-servers)):
   ```bash
   cd ~/Work/gemma-bot
   tools/start_models.sh            # both models (~26 GB); wait for "models ready"
   ```
   On a smaller computer, `tools/start_models.sh --small` starts E2B alone (~5 GB). Then add
   `--small` to every brain command below.
2. **Fold the arm at rest on the table, then start the executor.** On macOS, run it in the
   **Terminal app**, which is the only app allowed to use the camera. Wait for
   `Application startup complete`. [Step 3](#3-start-the-executor) has the Ubuntu form and
   what to do if it fails.
   ```bash
   cd ~/Work/gemma-bot
   uv run so101-desk-server --allow-uncalibrated --port-name /dev/cu.usbmodem<N> --wrist-camera 0
   ```
3. **Check both, in a third terminal,** the one you'll run the brain from:
   ```bash
   cd ~/Work/gemma-bot
   curl -s http://127.0.0.1:8000/v1/status | python3 -m json.tool | grep arm_calibration   # "calibrated"
   curl -s http://127.0.0.1:8081/health; curl -s http://127.0.0.1:8082/health; echo        # {"status":"ok"} twice
   ```
   With `--small`, only `:8082` answers. Open **http://127.0.0.1:8000** and keep its **STOP**
   button in reach.

Then give it a task, typed (step 6) or spoken (step 7). First time on this arm, or after
changing something? Try single moves first (step 9). Every brain command starts with
`GEMMA_BOT_ROBOT=so101_desk`. You can instead run `export GEMMA_BOT_ROBOT=so101_desk` once in
that terminal.

### 6. Pick and place from a typed task

```bash
GEMMA_BOT_ROBOT=so101_desk uv run plan-brain "put the dark green brick in the grey paper bowl" \
  --height "grey paper bowl=0.025"
GEMMA_BOT_ROBOT=so101_desk uv run plan-brain "put the red brick next to the pink brick"
GEMMA_BOT_ROBOT=so101_desk uv run plan-brain --plan-only "put the red brick in the grey paper bowl"   # nothing moves
```

- The main model plans once. Then each step runs: pick, place in, or place next to. A failed
  step folds the arm and replans.
- The run ends with `SUCCESS` or `NOT DONE` and the log folder `runs/<time>-plan/`.
- **`--height NAME=metres`:** the desk arm can't measure a container's height, so give it for
  any container you place into. Use the same words as in the task.
- **`--holding "red brick"`:** use this when the arm already holds the object.
- **What a task can say:** pick something, put it *in* something, put it *next to*
  something, or put it down ("drop it", "put it down": on the table in front of the arm,
  where the trials put it). "Pick the red brick" alone ends holding it, the arm folded. Other
  relations ("on the plate") are refused before anything moves.
- Tested: the bowl task above, 3 of 3 on the desk, 56-63 s each.
- **`--small`:** if your computer runs only the E2B model server, add `--small` to these
  commands (and to [`run-skills`](../../packages/brain/src/gemma_bot/brain/run_skills.py) and [`voice-brain`](../../packages/brain/src/gemma_bot/brain/voice_brain.py)). It needs ~5 GB of memory instead of
  ~26 GB, but succeeds less often: 21 of 30 bowl tasks in the simulation against 28 of 30
  ([computer.md](computer.md), [section 6.1](computer.md#61-the-small-option-e2b-only)). On the arm, from Ubuntu with E2B on the CPU
  (Nov 28): 10 of 12 picks, 37-58 s each. One miss landed the fixed jaw on the brick's top, one
  closed in front of the brick. The bowl task wasn't run on the arm with it. Its plans have
  known limits: "on" another object becomes "in" instead of being refused, so say "next to"
  ([computer.md](computer.md), section 6.1).

### 7. Pick and place by voice

Set up voice first ([computer.md](computer.md), [step 7](computer.md#7-voice-optional)). Then, in **Terminal** (on Ubuntu, a
terminal on the desktop, where the microphone and speaker are):
```bash
GEMMA_BOT_ROBOT=so101_desk uv run voice-brain              # --lang en | zh | auto (default)
```
1. Press **Enter**, then say the task: "put the red brick in the grey paper bowl". Listening ends
   after a second of quiet. If whisper hears no words, or a language other than English or
   Chinese, it says "I didn't catch that." and nothing is planned.
2. It reads the plan back. Say **"go"** to run it or **"cancel"**.
3. If the task puts something in a container, it asks "How tall is the bowl? Say it in
   centimetres." and remembers the answer for the session.
4. Say **"stop"** to stop a running task. It takes 1-2 s, so use the web page's STOP for an emergency.
5. Type `q` then Enter to quit.

### 8. End a session

1. **Stop the brain:** `plan-brain` and `run-skills` end by themselves when the task does
   (Ctrl-C stops one early); quit `voice-brain` by typing `q` then Enter.
2. **Fold the arm at rest, then stop the executor.** Each run ends with the arm folded; if it
   didn't, use **Hold to reset arm to rest** on the web page's Arm tab. Then press Ctrl-C in the
   executor's Terminal. Its motors go limp when it stops, so an arm left raised would drop.
3. **Stop the model servers:** Ctrl-C in their terminal. That frees their memory (~26 GB, or
   ~5 GB with `--small`).

## Reference

### 9. Single moves, for checking and debugging

Not needed to run a task. Use them:
- the first time after calibrating, to see each skill work on its own;
- after changing something on the arm or its camera;
- to narrow down a failed task: run the step that failed by itself, and look at its frames in
  `runs/<time>-skills-<what>/`.

With the session started (step 5), put a brick on the table 15-22 cm in front of the arm, in
view of the wrist camera when the arm is folded. Keep the STOP button in reach.

```bash
GEMMA_BOT_ROBOT=so101_desk uv run run-skills reach "red brick"              # hover over it, no grasp
GEMMA_BOT_ROBOT=so101_desk uv run run-skills pick "red brick" --no-drive    # pick it up
```

Each run ends with the arm folded, holding or not, and prints `[result] ok=True` or the step
that failed. It also prints `log runs/<time>-skills-<what>`, where each look's frame and the
event log (`log.jsonl`) are kept.

Several picks in a row, the brick put back down at a different angle after each (the wrist
turned to the next of `--put-rolls`, in degrees), so each pick finds it differently:
```bash
GEMMA_BOT_ROBOT=so101_desk uv run run-skills trials "green brick" --n 5 --put-rolls 30,-30,60,-60,0
```
The object's name goes straight after `trials`, before the options. A list that starts with a
negative roll needs `=`: `--put-rolls=-30,60`. It prints one line per
trial and `trials: 4 of 5 picks`.

Holding the brick, place it:
```bash
GEMMA_BOT_ROBOT=so101_desk uv run run-skills place-in "red brick" --to "grey paper bowl"
GEMMA_BOT_ROBOT=so101_desk uv run run-skills next-to "red brick" --to "dark green brick"
```

### 10. Stopping and safety

- **STOP on the web page** (or Esc / Space there) stops everything at once. Use it first.
- **Ctrl-C** in the brain's terminal stops the brain; the executor then stops the move.
- A [gamepad](../../embodiments/lekiwi/CONTROLS.md#gamepad-bluetooth-or-usb) (any stick, or hold **RB**) also takes control, but only when the executor runs on Linux.
- Keep hands out of the arm's reach while a task runs. **Don't move the object during a pick:**
  the arm squares its jaws to the object once, and a moved object is missed.
- Check with the arm's owner before trying any new kind of motion.

### 11. What works, and known limits

- **Reach:** objects 15-22 cm in front of the arm, up to about ±10 cm to the sides. Nearer than
  about 14 cm, the wrist joint can't point the gripper straight down, and the move is refused.
  Holding an object at release height, the arm reaches about 22 cm.
- **Objects:** 2 × 4 LEGO bricks in several colours, marker pens and pencils (tested in the
  sim), and an eraser (sim).
- **Vision:**
  - A white object next to a bright reflection on a glossy table is mistaken.
  - A red object against the red jaws can't be told from them.
  - A black object in the arm's shadow is hard to see.
  - The camera can mistake a lettered mat past the table's edge for an object.
- **Containers:** a bowl directly under the jaws is hidden from the camera.
- **The gripper motor warms up** over many grips; keep an eye on its temperature (`temps` in `/v1/status`).

### 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Model server not ready` | A model server isn't running or is still loading. Start them with `tools/start_models.sh` and wait for `models ready` (step 5). With `--small` on the brain's command, only E2B is needed. |
| `could not open port /dev/cu.usbmodem...` | The port's name changed (a power cycle or another USB socket). Run `ls /dev/cu.usb*` and pass the new name. On Ubuntu, use the `/dev/serial/by-id/` path, which doesn't change. |
| Ubuntu: `Permission denied` on `/dev/ttyACM0` or `/dev/video*` | Add yourself to `dialout` (the servo board) or `video` (the camera) with `sudo usermod -aG <group> $USER`, then log in again (step 2). |
| `arm_calibration` reads `provisional` on a second computer | The motor calibration file wasn't copied there (step 4, "Moving a calibrated arm"). |
| `address already in use` on port 8000 | An old executor is still running. Stop it (Ctrl-C in its window, or `kill -INT <PID>`). |
| The first move fails with "tracking error ... (blocked or in contact)", and the arm never moved | The servos lost power or the executor lost the bus: the readings in `/v1/status` don't change at all between reads. Check the power, then restart the executor. |
| Fresh frames return HTTP 504 while old frames still come back | The wrist camera stalled. Restart the executor. |
| "centre_high: JawGoal not met after 8 looks", the arm swinging back and forth | Something in view is being boxed with the object, often a reflection. Remove the glare or use a matte surface. |
| `closed ... without holding anything` | Look at `runs/<id>/*pre_close.jpg`: was the object between the jaws? Was it moved during the run? |
