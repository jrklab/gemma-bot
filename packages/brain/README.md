# gemma_bot.brain: the brain for every robot

Say a task in plain words; Gemma 4 26B (llama.cpp, on the brain's computer) plans it once from
the robot's cameras; code runs each step on a small set of measured skills that close every loop
on a sensor; the robot's executor plays the motions back with its own safety checks. The same
code drives the desk arm, LeKiwi and the simulated robots: what differs comes from the robot's
description (`body.py`: `has_base`, `has_camera`) and `configs/<robot>/`.

To set up a computer and a robot, follow the guides in [`docs/setup/`](../../docs/setup). This
page is about the code.

```
task ──> plan_brain.py ──> task_loop.py ──> chains.py ──> actions.py ──> primitives.py
         voice_brain.py    check, run,      pick,         approach,       find, servo,
         planner.py:       retry, fold,     place in,     land, carry,    move, grip
         one plan          replan           next to,      release...          │
                                            put down                          │
                         arm.py (IK) / client.py (HTTP /v1) ──> the robot's executor
                                                               (30 Hz playback, watchdog, stops)
```

The skills have three layers: primitives (`primitives.py`: find, servo, move, grip), goals
(`goals.py`: what "done" looks like in an image), and actions and chains (`actions.py`,
`chains.py`), which hold no numbers of their own. Every number is in `params.py` with its
source (`SPEC`, `RULE`, `DEMO`, `CALIB`, `ROBOT`), or measured into `configs/<robot>/calib.json`
(`geometry.py`).

## Modules

All in `src/gemma_bot/brain/`:

| | |
|---|---|
| `plan_brain.py`, `voice_brain.py` | a typed or spoken task (the `plan-brain` and `voice-brain` commands) |
| `run_skills.py` | one chain on the robot, or repeated pick trials, without the planner (`run-skills`) |
| `planner.py`, `task_loop.py` | the plan (one 26B call, grammar-limited) and its run: check, retries, folds, replans |
| `chains.py`, `actions.py`, `goals.py`, `primitives.py` | the skills, by layer |
| `params.py`, `geometry.py`, `body.py`, `paths.py` | the numbers, the camera and arm model, what the robot has, which robot (`GEMMA_BOT_ROBOT`) |
| `arm.py`, `client.py` | the arm model and its motion planner; the executor's HTTP client |
| `gemma.py`, `vision.py`, `cameras.py`, `markers.py` | the model servers' client, looks and boxes, camera frames, ArUco markers |
| `runlog.py` | each run's folder in `runs/` (repo root, not in git): every event, frame and number |
| `calibration/` | scripts that measure a robot into `configs/<robot>/calib.json`; the demo extractor; the printable boards |
| `checks/` | one-off robot checks: the link (`check_link.py`), the front view with the arm carried, a marker, the voice recorder |

Shared with the executors, in their own packages: `gemma_bot.protocol` (the `/v1` paths and the
robot's description) and `gemma_bot.models` (SO-101 kinematics, joint angles, arm and base
constants).

## What a task can say

The planner writes `pick "x"`, `place "x" in|next_to "y"` and `put_down "x"`; the plan is
checked before anything moves, and other relations ("on the plate") are refused there.

| Step | Chain |
|---|---|
| `pick "x"` | find it (LeKiwi: look around with the front camera and drive it to the reach point), hover, roll the wrist to the object's long side, centre at 10 cm then 3 cm, land, close, lift (3 tries) |
| `place "x" in "y"` | carry at the hover height, approach the container, centre over it from one wrist look, lower to the release height, open |
| `place "x" next_to "y"` | carry, approach, line up beside it at 10 cm and 3 cm, land, open |
| `put_down "x"` | at the reach point: hover, lower until the held object is just above the floor (or meets it), open, back up |

A task that only picks ends holding the object. A failed step folds the arm, and the planner
replans from what's done and why it failed.

## Robot runs without the planner

```bash
uv run run-skills pick                 # the pick chain on the red block (approach first)
uv run run-skills place-in "red block" --to "paper cup"     # holding the brick
uv run run-skills trials "green brick" --n 5 --put-rolls=-30,60   # 5 picks, put back at those wrist rolls
uv run run-skills land                 # hover at the reach point, land, back up
```

## LeKiwi's calibrations (configs/lekiwi/calib.json)

### All of it in one run: calibration/calibrate_all.py

The arm's joint zeros and ranges, the cameras and the floor, with no one touching the robot
(Oct 30, 8.4 min). The arm needs no calibration to start from: a brand-new arm works too.

    uv run python -m gemma_bot.brain.calibration.calibrate_all --board-thickness 0.00125 --check-only   # no motion
    uv run python -m gemma_bot.brain.calibration.calibrate_all --board-thickness 0.00125

Before it:

- **The boards** placed as in [the camera calibration](src/gemma_bot/brain/calibration/CAMERA_CALIBRATION.md#board-placement).
  The floor board stays on the floor for the whole run. The front camera has to read it (the
  checks print how many corners: 15 or more is comfortable; under ~10 its view of it comes and goes):
  if not, move it nearer the robot.
- **The arm folded at rest** on the base, nothing within its reach; ~30 cm clear behind the robot,
  the floor clear to the side board.
- **The Mac awake and, best, plugged in.** The script holds a no-sleep assertion itself
  (`caffeinate -w`), but on battery a closed lid or low charge still sleeps the Mac: every
  request stops at once and the Pi aborts the arm on the lost heartbeat.
- **No web page open on the Pi** during the run: its two video streams load the Pi.

It runs: checks (no motion); the coarse calibration (each joint's two ends probed at a low
torque limit, `self_calibrate.py`); scenes and zero corrections until none is larger than its
spread over two scenes (`capture_cameras.py`, `solve_cameras.py --fit-offsets`); the cameras
written; three floor touches. The run's check: at each touch on the floor board, the jaw tips'
height against the board's top the cameras saw there, **PASS within 3 mm** (Oct 30: within 1.2 mm).
The summary and the calibration from before the run go to `runs/<time>-calibrate_all/`; put the
old one back with `calibration/self_calibrate.py --state runs/<time>-calibrate_all/self_calibration.json restore`.

**On the Pi**, the web service starts on a provisional calibration when the motors don't match
the saved file (or there is none) instead of LeKiwi's keyboard prompt, which a service can't
answer (it crashed and restarted in a loop). It does so with `--allow-uncalibrated` (in the
lekiwi-web unit file since Oct 30) and on its own whenever it has no terminal. `/v1/status`
reports `arm_calibration`: `calibrated` or `provisional`. The planner (`client.py`)
refuses to run on a provisional arm: run `calibrate_all.py` first.

### The parts

| What | Script | When |
|---|---|---|
| cameras (lenses, wrist mount, front pose, base turning centre, floor they see; joint zeros if needed) | `calibration/capture_cameras.py` + `solve_cameras.py` with the ChArUco boards: [setup](src/gemma_bot/brain/calibration/CAMERA_CALIBRATION.md); within `calibrate_all.py` | a camera moved, or an arm recalibration |
| floor height (where the jaws touch) | `calibration/calibrate_floor.py`; within `calibrate_all.py` | new floor or arm calibration |
| arm joint zeros and ranges | `calibration/self_calibrate.py` (bootstrap, probe, write, correct, restore), within `calibrate_all.py` | new arm, or zeros in doubt |
| jaw-tip offset (`gemma_bot.models.so101` JAW_TIP_OFFSET_M, 6.3 mm) | the SO-101 URDF's jaw meshes: the fixed jaw's tip past `gripper_frame_link` (stock parts; it was 9.7 mm, fitted, Oct 30) | gripper parts changed |
| front stop row (`front_camera` near_bottom: a brick at the reach point) | from `calibration/calibrate_front.py` (Oct 27; the script is otherwise superseded) | reach point changed |
| grasp target | `calibration/teach_grasp.py` (the owner's midpoint teach) | gripper or wrist camera changed |
| gripper opening (mm against angle) | `calibration/calibrate_gripper.py` | gripper recalibrated |
| demo values (open width, lift, release, place view) | `calibration/demo_extract.py` on a teleop demo (writes `configs/lekiwi/demos/`) | new demo |

Superseded by the camera calibration on Oct 30 and no longer read: the wrist image Jacobian
(`wrist_calib.py`), the descent model (`calibrate_descent.py`), the jaw rows (`calibrate_jaws.py`) and
the front camera's turn rate, range curve and horizon (`calibrate_front.py`). Their values stay in
`calib.json` for the record.

The arm's joint angles are (ticks - 2047) x 2pi/4096 from the homing tick (fixed Oct 27).

## Tests

```bash
uv run pytest -q -p no:cacheprovider                      # every test in the repo, from its root
uv run pytest -q -p no:cacheprovider packages/brain/tests/test_goals.py
```

| File | Covers |
|---|---|
| `test_geometry.py` | geometry, and the rules: every param names its source, no stray numbers above the primitives |
| `test_primitives.py` | find, move (in the web_server arm simulation), measured moves, settle, grip, base |
| `test_goals.py` | the goals, and servo converging with the true Jacobian off |
| `test_actions_chains.py` | land, lift, carry, look around, over a container, place checks, chain order |
| `test_task_loop.py` | the planner's plans, retries, replans, folds, against fake chains |
| `test_arm.py`, `test_vision.py`, `test_demo_extract.py` | IK and the Pi's checks, jaw geometry, demo keyframes |
| `test_voice_brain.py`, `test_robot_client.py`, `test_body.py` | voice (the microphone's loudness, unheard speech, read-back), the HTTP client, the robot's description |

Scripts that move the robot are never named `*_test.py` (pytest would run them);
`runs/` is not collected.

## LeKiwi's known limits (2026-10-30)

- Driven picks 5/5 in the last four batches (63-69 s each); the cup and next-to tasks work end
  to end (cup: 67.5 s). Small samples, not success rates.
- Place relations other than "in" and "next to" (on, left_of, ...) are refused by the plan
  check before anything moves.
- The fast model's box at 3 cm sometimes changes height between looks and the servo chases it.
- Choosing among several blocks by colour: the 26B chose the named one in 15 of 15 asks at
  0.4-0.5 m, 4 of 7 at ~1 m (hence the close-up looks). Touching blocks come back as one box (6
  of 6 asks), and close shades side by side (light and dark green) can't be told apart by the
  sampled colour after the choice. Keep blocks apart.
- The robot's web page streams both cameras at 15 frames/s (~1.4 MB/s, ~11 Mbit/s) while it's
  open; the brain itself moves ~40 kB/s from the Pi and ~11 kB/s to it during a task (status
  polls ~28 kB/s, frames 47 kB a look). Close the page during brain runs over Wi-Fi.
- The arm has 2-3 mm of play in its reach; servo steps correct it from the encoders.
- The place-in check is one front-camera look for the object on the floor: a miss hidden behind
  the container passes as placed.
- The Pi's power supply sags under load; give it a solid 5.1 V / 3 A supply. On Oct 28 the Pi
  ran at its temperature limit and the motor bus dropped (no status packets); restarting
  `lekiwi-web` brought it back.
