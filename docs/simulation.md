# gemma-bot in simulation: the SO-101 first

> **A design log.** It records the simulation's plan, phases and findings as they happened
> (Nov 2026), so parts are in the past tense of the work. Two things changed since: [LeRobot](https://github.com/huggingface/lerobot) was
> dropped on Nov 21, so "LeRobot's `FeetechMotorsBus`" and "LeRobot's `LeKiwi`" below are now
> [`gemma_bot.feetech.FeetechBus`](../packages/feetech/src/gemma_bot/feetech/__init__.py) and [`gemma_bot.lekiwi.robot.LeKiwi`](../embodiments/lekiwi/src/gemma_bot/lekiwi/robot.py), ported from it; and the
> simulation package is [`embodiments/sim`](../embodiments/sim) ([`gemma_bot.sim`](../embodiments/sim/src/gemma_bot/sim/__init__.py)), once `so101_sim`. To run the sim,
> see [setup/computer.md](setup/computer.md), section 9.

Status: phases 1-5 done (Nov 17). Phase 1: the arm and the wrist camera in [MuJoCo](https://mujoco.org/),
checked against the brain's models (`embodiments/sim`: [`model.py`](../embodiments/sim/src/gemma_bot/sim/model.py), [`render.py`](../embodiments/sim/src/gemma_bot/sim/render.py), tests).

Phase 5 done (Nov 17): [`tools/sim_trials.py`](../tools/sim_trials.py), the owner's command on seeded scenes, judged by
the truth, on its own executor (`so101-sim-server --port 8003 --no-recording`). 30 trials
(seed 1117, run `runs/20261117T221023-sim-trials`, ~27 min):

- **29 of 30 placed** (the brick's centre inside the bowl's rim and below it). The brain's own
  verdict agreed with the truth in all 30.
- **Picks held 29 of 30**, 28 on the first landing, 1 on a second; the brick pushed 1-8 mm on
  the table before it rose (the jaws closing it against the fixed jaw).
- **Places:** 1-9 centring looks (median 3); 2 retried after the place's check (once it didn't
  see the brick after the release, once not inside), both then placed. Off the bowl's centre
  5-44 mm (its radius 55).
- **Time:** median 51 s (42-105).
- **The one failure (trial 28):** the brick 13.8 cm out. The hover straight down over it needs
  the wrist flex past 94 deg, and the planner refused before moving. The desk's wrist flex ends at
  93.7 deg (its calibration), so the desk arm shares this limit: the nearest a pick starts
  straight down is ~14 cm.

The sim is now a place to try a skill change on tens of scenes before a robot run: start the
executor on 8003 and run `tools/sim_trials.py --n 30` (same seed, same scenes).

Phase 3 done (Nov 17): [Gemma](https://ai.google.dev/gemma) finds the rendered brick as it finds the real one
([`tools/sim_find_rates.py`](../tools/sim_find_rates.py), 20 seeded scenes from the hover, run `20261117T214052-sim-find`, on
its own executor at :8003 so the page's driving couldn't move the arm):

| | Sim (20 scenes) | Desk today (all wrist looks, searches included) |
|---|---|---|
| Brick, first sight (main) | 20 of 20, every box on the true centre | 45 of 53 found |
| Brick, tracked (fast) | 20 of 20 right | 288 tracked looks |
| Bowl in view | 3 of 8: all 3 clear of the jaws; missed all 5 under them | 13 of 17 found |
| Bowl out of view | 0 false sightings in 12 | |

The bowl's misses: in each, it lay under the jaws, which hid most of it (the desk's run 3 tonight,
`20261117T192731-plan`, showed the same). Clear of them, it was found every time. The scene's
look is good enough to build on; the bowl under the jaws is a limit the desk shares.

Phase 4 done (Nov 17): the whole task in the sim, 4 of 4 by the truth.

| Run | Brick -> bowl (m) | Result (truth) | Time |
|---|---|---|---|
| `20261117T212902-plan` | (0.21, 0.06) -> (0.17, -0.09) | in, 43 mm from the bowl's centre | 55 s |
| `20261117T213028-plan` | (0.18, -0.03) -> (0.19, 0.08) | in, 32 mm | 40 s |
| `20261117T213108-plan` | (0.23, 0.03) -> (0.16, -0.08) | in, 8 mm | 51 s |
| `20261117T213200-plan` | (0.16, 0.07) -> (0.22, -0.05) | in, 21 mm | 53 s |

`GEMMA_BOT_ROBOT=so101_sim uv run plan-brain "put the dark green block in the grey paper bowl"
--height "grey paper bowl=0.025"`, as on the desk (56-63 s there). Gemma found the rendered brick
and bowl with both models; the pick held on its first close every time.

What it took:
- **The servos fitted to the desk** ([`tools/sim_servo_fit.py`](../tools/sim_servo_fit.py), [`world.STIFFNESS`](../embodiments/sim/src/gemma_bot/sim/world.py)): the model's
  gains were ~77x stiffer than the desk's servos (0.4 mm short against 4-7). One number, the
  stiffness at 0.013 of the model's (its damping with it), matches the desk's I = 0 probe (run
  `20261117T162352`) to 1.1 mm RMS over 15 numbers. The joints' friction changed the fit by under
  0.05 mm, so it's the model's. Not reproduced: the desk's extra shortfall arriving from below.
- **The table measured by touches**, the desk's [`calibrate_floor.py`](../packages/brain/src/gemma_bot/brain/calibration/calibrate_floor.py) through the executor's
  contact watch: TCP 8.4 mm at contact (the CAD's fixed jaw tip is 6.3 mm below the URDF's TCP;
  on the desk the fitted joint zeros put the tips near it, -0.9 mm).
- **The jaws' collision shapes**: each jaw's mesh hull filled the space between the jaws (the
  fixed jaw's mesh is the whole gripper body), 13.6 mm into each other at every opening. Each jaw
  now collides as 5 mm convex slices along the approach axis.
- **Grip contacts**: MuJoCo's soft contacts scale with mass, and the 2.3 g brick went through the
  fixed jaw under the servo's squeeze. Stiffer contacts (solref 0.004) on the jaws and objects,
  elliptic cones: it stalls on the brick (bench test).
- **The gripper curve measured in the sim** ([`sim/calibrate.py`](../embodiments/sim/src/gemma_bot/sim/calibrate.py), closing on held boxes):
  11.4 mm at 6.5 deg, 15.8 at 9.9, 31.8 at 22.3, 47.8 at 35.2, 61.9 at 44.8; the desk's 7.5, 10.3,
  22.9, 34.7, 42.4. Empty, the sim's jaws close to their stop (0 deg; the desk's touch at 1.8).
- **The scene**: a 2x4 brick with studs and a thin-walled bowl (2.5 cm tall; 11 cm across by eye,
  not measured), red jaws, softer lights; [`configs/so101_sim/scenes/brick_bowl.toml`](../configs/so101_sim/scenes/brick_bowl.toml); sim-only
  routes `GET /v1/sim/truth`, `POST /v1/sim/place`.

Open: the fixed jaw's image position (`wrist_jaws`, [calibrate_jaws.py](../packages/brain/src/gemma_bot/brain/calibration/calibrate_jaws.py)) needs 10 sim frames of its
tags (4 so far); the bowl's real diameter; the from-below shortfall.

Phase 2 done (Nov 17): [`so101-sim-server`](../embodiments/sim/src/gemma_bot/sim/server.py) (port 8001) is LeKiwi's executor on [`SO101Sim`](../embodiments/sim/src/gemma_bot/sim/robot.py), the
desk robot class with [`SimBus`](../embodiments/sim/src/gemma_bot/sim/bus.py) (LeRobot's FeetechMotorsBus, its four transfers answered by six
emulated STS3215s) and [`SimCamera`](../embodiments/sim/src/gemma_bot/sim/camera.py) (rendered on its own thread) on one [`SimWorld`](../embodiments/sim/src/gemma_bot/sim/world.py) (MuJoCo, real
time, its own thread). [`configs/so101_sim/`](../configs/so101_sim) holds the brain's side (the desk's values, the
executor at :8001, the camera without distortion).

Phase 2 findings:
- LeRobot connects without a prompt: the sim writes itself an ideal calibration (no homing offset,
  each range symmetric about tick 2047, the URDF zero) and its servos' registers hold it.
- The motors report LeRobot's -100..100 range units, as the desk's; the executor's degrees come
  from the calibration ([`JointAngles`](../packages/models/src/gemma_bot/models/joint_angles.py)), and match the world's joint angles.
- The brain's [`Arm`](../packages/brain/src/gemma_bot/brain/arm.py) moves it through the executor: to the hover at three spots and back to rest,
  the TCP within 0.4 mm of the command. The real arm holds 8-11 mm short at P = 16 (Nov 16
  descent probe): the model's servo fit is much stiffer. Phase 4 fits it to the desk's numbers.
- Contacts between the arm's own links are off (their convex hulls overlap when folded); the
  shoulder lift's limit is widened to +/-105 deg, so the arm lies at the desk's -101.4 deg rest.
- The sim's `config.cameras` stays empty, so on the Mac the executor never matches the real USB
  camera's controls to the simulated one.

Phase 1 findings:
- The model's meshes (~16 MB, each over the repo's large-file limit) aren't in git: `model.fetch()`
  downloads TheRobotStudio's commit [`a758567`](https://github.com/TheRobotStudio/SO-ARM100/tree/a758567) once into `~/.cache/gemma-bot/so101_model/`.
- The arm's TCP agrees with [`so101_kinematics`](../packages/models/src/gemma_bot/models/so101_kinematics.py) to 0.003 mm at 50 random poses. The MJCF's
  `gripperframe` site is turned 90 deg about y from the URDF's `gripper_frame_link`; the camera is
  placed from the brain's TCP frame, not the site.
- The wrist camera (the desk's [`calib.json`](../configs/so101_desk/calib.json) K and T_tcp_cam, rendered as a pinhole, no
  distortion) puts a 2 mm dot within 0.9 px of the brain's projection. MuJoCo's principal point
  offset has the opposite sign to OpenCV's (the wrong sign put it 32 px off).
- The desk arm lies at shoulder lift -101.4 deg, 1.4 deg past the model's +/-100 deg limit:
  widen it in phase 2, or the physics will push the folded arm.

## Goal

Run the same brain, the same planner and the same skills against a simulated SO-101 on a
table, with a brick and a bowl. A sim run should be like a desk run, except that nothing can
break, scenes can be reset in a second, and success can be checked against the real state of
the world. Uses:

- Try a skill change on tens of seeded scenes before a robot run. It doesn't replace the
  robot test; it filters what reaches it.
- Reproduce a failure: the same scene, the same seed.
- Measure, not just watch: ground-truth poses for "where did the brick end up", "how far off was
  the landing", "did the contact watch fire at the table".
- Later: LeKiwi's base, randomized scenes, runs in parallel.

## The system today (what the sim has to fit into)

```
  brain (Mac)                                executor (Pi for LeKiwi, Mac for the desk arm)
  ──────────                                 ────────────────────────────────────────────────
  plan_brain / run_skills                    gemma_bot.executor.server  (FastAPI, /v1, web page)
    task_loop → planner (Gemma 26B :8081)      │
    chains → actions → primitives (Skills)     ├─ auto_control.AutoController
      Arm: IK, trajectories (models/)          │    validates every command (reach, speed,
      Geometry: camera model (calib.json)      │    joint limits), runs trajectories, contact
      find: Gemma boxes (:8081, :8082)         │    watch ("held up"), gripper hold
    client.Robot  ── HTTP /v1 ──────────▶├─ robot_bridge.RobotBridge
      describe, cmd, status, frame/{role}      │    30 Hz loop: get_observation → targets →
                                               │    send_action; camera recovery; calibration
                                               └─ a Robot (embodiment.make_robot)
                                                    LeKiwi, or so101_desk.SO101Desk:
                                                    FeetechBus (STS3215 servos, ticks)
                                                    + OpenCV cameras
```

The brain only meets the executor through `/v1`. Inside the executor, everything above the
LeRobot `Robot` is the same for LeKiwi and the desk arm: the desk executor is LeKiwi's server
started with a different `Embodiment` ([`so101_desk/server.py`](../embodiments/so101_desk/src/gemma_bot/so101_desk/server.py)). The `Robot` is the narrow part:
`connect`, `get_observation` (joint positions, loads, speeds, temperatures, camera frames),
`send_action` (goal positions) and its `bus` (calibration, gains).

## Where the simulation plugs in

**Recommended: below the robot class, at the motor bus and the cameras.** A new embodiment,
[`embodiments/sim`](../embodiments/sim), works like `so101_desk`:

```
  so101-sim-server = gemma_bot.executor.server  +  Embodiment(name="so101_sim", make_robot=…)
                                                   │
                                                   └─ SO101Sim(SO101Desk)
                                                        bus     = SimBus      (the STS3215s, in ticks)
                                                        cameras = {"wrist": SimCamera}
                                                        both read from one MuJoCo world, stepped
                                                        in real time on its own thread
```

- **[`SimBus`](../embodiments/sim/src/gemma_bot/sim/bus.py)** stands in for `FeetechMotorsBus` at its register level: `Goal_Position`,
  `Present_Position`, `Present_Load`, `Present_Temperature`, `Torque_Enable`, `P_Coefficient`,
  `I_Coefficient`, the homing offset and the limits. LeRobot's own normalization and
  calibration code then runs as it does on the real arm, so degrees, the calibration file and
  `write_arm_calibration` behave the same. Each joint is a [MuJoCo](https://mujoco.org/) position actuator, with a gain
  and a force limit fitted to an STS3215. That makes the gap between commanded and measured
  positions, which the contact watch reads, come out of the physics rather than being faked.
- **[`SimCamera`](../embodiments/sim/src/gemma_bot/sim/camera.py)** renders the wrist camera offscreen at 640x480, 30 fps, with the intrinsics and
  mounting from the desk arm's `calib.json`, and gives the same `read_latest()` as LeRobot's
  `OpenCVCamera`.
- **Everything above is unchanged:** [`RobotBridge`](../packages/executor/src/gemma_bot/executor/robot_bridge.py), [`AutoController`](../packages/executor/src/gemma_bot/executor/auto_control.py) with its safety checks and
  contact watch, the web page, `/v1`, and the whole brain. The brain runs with
  `GEMMA_BOT_ROBOT=so101_sim`.

Other places it could plug in, and why not those:

| Where | What it would be | Why not first |
|---|---|---|
| At `/v1`: a fake executor | a small server that answers `/v1` from MuJoCo | it skips `AutoController`: the validation, trajectories and contact watch, which are where many real failures come from |
| At the serial port: a fake STS3215 | a simulated servo answering the [Feetech](https://www.feetechrc.com/) packet protocol | the most faithful, but much more work for little gain over `SimBus` |
| Inside the brain: a `Skills` without a robot | the skills calling MuJoCo directly | the brain would no longer be the real brain |

## Simulation tool: MuJoCo (recommended)

| Tool | On this Mac (Apple silicon) | Fit |
|---|---|---|
| **[MuJoCo](https://mujoco.org/)** (`pip install mujoco`) | native wheels, offscreen rendering works on macOS | good contact and friction for small-object grasps; deterministic; fast; Python first; an SO-101 model exists |
| PyBullet | works | contact for grasping is weaker; the project is barely maintained |
| Isaac Sim / Isaac Lab | no: needs an NVIDIA GPU on Linux | photoreal, but not on this machine |
| Genesis | partly (Metal) | new, moving fast; worth a look later |
| ManiSkill / SAPIEN | limited on macOS (Vulkan) | strong for RL benchmarks, not needed here |
| Gazebo | yes, with effort | built around ROS, which gemma-bot doesn't use |

Why MuJoCo:

- It runs natively on this Mac, including offscreen rendering for the wrist camera.
- Its contact model handles the grasp that matters here, a 15.8 mm brick between the jaws.
- The model already exists. [`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100) ships the SO-101 as MJCF and URDF
  (`so101_new_calib`). [`packages/models/so101_kinematics.py`](../packages/models/src/gemma_bot/models/so101_kinematics.py) was taken from that same URDF, so
  the sim's arm and the brain's kinematics start from one source. Phase 1 checks they agree.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100) and [LeRobot](https://github.com/huggingface/lerobot)'s sim environments build on the same arm, so there are worked
  examples.
- [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), MuJoCo on JAX, can run many scenes at once later, without changing the model.

The limit is rendering realism. The main risk in this project's sim is whether Gemma finds
objects in rendered frames the way it does in real ones. MuJoCo's renderer is plain but has
textures and lights, and Phase 3 measures this before anything else is built on it.

## The scene

- **Table:** a plane with a wood texture, at the height the desk calibration gives.
- **Dark green 2x4 brick:** 31.8 x 15.8 x 11.4 mm (as [`i_gain_trials.py`](../tools/i_gain_trials.py) uses), about 2.3 g,
  dark green, with studs (a mesh) so it looks like a brick to Gemma.
- **Grey paper bowl:** a thin-walled cup mesh, 2.5 cm tall, off-white with a green stripe like
  the real one.
- **Scene file:** [`configs/so101_sim/scenes/*.toml`](../configs/so101_sim/scenes): the objects, their poses or a random
  range for each, the lighting, and a seed.
- **Sim-only routes, offered only by the sim:**
  - `POST /v1/sim/reset {scene, seed}`: a new scene, with the arm at rest.
  - `GET /v1/sim/truth`: every object's pose.

  The description says the robot is simulated (`sim: true`), so the brain and tools can ask for
  these. The skills never use them: they're for setting up and judging runs.

## The brain's side

- [`configs/so101_sim/robot.toml`](../configs/so101_sim/robot.toml): the desk's values, with the executor at its own port (8001),
  so the sim and the desk arm can run side by side.
- [`configs/so101_sim/calib.json`](../configs/so101_sim/calib.json): the camera model written from the MuJoCo model itself, so it's
  exact, not fitted.
- `floor_touches.json`: the table's height, taken from the model. (As built, there is no such file:
  the height is `floor_tcp_z_m` in `calib.json`, measured with `calibrate_floor.py` as on the desk arm.)
- No code changes in the skills. Anything sim-specific goes through the description, as with
  `has_base` today.

## Phases

1. **The arm:** add `mujoco` (a dependency of [`embodiments/sim`](../embodiments/sim) only). Bring in the SO-101
   MJCF with its meshes (Apache-2.0, noted in the repo). Check its forward kinematics against
   `so101_kinematics` at 50 random poses (expect under 1 mm), and add the wrist camera at the
   desk's measured mounting. Done when a script moves the arm through poses and saves rendered
   wrist frames.
2. **The executor:** `SimBus`, `SimCamera`, `SO101Sim`, and the [`so101-sim-server`](../embodiments/sim/src/gemma_bot/sim/server.py) entry point,
   with the physics on its own thread. Done when the web page shows the rendered wrist feed,
   the gamepad and joint commands move it, and the existing executor tests pass against it.
3. **The scene, and whether Gemma sees it:** the table, brick and bowl, the scene files and the
   sim routes. Run the brain's `find` on 20 rendered scenes. Done when the brick and bowl are
   found and boxed as reliably as in real frames. If they aren't, improve textures and lights
   before going on.
4. **Skills in sim:** `run-skills reach`, `pick`, and the bowl place, then `plan-brain "put the
   dark green block in the grey paper bowl"`. The STS3215 gains and force limits are fitted to
   two things measured on the desk: the 8-11 mm hold-short at P = 16, and the contact watch's
   free gap.
5. **Trials with ground truth:** [`tools/sim_trials.py`](../tools/sim_trials.py). Seeded scenes, the task, and pass/fail
   from `/v1/sim/truth` ("brick inside the bowl's rim"), plus the landing errors. Done when
   tens of runs go overnight and give a table.
6. **Later:** LeKiwi (the omni base and the front camera), randomized lighting and textures,
   faster than real time, MJX.

## Verification at each step

- Phase 1: the forward-kinematics check is a pytest.
- Phase 2: the executor's existing protocol tests run against the sim robot as well as the mock.
- Phase 3: the find rates on rendered frames, compared with real frames of the same objects.
- Phases 4-5: the sim's success rate and failure kinds, compared with the desk's on the same
  tasks. Where they disagree, the sim is wrong until shown otherwise.

## Open questions for the owner

- Should sim runs ever run faster than real time? The executor's timing (the heartbeat,
  trajectory timing, the 30 Hz loop) uses the wall clock. Real time first keeps it unchanged;
  faster would need a sim clock through the executor.
- How far to go with realism: plain textures, or photographed ones (the real brick, bowl and
  table)?

---

# LeKiwi in simulation (plan, Nov 17)

Status: phases 1-3 done, phase 4 started (Nov 17-18). The desk arm's sim (above) is the template:
the same seam, tools and judging, plus a base and a front camera.

Phase 4, first runs (Nov 18, night; the owner away):
- **[LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)'s servos fitted** to its own centring looks ([`tools/sim_servo_fit.py --robot lekiwi`](../tools/sim_servo_fit.py),
  561 looks over 15 runs: 5.5 / 4.9 mm short in x / z at the hover): stiffness 0.025 of the model's
  ([`robot.LEKIWI_STIFFNESS`](../embodiments/sim/src/gemma_bot/sim/robot.py)), RMS 0.66 mm; about twice the desk's (7.4 V against 12 V).
- **The floor** by [`calibrate_floor.py`](../packages/brain/src/gemma_bot/brain/calibration/calibrate_floor.py) again: TCP -0.1002 m at contact (the robot's -0.1014).
- **The gripper curve** now to 70 mm (the ball needs 66). An 81.1 mm box stalled at the 70 mm
  box's angle: it caught on the gripper's body, so it isn't a measurement.
- **`run-skills pick "tennis ball"`, driven:** approach, line-up, plan (round, 63.7 mm), align,
  centring, land, close, lift: held.
- **`plan-brain "grab the tennis ball and put it into the box"`** (run `20261118T002843-plan`): the
  pick held, the marker approach drove 19 cm and backed off 1.5 cm (the wheels' 6%, as on the
  robot), the box measured 11.3 cm by its marker. Then the ball fell from the jaws as the arm rose
  and tilted to the place's hover, landed in front of the marker, and the place stopped: "lost the
  box's marker". That pick had closed at 48.7 deg (68.6 mm by the curve), wider than the ball;
  the robot's own close on the ball reads 44.0 deg, its 64.5 mm. A bench grasp with the ball
  centred closes at 46.6 deg and holds through a lift (the fixed jaw at the ball's equator, the
  moving jaw 13 mm above it). Open: why that pick met the ball off centre, and whether a quick
  tilt with the moving jaw above the equator should drop it. The ball then rolled 1.6 m: MuJoCo had
  no rolling resistance (fixed: condim 6, 1 mm).
- **`run-skills trials "red brick" --n 5 --back 0.40`** (run `20261118T003257-skills-trials`): 3 of
  5 (the robot: 5 of 5). After trial 3's put-down the brick lay on its side, and trials 4 and 5
  closed past it: the desk's open item "a brick on its side isn't picked", reproduced; but the
  sim's put-down tipping it over isn't the robot's (5 of 5 stayed upright). Open.
- **`plan-brain "pick the red brick and put it into the paper bowl"`** (run `20261118T003840-plan`):
  placed, 8 mm from the bowl's centre by the truth. On the way a base move timed out ("wheels
  slipping or blocked?") and the retry placed it: the CAD chassis likely touched the bowl. Open.

Phase 4, the sim-only failures (Nov 18, morning):
- **The truth tells more:** each object's tilt (deg from upright; on its side 90), and the TCP and
  both jaw tips (`/v1/sim/truth` "jaws"), to judge a grasp against the object. A base that goes
  under 30% of its command for 0.5 s logs what the robot touches ([`world.robot_contacts`](../embodiments/sim/src/gemma_bot/sim/world.py)).
- **The brick's put-down doesn't tip it:** 20 more trials (runs `20261118T072508`, `T073036`), 20
  of 20, the brick never over 4 deg on the floor. Last night's brick on its side (frames: trials 4
  and 5) wasn't seen again; the put-down lets go with its bottom ~12 mm up and it lands flat.
- **The gripper as the robots' own:** it held at full load (917-1000) where the robot's read
  492-496. [LeRobot's SO-101 setup](https://huggingface.co/docs/lerobot/so101) writes Max_Torque_Limit 500 to the gripper ("to avoid
  burnout"), and both robots' loads stop at 500 (the ball at 45 units). Below it the load is 46.6
  per range unit of error over 152 stalled grips in 40 runs (IQR 46.6-46.7); the arm's fit had
  given the gripper 74 (desk) and 143 (LeKiwi). Now [`bus.GRIPPER_TORQUE_LIMIT`](../embodiments/sim/src/gemma_bot/sim/bus.py) and
  `world.GRIPPER_LOAD_PER_UNIT`: the brick held at load 399-400, 15.0 mm (the robot 15.7), 5 of 5
  (run `20261118T074211`). The gripper curve re-measured with them ([`calibrate.py`](../embodiments/sim/src/gemma_bot/sim/calibrate.py), within 0.3 deg).
- **The jaws open as wide as the robot's:** the sim's curve stopped at 70 mm (an 81.1 mm box
  caught under the moving jaw's arc), so the brain opened 70 mm for the 64.5 mm ball (the robot:
  81.1), a jaw landed on it, the close stalled at 69.5 mm, and the ball rode on the jaw's edge until
  the base's turn flung it (run `20261118T074747`). Widths from 61.9 mm are now spheres held as the
  pick holds a ball (61.9: the box 45.1 deg, the sphere 45.9): 81.1 mm at 61.2 deg.
- **The base "blocked" with the ball** (run `20261118T075404`): the ball had fallen out on the turn
  and the chassis pushed it against the box (11-15 N, the new log). Not the chassis on the bowl
  either, probably; small sideways moves in open space all finish (0.3-1.2 s).
- **Open: the ball's aim.** With the truth at the landing (`grasp_track`, 5 picks from 5 spots,
  runs `20261118T081039`-`T081336`): the jaws 86.6 mm apart, the ball's centre 27-34 mm from the
  fixed tip along their line (centred: 43) and 10-14 mm across it; 4 of 5 the fixed jaw landed on
  the ball (4.0-5.0 cm up), the fifth closed off centre (55.5 mm). Two causes, measured with the ball
  set in place by the truth and boxed by Gemma at the last look:
  - the sim's arm sags as fitted to the robot's (TCP 5.6 mm back, 5 mm low, 1.9 deg tilted at the
    look): with no teach the brain aims by the camera model (no sag), and Gemma's box sits ~25 px
    from where the model projects the true ball;
  - across, the aim depends on the outline's height: right at the ball's middle (32 mm), 4.5 mm off
    at the robot's 42 mm, 7 mm at the sim's 46 mm (the sim's front profile reads 43-51 mm, the
    robot's 40-43). Along, it aims 4-5 mm into the fixed jaw at any outline height.
  A teach in the sim ([teach_grasp.py](../packages/brain/src/gemma_bot/brain/calibration/teach_grasp.py), the brick set between the jaws by the truth) improved the
  ball's across (4.6-8.9 mm) but put the bricks under the fixed jaw: 0 of 5 (run
  `20261118T082403`), so it's not kept. Both biases may be the robot's too (its Nov 15 ball landings
  met the top at 5-6 cm): a question for the brain's round-object aim, not the sim.

Step 2, the replay and the cameras (Nov 18, late morning):
- **[`tools/sim_replay.py`](../tools/sim_replay.py)** replays a real run in the sim:
  - **The commands:** every base move as asked, every arm goal (a landing as a contact-stop move),
    the gripper opened for the landing, closed where the run closed it, opened after a release.
    The wrist roll isn't logged, so it follows `AngleGoal`'s step.
  - **The views:** at each of the run's frames, the sim's frame from that camera, boxed as `find`
    boxes it (the same model and prompt; wrist boxes snapped), against the real box.
  - **Anchored, by default:** before a look, the object is set down where the real box puts it.
    The real frame's pixel is cast with the real lens from where the simulated camera is
    (`/v1/sim/truth` now gives each camera's pose), and a brick is turned until its measured
    angle is the real one. A box's offset is then the sim's camera, arm and rendering, not the
    base's drift (`--open-loop` keeps that in).
  - **Also compared:** the measured TCP at each servo step, each base move's odometry, each
    close's width and load, each landing's contact, and each frame's light and colours.
    `runs/<t>-sim-replay/`: `summary.md`, `replay.json`, and side-by-side frames.
- **First replay, run `20261117T195617-plan`** (the red brick into the paper bowl; replay
  `20261118T101906`):
  - **Geometry and odometry:** brick boxes within 5-10 px; the base moves' odometry within
    0.4 deg and 1 mm; the close 15.1 mm at load 400 (the robot's 15.7 at 496).
  - **The light:** the sim's wrist frames were brighter (mean L* 54.5 vs 32.6), twice as
    saturated, yellow where the real ones are slightly blue, and less noisy.
  - **The bowl filling the wrist view:** boxes 35-45 px off.
- **The real lenses** (`model.lens`):
  - **How:** MuJoCo draws a pinhole, so each camera renders a wider pinhole view (about 870 x 650
    px, the same focal lengths) and is remapped through the real distortion (k1 -0.42 to -0.45)
    into the 640 x 480 frame. The corners move about 100 px.
  - **The sim's `calib.json`s** now carry the real `dist`. The front camera's reach point is
    projected again through the lens: u 0.549, v 0.7091 (0.5495 and 0.7129 by the pinhole).
  - **Tests:** floor and table dots near the frame's edge land within 1.5 px of the brain's
    projection, where the pinhole is 20-40 px off.
  - **The bowl's boxes didn't move:** in the sim Gemma's rim box stops at the jaws where the real
    one runs under them, and the real camera darkens the frame when the white bowl fills it.
- **The sensor** ([`camera.Sensor`](../embodiments/sim/src/gemma_bot/sim/camera.py), LeKiwi's cameras only): grey-world white balance, auto
  exposure, noise, as the real cameras run with auto exposure and white balance on.
  - **Measured over 414 front and 309 wrist frames** of LeKiwi's runs (Nov 14-17), against the
    sim's 553 and 351 (Nov 17-18):

    | | real front | sim front | real wrist | sim wrist |
    |---|---|---|---|---|
    | mean L* | 37.8 | 43.0 | 39.7 | 51.6 |
    | saturation (HSV, 0-255) | 40.1 | 39.6 | 39.9 | 67.0 |
    | b* (+ is yellow) | -1.4 | +6.3 | -3.4 | +7.6 |
    | noise floor (the flattest tenth of 16 px tiles) | 0.66 | 0.0 | 0.82 | 0.66 |

  - **The exposure's target** is the real median mean L* (37.8 front, 39.7 wrist). The noise
    (sd 4 front, 3 wrist, before the executor's JPEG at quality 80) meets the real noise floor.
  - **No saturation step:** the replayed frames' remaining gap (wrist 32 vs 26) is the floor's
    colour, not the sensor's. The sim's red brick is already more saturated than the real one
    (L*a*b* chroma 45 vs 37) and yellower (b* 25-32 vs 7-8): the materials, by eye so far.
  - **Replayed again** (`20261118T104412`):
    - Gemma found everything the robot found (front 7 of 7, wrist 11 of 11).
    - The boxes' centres are within 3-5 px (median), the brick's 1-2 px once its angle is fitted.
    - The front frames' light is within 4 L* and 2 saturation of the robot's.
- **Two more replays:**
  - **The tennis ball into the box** (`20261117T193723-plan`; replay `20261118T103901`):
    - The front boxes sit 7-12 px high and about 10% small.
    - The wrist boxes are 20% narrow: the colour snap cuts off the ball's shaded side.
    - In the wrist frames the sim's ball reads L* 32-38 against the robot's 60-71: the sim's
      floor is too light next to it, so the exposure darkens the ball with it.
    - The close: 66.2 mm at load 419 (the robot's 64.5 at 500).
  - **The brick into the bowl, the far-sighting run** (`20261117T194802-plan`; replay
    `20261118T104002`):
    - The robot found the brick or bowl in 17 of 34 front looks, and the sim found all 17.
    - The sim also found 8 of the robot's 17 misses. In those the robot faced a cluttered corner
      (cables, a power supply, a bag) with the brick out of view, while the sim's room is open,
      its brick where it was last set down. A miss can't be anchored: it shows the room, not
      Gemma.
- **The materials and the light** (Nov 18, midday; [`tools/sim_look_fit.py`](../tools/sim_look_fit.py), offline, 17 s):
  - **The real targets:** every wrist and front find with a box in LeKiwi's runs (Nov 5-17):
    each object's brightness over the floor's around it, and its L*a*b*. The sim's side is the
    same measures on the same kind of views, rendered through the lens, the sensor and the JPEG,
    the box from the object's own pixels.
  - **The light:** the owner's ceiling has several lights. The room now has a 2 x 2 grid of
    ceiling lights over the whole room (2.4 m up, +/-0.75 m), each casting its shadow, plus
    ambient (0.6 to the lights' 0.45), and no headlight at the camera. Lights straight over the
    start put the arm's shadow on the ball under the wrist camera. Each shadow-casting light
    costs ~10 ms a frame (one 17 ms, four 37 ms, six 60-70 ms), so four.
  - **The colours** start from the robot's object over floor in display RGB, the floor grey.
    The ball and the brick are then scaled 1.25x and 1.08x for their own shapes' shading
    ([`model.py`](../embodiments/sim/src/gemma_bot/sim/model.py) note at ROOM_AMBIENT; [`room.toml`](../configs/lekiwi_sim/scenes/room.toml) for the brick and the bowl, so the desk's
    scene is untouched):

    | brightness over the floor's | robot | before | now |
    |---|---|---|---|
    | wrist: tennis ball (210 finds) | 1.48 | 1.11 | 1.55 |
    | wrist: red brick (61) | 0.72 | 0.56 | 0.70 |
    | wrist: paper bowl (6) | 1.32 | 1.10 | 1.35 |
    | front: tennis ball (171) | 1.17 | 1.01 | 1.37 |
    | front: red brick (43) | 0.53 | 0.34 | 0.55 |

    The wrist's brick now reads L*a*b* (29, 40, 10) against the robot's (30, 41, 10); the
    ball's b* 18 against 15 (it was 28).
  - **Replayed** (`20261118T111534`, `T111640`, `T111829`):
    - Gemma found every object the robot found that the replay sets down: front 28 of 28 (the
      shoe box isn't set down), wrist 25 of 25.
    - The colours are within a few L*a*b* units, apart from the paper bowl's outside seen from
      the front (L* 26 on the robot, 47 in the sim: its printed, shaded side).
  - **Still open:**
    - **The wrist's ball boxes are 20% narrow.** The snap of the ball's true outline keeps 94%
      of its width at any ambient share, so most of the gap is Gemma's own box on the rendered
      ball.
    - **The paper bowl** (done, Nov 18 afternoon): tapered as the robot's front camera sees it
      (run `20261117T194802-plan`, frame 054, by eye: the base 0.80 of the rim, 7.6 cm), its
      green band low (centred 0.36 of the height up, 0.17 of it tall, half the body's
      brightness): `bowl_xml`'s `base_diameter` and `band`. Its fitted colour hadn't reached the
      model (an RGBA string read as no colour; it was drawn in the default). Now the bowl reads L*
      39 from the front (the robot 26, was 47) and 45 from the wrist (45). Replayed
      (`20261118T132241`): the clearest front box within 2-3 px of the robot's; the others within
      ~10% in width.
    - **The room's clutter** (step 4: the owner's photos).
- **The arm: the robot's servos have hysteresis, the sim's don't.** By the measured joints at
  the front approach's servo steps, LeKiwi's TCP ends 7.5 mm low after a move up (52 steps) and
  2.9 mm after a move down (20); x -6.9 and -0.7 mm. The sim's is 4.2 low either way (x -0.9).
  The first hover after a lift from the floor shows it most: the `sag` the carry measures is 12.0
  mm on the robot (47 carries, the 2 g brick and the 57 g ball alike) and 5.6 in the sim (52). The
  replay shows the effect: the carry's raised goal leaves the sim's TCP 8.5 mm over the robot's.
  Next for the arm: the servos' dry friction (`world` `friction_nm`, the model's 0.052 N m) and
  stiffness fitted together to the up and down errors.

The arm's friction and response (Nov 18, afternoon; not settled):
- **Backlash outside the encoders: none seen.** Between consecutive wrist looks at a still object
  (125 pairs, ~8.5 mm moves), the camera moved as the encoders said (1.06x); on reversals 1.19x
  (17 pairs), more rather than the less hidden play would give: the wrist's tilt flipping, which
  the encoders see.
- **The robot's numbers, re-read from its runs only** (Nov 5-17; the sim's own runs had been
  mixed in): arriving at the hover from above, 4.9 mm low (307 looks); by a small raise, 7.3 (8);
  by a move down, 2.6 (5).
- **The carry's 12.4 mm sag is read while the arm is still moving.** The executor calls an arm
  move done once every joint is within 3 deg ([`auto_control.SETTLED_DEG`](../packages/executor/src/gemma_bot/executor/auto_control.py)), about 12 mm at the
  reach point, and the carry reads the height 21 ms later.
- **The robot's arm is slower to follow than the sim's.** On a landing's last centimetres at 2
  cm/s, the Pi's contact watch sees it start following after 0.46 s (45 landings) and then 4.7 mm
  above the command. The sim: 0.24 s and -3.5 (83).
- **MuJoCo's joint friction creeps** at its default softness: 0.5 N m's up/down split at the hover
  was gone within 5 s, so the desk's fit saw friction change nothing. `world` now holds the arm's
  friction hard (`FRICTION_SOLREF`, `FRICTION_SOLIMP`) and can give it a breakaway value at rest
  (`breakaway_nm`).
- **Fitted** (`tools/sim_servo_fit.py --robot lekiwi`, the moves as the executor runs them):
  - Friction, sliding and breakaway, makes things worse (RMS 3.2-3.4 mm vs 2.5 without).
  - Damping, as a servo time constant of 0.3 s, brings the landing's gap to +0.7 mm, but leaves
    the lift's read at 6.3 mm low.
  - None of the defaults changed: `LEKIWI_STIFFNESS` 0.025, the model's friction.

Phase 5, first batches (Nov 18, afternoon; [`tools/sim_lekiwi_trials.py`](../tools/sim_lekiwi_trials.py), judged by the truth):
- **The runner:** the robot back at the room's middle, the room reset, the task's two objects at
  seeded spots, a seeded light (`POST /v1/sim/light`: the four lights moved up to 0.5 m, their and
  the ambient share within +/-1/3, each camera's exposure target within the robot's 31-42 L*),
  then [`plan-brain`](../packages/brain/src/gemma_bot/brain/plan_brain.py) with the owner's command. It watches the moved object (when it left the floor,
  where it came down) and keeps the end positions.
- **Results:** mixed, half far (`20261118T133232`): 0 of 10. Near only (`20261118T144204`): 2 of
  10, both brick into bowl. Ball only, near (`20261118T151956`): 2 of 5. The same five ball trials
  after the fixes below (`20261118T175209`, Nov 18 evening): **4 of 5**, the brain's verdict right
  in all 5, no ball lost from the jaws; the one miss the stuck approach (below).
- **The sim's faults found:**
  - The bowl's fitted colour, applied at last, made its outside the floor's brightness (L* 39 vs
    40): Gemma lost it past 0.6 m (0 of 4; 7 of 8 before). Its outside now has its own colour,
    fitted to the front camera (0.66 of the floor's L*, the robot's 0.64); still against the sim's
    bright white walls, where the robot's room is dim and cluttered (step 4).
  - **The ball crept out of the jaws** (2-3 of 5 ball trials, 12-17 s after the pick; the
    robot's ball carries held: 2 in plan runs, 5 of 5 trials). Not the turns: a ball height watch
    on a pick (run `20261118T174456-skills-pick`; the owner watched it) showed it sliding down
    through the jaws while held still, out 3.6 s after the pick. MuJoCo's soft contact creeps under
    a steady load, as the joints' friction did. A softer ball (felt) only made it slip more. Fixed
    by MuJoCo's no-slip pass (`model.GRIP_OPTION` `noslip_iterations` 3; bench: 4.2 mm in 10 s
    without, 0.0 with; a step 104 -> 527 us, 3.8x real time). The pick then: held 40 s after, the
    jaws at 44.6 units and load 479 (the robot's 44.3, 500).
  - **The moving jaw drawn cut open:** MuJoCo's near clipping plane is 0.01 of the model's extent,
    6.2 cm in LeKiwi's room, nearer the wrist camera than the moving jaw (the owner saw it).
    `model.NEAR_M` 5 mm. Every LeKiwi wrist frame before (replays, trials, picks) had the cut jaw.
  - **The camera's own body in the front view:** with the near plane at 5 mm, the CAD's
    `Camera-Model-v3` (the front camera itself; the simulated camera inside it) filled the top
    right (the owner saw it). Left out of the chassis; no chassis part in the front view now.
  - Harness: objects 1.17 m out pressed the arm into the 3 x 3 m room's wall (now 1.0 m at most); a
    timed-out brain left running (now its process group is stopped, and each trial waits for the
    executor to be idle).
- **The brain's, for later** (they would happen on the robot too):
  - The place doesn't check the grip before its release, and its check after counts "not on the
    floor near" as in: a ball dropped in the carry made 3 false successes.
  - A remembered sighting that is wrong (the red brick boxed as the ball and as the box, run
    `20261118T134126-plan`) or gone traps the approach: done by the odometry, it re-looks from
    there 8 times, three times over, without looking round.
  - The pick refused when the brick's roll lands past the wrist's limit (161.3 deg; limit 162.8):
    the brick is symmetric, so the roll the other way would do (run `20261118T151004-plan`).
  - The ball's aim met the ball at 5-6 cm (open item 4 again, run `20261118T151957-plan`).
  - The executor saw every drop ("gripper hold: dropped", its hold watch) and the brain didn't
    ask: the place's grip check could read it.
  - A dark background behind the ball spoils its side profile: in front of the black shoe box its
    widest band read up to 61 mm (on the floor and wall, 45-46; the robot's 42), and the aim,
    projected at that height, put the fixed jaw onto the ball (runs `20261118T172454-skills-pick`,
    `T172915`; the sim's modelled grasp target is right: the fixed jaw's inner face at the TCP,
    +0.0 mm).

Phase 3 ([`textures.py`](../embodiments/sim/src/gemma_bot/sim/textures.py); [`configs/lekiwi_sim/scenes/room.toml`](../configs/lekiwi_sim/scenes/room.toml); [`tools/sim_front_find.py`](../tools/sim_front_find.py)): the room
holds the marked shoe box (open-topped, black, 11.5 cm; [ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) ids 90 and 91 made as
[`make_markers.py`](../packages/brain/src/gemma_bot/brain/calibration/targets/make_markers.py) prints them), the tennis ball (64.5 mm, optic yellow with its seam, a cube map),
the red and dark green bricks, the paper bowl (6.3 cm tall, 9.5 cm), a white box and a dark bag.
- **The marker:** the brain's own detection finds it from 0.48 to 0.93 m; its centre within
  1.7-9.2 mm of the truth, the face's heading within 6 deg, and the box's height from the face's
  top 11.40-11.48 cm (true 11.5; the real LeKiwi reads 12.1). The far wall's shelf had to be wood,
  not black: against black, the box's top couldn't be found.
- **Gemma through the front camera** (36 trials, run `20261118T001929-sim-front-find`, the room
  cleared but for the object asked for):

  | | 0.3-0.6 m | 0.6-0.9 m | 0.9-1.2 m |
  |---|---|---|---|
  | tennis ball, boxed right (first sight / tracked) | 4/4, 4/4 | 4/4, 4/4 | 4/4, 3/4 |
  | paper bowl | 4/4, 4/4 | 4/4, 4/4 | 4/4, 3/4 |
  | red brick | 4/4, 4/4 | 0/4 | 0/4 |
  | range from the box's bottom, error (mm) | -58 to +33 | ball +53, bowl -51 to -159, brick -118 to -182 | ball -56 to -115, brick -216 to -262 |

  Beyond 0.6 m the red brick is ~20 px across, and Gemma's box lands about its own size off (below
  and beside it), so the range from its bottom comes out 12-26 cm short. Far ranges drift 5-16 cm
  for the ball and the bowl too. That is LeKiwi's far-sighting problem (the two models' boxes of
  the far brick disagreeing; a bowl seen from ~1 m 11-12 cm off its remembered spot), reproduced.
  The front camera's boxes aren't snapped to the object's colour, as the wrist camera's are: a
  fix to judge here first.
- A first run had the marked box straight ahead hiding the objects; the measurement now clears
  the room but for the object asked for.

Phase 2 ([`lekiwi-sim-server`](../embodiments/sim/src/gemma_bot/sim/server.py), port 8004; `LeKiwiSim` in [`sim/robot.py`](../embodiments/sim/src/gemma_bot/sim/robot.py); [`configs/lekiwi_sim/`](../configs/lekiwi_sim)):
- **The chassis is LeKiwi's own CAD** ([`lekiwi_chassis.py`](../embodiments/sim/src/gemma_bot/sim/lekiwi_chassis.py): [SIGRobotics-UIUC/LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)'s URDF,
  Apache-2.0, pinned; 24 parts, its wheels left out), placed by the pan axis and the wheel shafts
  one wheel radius (54 mm) over the floor. Its camera then lands 0.3 mm from the calibrated front
  camera's height (4 and 10 mm across). The arm's mounting face as the reference had put
  everything 15 mm high.
- **The CAD's wheels centre 36 mm ahead of the measured turn centre.** Its back wheel's shaft is
  19 mm further out than the others (0.119 against 0.100 m), and LeRobot's wheel matrix drives all
  three as if equally far out, so a turn also shifts the base. The sim turns about the measured
  centre (`calib.json` `base_turn_centre`).
- **The wheels on the simulated bus:** ids 7-9 in LeRobot's raw velocity, through LeRobot's own
  wheel matrix. The base moves on the true 53.1 mm wheels, and the executor's odometry reads 50.
  Through the executor (the brain's `Robot.base`): forward 0.30 m ends by odometry at 0.29 (its
  1 cm tolerance) and truly 309 mm; left 0.20 gives 0.19 and 203 mm; a 90 deg turn gives 88.2 and
  94.2. Every true move is 1.062 times the odometry, turns too (not yet measured on the robot).
- **The floor measured** by `calibrate_floor.py`: TCP -0.0998 m at contact (the real LeKiwi
  -0.1014). The gripper curve is the desk sim's (the same arm and jaws).
- **The front camera's reach point** is exact in the sim (u 0.549, v 0.713). LeKiwi's own
  `u_target` reads 0.451 (Oct 27, before the Nov 4 camera calibration); only `near_bottom` is used.
- The free-air sag during the touches, 6-11 mm, is the desk's servo fit; LeKiwi's 12 V servos
  hold 4-5 mm. Phase 4 fits them.

Phase 1 ([`sim/model.py`](../embodiments/sim/src/gemma_bot/sim/model.py), [`tests/test_lekiwi_model.py`](../embodiments/sim/tests/test_lekiwi_model.py)): `world_xml` builds either robot from
its own `calib.json`. One whose calibration has a base turn centre (LeKiwi's) gets the chassis on
x, y and yaw joints about that centre, the arm's base at the calibrated height (10.8 cm over the
floor), the front camera in the arm's base at `T_base_cam`, and a room. The jaw colour comes from
`robot.toml` (LeKiwi's blue).
- The arm's TCP against `so101_kinematics` in the arm's frame: within 0.003 mm at 30 poses.
  Turning the chassis turns the arm about the measured turn centre.
- The front camera against the brain's projection: floor dots at 0.3-0.8 m within 0.9 px. A
  self-lit dot is needed: the camera sees a dot from the side, and its shaded lower half pulled
  a plain dot's centroid up 1-4 px, more for a bigger dot.
- The renders: the front camera's horizon at 0.37 of the frame's height (LeKiwi's own frame:
  0.35); the wrist camera's blue jaws over the floor.

## Why

LeKiwi's open problems happen at the front camera, at a distance, and are hard to set up again
on the robot ([`embodiments/lekiwi/notes.md`](../embodiments/lekiwi/notes.md), "Open"):
- a track started from memory allows no distance error, and rejected the real bowl as "jumped"
  for 8 looks (run `20261117T194802-plan`);
- far sightings (~1 m): the fast and main models' boxes disagree, so a full look-round;
- the marker approach drives ~1.5 cm too far and backs off (the marker reads ~6% more travel
  than the odometry);
- small sideways base moves turn the base 2.6 deg on average, up to 10, which the odometry sees as
  0.3 (Nov 15, `base_probe` against the box's marker).

A sim with seeded rooms can replay these, check a fix on tens of scenes, and judge by the truth.

## Where it plugs in: the same seam

`embodiments/lekiwi_sim` (or a second robot in the SO-101 sim, now [`embodiments/sim`](../embodiments/sim)): LeKiwi's executor, unchanged, on
`LeKiwiSim(LeKiwi)`. That's [LeRobot's LeKiwi class](https://github.com/jrklab/lerobot/blob/548f2ec/src/lerobot/robots/lekiwi/lekiwi.py) with:
- **[`SimBus`](../embodiments/sim/src/gemma_bot/sim/bus.py) with nine motors:** the arm's six as on the desk, plus the wheels, ids 7-9 in velocity
  mode. `Goal_Velocity` and `Present_Velocity` are in LeRobot's raw units (`_degps_to_raw`, sign
  bit 15). The executor's odometry ([`auto_control._integrate_odom`](../packages/executor/src/gemma_bot/executor/auto_control.py)) then works from the wheel
  speeds the bus reports, as on the Pi.
- **Two `SimCamera`s:** the front camera on the body and the wrist camera on the arm.
- **[`lekiwi-sim-server`](../embodiments/sim/src/gemma_bot/sim/server.py):** port 8004, beside the desk sim's 8001 and the trials' 8003.
- **[`configs/lekiwi_sim/`](../configs/lekiwi_sim):** LeKiwi's values ([`configs/lekiwi/robot.toml`](../configs/lekiwi/robot.toml)), the executor's URL,
  and both cameras without distortion.

The brain runs unchanged with `GEMMA_BOT_ROBOT=lekiwi_sim`, including the approach, the marker,
the base's line-up, memory and look-round.

## LeKiwi's wheels: 108 mm, not LeRobot's 100 (Nov 17-18)

The owner's wheels are printed: "Easy Omniwheel for ST3215 Servo" by teknoman117,
https://www.thingiverse.com/thing:7079216 (CC BY-SA). Its README: effective size 108 mm diameter,
45 mm deep; core 100 mm, 40 mm deep; 18 rollers, 20 mm diameter, 16 mm long. The STL agrees:
core 100.0 mm across, rollers 20.0 mm.

LeRobot's wheel conversion ([`LeKiwi._body_to_wheel_raw`](../embodiments/lekiwi/src/gemma_bot/lekiwi/robot.py), `_wheel_raw_to_body`) assumes
`wheel_radius=0.05`. The same radius turns a commanded speed into wheel spin and the measured spin
back into odometry, so on a bigger wheel the base travels further than both say.
- **Measured:** the box's marker against the odometry over four drives (Nov 15, 17), ratio
  1.054-1.069: a rolling radius of 52.7-53.5 mm, mean 53.1. Slightly under the 54 mm outer radius:
  an omni wheel's contact moves along each roller and across the gaps between them.
- **Not the marker:** in tonight's frames the marker's distance and the front camera's floor
  geometry (the box's bottom edge) agree, 0.99-1.00 (run `20261117T193723-plan`).
- **The sim:** the base rolls on 53.1 mm, the odometry keeps LeRobot's 50 mm, so it shows the same
  6% as the robot. The wheels drawn as 54 mm cylinders (the mesh is CC BY-SA, not copied in).
- **The real robot (not changed; the owner: the back-off is fine):** `wheel_radius=0.053` in the
  conversion would fix its speeds and odometry and remove the marker approach's ~1.5 cm back-off.
  Try it in the sim first.

## The base: moved as a body, not on simulated omni wheels

[MuJoCo](https://mujoco.org/) models omni-wheel rollers poorly (many small contacts, slip that depends on the
timestep). So:
- **The chassis is one body on three joints:** x, y (slides) and yaw (a hinge about the measured
  turn centre, `calib.json` `base_turn_centre`, (-0.064, 0.009) m in the arm's frame).
- **The joints are driven by velocity actuators.** The body velocity comes from the three wheel
  goals through LeRobot's own wheel matrix (`LeKiwi._body_to_wheel_raw`: wheels at 240, 0 and
  120 deg less 90, wheel radius 0.05 m, base radius 0.125 m), inverted.
- **The bus reports the wheels' speeds** back from the chassis's true velocity, through the
  same matrix. The executor's odometry then reads the base's real motion.
- **The wheel radius from the start:** the base rolls on 53.1 mm while the odometry assumes 50
  (above). The sideways-move turn (2.6 deg average) comes later, as its own step.
- **The chassis collides,** so the robot can push a box or a ball by driving into it.

## The model

- **The arm:** the same SO-101 model, mounted where LeKiwi's calibration puts it. The floor is
  at z = -0.108 m in the arm's frame (`calib.json` `floor_z`; the TCP at contact is -0.101).
- **The chassis:** primitives first (a 12.5 cm-radius plate, three wheels, the front camera's
  mount). Neither camera sees much of it. LeKiwi's own meshes (the [SIGRobotics LeKiwi repo](https://github.com/SIGRobotics-UIUC/LeKiwi)) come
  later if a frame needs them.
- **The front camera:** `calib.json` `front` K and `T_base_cam` (it looks forward and down, about
  9 deg below horizontal, 8.5 cm ahead of the arm's base), rendered as a pinhole. Phase 1's
  check is the projection test: a dot on the floor against the brain's model, under 1 px.
- **The wrist camera:** LeKiwi's own `T_tcp_cam` and K, not the desk's.
- **The jaws:** blue (`robot.toml` `jaw_colour`), sliced for collision as on the desk.

## The room

- **The floor:** light wood, LeKiwi's room's, about 3 x 3 m, with walls and a dark furniture
  backdrop. The front camera sees the horizon, so a plain void would make far looks too easy.
- **The objects,** each from LeKiwi's measurements:
  - the tennis ball (64.5 mm, yellow-green, a seam);
  - the marked shoe box: black, 11.5 cm tall (the marker read 12.1), with [ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) `DICT_5X5_100`
    ids 90 and 91 on its long sides at 6.0 cm ([`markers.py`](../packages/brain/src/gemma_bot/brain/markers.py)), rendered as textures made with
    OpenCV, so the brain's marker detection runs on them;
  - the paper bowl (6.3 cm tall, 9.3-9.7 cm across, measured by LeKiwi tonight);
  - the red and the dark green 2x4 bricks.
- **Things that confuse:** a white box, a second white object half a metre past the bowl (the
  Nov 11 tracker case), a dark bag on the floor.
- **Scene files:** `configs/lekiwi_sim/scenes/*.toml`, plus the robot's start pose. The routes
  are `GET /v1/sim/truth` and `POST /v1/sim/place`, with a robot pose added.

## Phases

1. **The model:** the chassis, the arm on it, both cameras. Done when the front camera's
   projection test passes (under 1 px), the arm's TCP agrees with `so101_kinematics` in the arm's
   frame, and renders from both cameras look like LeKiwi's frames.
2. **The executor and the base:** `SimBus` with the wheels, the chassis joints,
   [`lekiwi-sim-server`](../embodiments/sim/src/gemma_bot/sim/server.py). Done when [`calibration/drive_test.py`](../packages/brain/src/gemma_bot/brain/calibration/drive_test.py) (the brain's base check) drives it,
   the executor's odometry matches the truth to under 1 mm per 30 cm and 0.2 deg per 90 deg (an
   ideal base), and the page and gamepad drive it.
3. **The room and vision:** the scene, the textures, the marker. Done when the brain's marker
   detection finds ids 90 and 91 and measures the box's height (12.1 cm on LeKiwi) from 20-50 cm,
   and the find rates from the front camera at 0.3-1.2 m (a [`sim_find_rates.py`](../tools/sim_find_rates.py) for the front
   camera) are compared with LeKiwi's logs. Far sightings are expected to be the weak point, as
   on the robot.
4. **The skills:**
   - The arm's servos fitted to LeKiwi's own numbers (12 V servos; its picks' last centring look
     averaged 4.4 mm short in x and 4.9 in z), from its runs' `servo` events.
   - The floor by [`calibrate_floor.py`](../packages/brain/src/gemma_bot/brain/calibration/calibrate_floor.py), and the gripper curve by [`sim/calibrate.py`](../embodiments/sim/src/gemma_bot/sim/calibrate.py).
   - Then `run-skills pick "tennis ball"`, `trials --n 5 --back 0.40` (5 of 5 tonight on the
     robot), and `plan-brain "grab the tennis ball and put it into the box"` and "pick the red
     brick and put it into the paper bowl".
5. **Trials, and replaying tonight's failures:** [`sim_trials.py`](../tools/sim_trials.py) with LeKiwi's tasks on seeded
   rooms, including far starts (the brick and the bowl ~1 m off, the bowl behind the robot after
   the pick). Done when the memory-started track's rejection and the far look-round both show
   up, so their fixes can be judged here first.
6. **The base's other errors:** the sideways turn, then see which failures it brings back; and
   try `wheel_radius=0.053` (the real robot's fix) against the trials.

## Open questions for the owner

- **The chassis's look:** primitives, or LeKiwi's meshes from the start?
- **The room:** a plain wood floor and walls, or photographs of the real room as textures?

# The sim's findings on the robot (branch `brain-sim-findings`, Nov 18 evening)

> The branch was merged into `main`, and has since been deleted.

The question: how much do the sim's findings help the real robot? The rule (owner): a sim finding
becomes a brain change only if LeKiwi's own logs show the same failure; its numbers come from the
robot's data; the sim checks before and after on the same seeds; the robot judges.

| Change | In the sim | In LeKiwi's logs (Nov 5-17) | On the robot | Status |
|---|---|---|---|---|
| **A: an approach at a remembered place that doesn't see the object forgets it** ([`MEMORY_ARRIVED_LOOKS`](../packages/brain/src/gemma_bot/brain/params.py) 2, [`Skills.forget`](../packages/brain/src/gemma_bot/brain/primitives.py)) | far trials (seed 1118): 1 of 6 done -> 4 of 6; the trap's failures 21 -> 1 | 10 of 11 approaches started from memory never saw the object again; run `20261115T124250-plan`: 24 looks on one view, the place failed | 3 of 3 tasks done; it fired 3 times, each followed by a look round that found the object 12-39 s later | committed |
| **B: the release checks the object is still held** | drops forced in the carry: 3 of 3 caught at the release, 2 placed after a new pick; no false success (the old brain: 1 false success) | 1 place began "not holding" (caught by the chain's first step) | not tested: a safety net for a rare drop | committed |
| C: the ball's outline height from its own colour | in front of the black box its widest band read 61 mm, a jaw on the ball | 35 profiles, the band's top 30-44 mm, as a sphere's (22.5-42 mm within 3 mm of its width): never | - | not made |
| D: a brick's roll the other way past the wrist's limit | 1 trial | never | - | not made |

Fix A on the robot (`plan-brain "pick the red brick and put it into the paper bowl"`, the bowl in
view at the start, moved ~50 cm to the robot's left once the brick was gripped):
- `20261118T222409-plan` (191 s, done): after the pick a "paper bowl" seen on the left and driven to
  was gone at its place: fired after 2 looks; the look round found the bowl ahead-right (it hadn't
  been moved), placed. A wrong sighting, the other way into the trap.
- `20261118T222848-plan` (166 s, done): a far "paper bowl" (1.6 m) unconfirmed by a second look
  ([`confirmed_look`](../packages/brain/src/gemma_bot/brain/actions.py), Nov 11), so nothing to remember wrongly: A not needed.
- `20261118T223244-plan` (209 s, done): fired for the brick (the pick's approach lost it and its retry
  started from memory; found again 24 s later) and for the bowl (moved: its remembered place
  empty; found on the left 12 s later); placed.

What it shows: the sim found a failure the robot already had and nobody had named (it was among
open item 2's "full look-round"s and the Nov 15 place failure); the sim showed its mechanism; the
fix's number came from the robot's logs; on the robot each time the trap came up the task
recovered. Three runs: small, but the failure didn't happen once.

Next, by the robot's evidence: A2 (a track started from memory keeps its sighting's range error;
open item 1: 11 rejections in run `20261117T194802-plan`), then C' (why the ball's landings meet
it: 6 in 2 runs, with normal outlines; the sim can show the jaws at the contact).
