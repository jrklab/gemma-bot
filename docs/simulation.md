# gemma-bot in simulation: the SO-101 first

Branch `sim-so101`. Status: phases 1 and 2 done (Nov 17). Phase 1: the arm and the wrist camera in MuJoCo,
checked against the brain's models (`embodiments/so101_sim`: `model.py`, `render.py`, tests).

Phase 2 done (Nov 17): `so101-sim-server` (port 8001) is LeKiwi's executor on `SO101Sim`, the
desk robot class with `SimBus` (LeRobot's FeetechMotorsBus, its four transfers answered by six
emulated STS3215s) and `SimCamera` (rendered on its own thread) on one `SimWorld` (MuJoCo, real
time, its own thread). `configs/so101_sim/` holds the brain's side (the desk's values, the
executor at :8001, the camera without distortion).

Phase 2 findings:
- LeRobot connects without a prompt: the sim writes itself an ideal calibration (no homing offset,
  each range symmetric about tick 2047, the URDF zero) and its servos' registers hold it.
- The motors report LeRobot's -100..100 range units, as the desk's; the executor's degrees come
  from the calibration (`JointAngles`), and match the world's joint angles.
- The brain's `Arm` moves it through the executor: to the hover at three spots and back to rest,
  the TCP within 0.4 mm of the command. The real arm holds 8-11 mm short at P = 16 (Nov 16
  descent probe): the model's servo fit is much stiffer. Phase 4 fits it to the desk's numbers.
- Contacts between the arm's own links are off (their convex hulls overlap when folded); the
  shoulder lift's limit is widened to +/-105 deg, so the arm lies at the desk's -101.4 deg rest.
- The sim's `config.cameras` stays empty, so on the Mac the executor never matches the real USB
  camera's controls to the simulated one.

Phase 1 findings:
- The model's meshes (~16 MB, each over the repo's large-file limit) aren't in git: `model.fetch()`
  downloads TheRobotStudio's commit `a758567` once into `~/.cache/gemma-bot/so101_model/`.
- The arm's TCP agrees with `so101_kinematics` to 0.003 mm at 50 random poses. The MJCF's
  `gripperframe` site is turned 90 deg about y from the URDF's `gripper_frame_link`; the camera is
  placed from the brain's TCP frame, not the site.
- The wrist camera (the desk's `calib.json` K and T_tcp_cam, rendered as a pinhole, no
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
  plan_brain / run_skills                    gemma_bot.lekiwi.server  (FastAPI, /v1, web page)
    task_loop → planner (Gemma 26B :8081)      │
    chains → actions → primitives (Skills)     ├─ auto_control.AutoController
      Arm: IK, trajectories (models/)          │    validates every command (reach, speed,
      Geometry: camera model (calib.json)      │    joint limits), runs trajectories, contact
      find: Gemma boxes (:8081, :8082)         │    watch ("held up"), gripper hold
    common/robot.Robot  ── HTTP /v1 ──────────▶├─ robot_bridge.RobotBridge
      describe, cmd, status, frame/{role}      │    30 Hz loop: get_observation → targets →
                                               │    send_action; camera recovery; calibration
                                               └─ a LeRobot Robot (embodiment.make_robot)
                                                    LeKiwi, or so101_desk.SO101Desk:
                                                    FeetechMotorsBus (STS3215 servos, ticks)
                                                    + OpenCV cameras
```

The brain only meets the executor through `/v1`. Inside the executor, everything above the
LeRobot `Robot` is the same for LeKiwi and the desk arm: the desk executor is LeKiwi's server
started with a different `Embodiment` (`so101_desk/server.py`). The `Robot` is the narrow part:
`connect`, `get_observation` (joint positions, loads, speeds, temperatures, camera frames),
`send_action` (goal positions) and its `bus` (calibration, gains).

## Where the simulation plugs in

**Recommended: below the robot class, at the motor bus and the cameras.** A new embodiment,
`embodiments/so101_sim`, works like `so101_desk`:

```
  so101-sim-server = gemma_bot.lekiwi.server  +  Embodiment(name="so101_sim", make_robot=…)
                                                   │
                                                   └─ SO101Sim(SO101Desk)
                                                        bus     = SimBus      (the STS3215s, in ticks)
                                                        cameras = {"wrist": SimCamera}
                                                        both read from one MuJoCo world, stepped
                                                        in real time on its own thread
```

- **`SimBus`** stands in for `FeetechMotorsBus` at its register level: `Goal_Position`,
  `Present_Position`, `Present_Load`, `Present_Temperature`, `Torque_Enable`, `P_Coefficient`,
  `I_Coefficient`, the homing offset and the limits. LeRobot's own normalization and
  calibration code then runs as it does on the real arm, so degrees, the calibration file and
  `write_arm_calibration` behave the same. Each joint is a MuJoCo position actuator, with a gain
  and a force limit fitted to an STS3215. That makes the gap between commanded and measured
  positions, which the contact watch reads, come out of the physics rather than being faked.
- **`SimCamera`** renders the wrist camera offscreen at 640x480, 30 fps, with the intrinsics and
  mounting from the desk arm's `calib.json`, and gives the same `read_latest()` as LeRobot's
  `OpenCVCamera`.
- **Everything above is unchanged:** `RobotBridge`, `AutoController` with its safety checks and
  contact watch, the web page, `/v1`, and the whole brain. The brain runs with
  `GEMMA_BOT_ROBOT=so101_sim`.

Other places it could plug in, and why not those:

| Where | What it would be | Why not first |
|---|---|---|
| At `/v1`: a fake executor | a small server that answers `/v1` from MuJoCo | it skips `AutoController`: the validation, trajectories and contact watch, which are where many real failures come from |
| At the serial port: a fake STS3215 | a simulated servo answering the Feetech packet protocol | the most faithful, but much more work for little gain over `SimBus` |
| Inside the brain: a `Skills` without a robot | the skills calling MuJoCo directly | the brain would no longer be the real brain |

## Simulation tool: MuJoCo (recommended)

| Tool | On this Mac (Apple silicon) | Fit |
|---|---|---|
| **MuJoCo** (`pip install mujoco`) | native wheels, offscreen rendering works on macOS | good contact and friction for small-object grasps; deterministic; fast; Python first; an SO-101 model exists |
| PyBullet | works | contact for grasping is weaker; the project is barely maintained |
| Isaac Sim / Isaac Lab | no: needs an NVIDIA GPU on Linux | photoreal, but not on this machine |
| Genesis | partly (Metal) | new, moving fast; worth a look later |
| ManiSkill / SAPIEN | limited on macOS (Vulkan) | strong for RL benchmarks, not needed here |
| Gazebo | yes, with effort | built around ROS, which gemma-bot doesn't use |

Why MuJoCo:

- It runs natively on this Mac, including offscreen rendering for the wrist camera.
- Its contact model handles the grasp that matters here, a 15.8 mm brick between the jaws.
- The model already exists. `TheRobotStudio/SO-ARM100` ships the SO-101 as MJCF and URDF
  (`so101_new_calib`). `packages/models/so101_kinematics.py` was taken from that same URDF, so
  the sim's arm and the brain's kinematics start from one source. Phase 1 checks they agree.
- MuJoCo Menagerie and LeRobot's sim environments build on the same arm, so there are worked
  examples.
- MJX, MuJoCo on JAX, can run many scenes at once later, without changing the model.

The limit is rendering realism. The main risk in this project's sim is whether Gemma finds
objects in rendered frames the way it does in real ones. MuJoCo's renderer is plain but has
textures and lights, and Phase 3 measures this before anything else is built on it.

## The scene

- **Table:** a plane with a wood texture, at the height the desk calibration gives.
- **Dark green 2x4 brick:** 31.8 x 15.8 x 11.4 mm (as `i_gain_trials.py` uses), about 2.3 g,
  dark green, with studs (a mesh) so it looks like a brick to Gemma.
- **Grey paper bowl:** a thin-walled cup mesh, 2.5 cm tall, off-white with a green stripe like
  the real one.
- **Scene file:** `configs/so101_sim/scenes/*.toml`: the objects, their poses or a random
  range for each, the lighting, and a seed.
- **Sim-only routes, offered only by the sim:**
  - `POST /v1/sim/reset {scene, seed}`: a new scene, with the arm at rest.
  - `GET /v1/sim/truth`: every object's pose.

  The description says the robot is simulated (`sim: true`), so the brain and tools can ask for
  these. The skills never use them: they're for setting up and judging runs.

## The brain's side

- `configs/so101_sim/robot.toml`: the desk's values, with the executor at its own port (8001),
  so the sim and the desk arm can run side by side.
- `configs/so101_sim/calib.json`: the camera model written from the MuJoCo model itself, so it's
  exact, not fitted.
- `floor_touches.json`: the table's height, taken from the model.
- No code changes in the skills. Anything sim-specific goes through the description, as with
  `has_base` today.

## Phases

1. **The arm:** add `mujoco` (a dependency of `embodiments/so101_sim` only). Bring in the SO-101
   MJCF with its meshes (Apache-2.0, noted in the repo). Check its forward kinematics against
   `so101_kinematics` at 50 random poses (expect under 1 mm), and add the wrist camera at the
   desk's measured mounting. Done when a script moves the arm through poses and saves rendered
   wrist frames.
2. **The executor:** `SimBus`, `SimCamera`, `SO101Sim`, and the `so101-sim-server` entry point,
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
5. **Trials with ground truth:** `tools/sim_trials.py`. Seeded scenes, the task, and pass/fail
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
