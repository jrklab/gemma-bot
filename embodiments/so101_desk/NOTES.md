# SO-101 desk arm: working notes

Phase 3 (Nov 15-16, 2026). The newest entries are at the bottom.

## The servo supply (7.4 V) and the position gain (P = 24), Nov 16

**What changed**

- **Supply:** the desk arm's [STS3215](https://www.feetechrc.com/) servos are the 7.4 V version. They ran on a 6 V supply;
  the owner changed it to 7.4 V. LeKiwi uses the 12 V version on 12 V.
- **Position gain:** `SO101Desk.configure()` ([`src/gemma_bot/so101_desk/robot.py`](src/gemma_bot/so101_desk/robot.py)) raises the
  servos' position gain on the two joints that carry the arm's weight:
  - shoulder lift and elbow flex: `P_Coefficient` 24;
  - every other motor: [LeRobot](https://github.com/huggingface/lerobot)'s 16;
  - I stays 0 and D stays 32, as LeRobot sets them.

  It runs when the executor connects, with torque off for a moment, so the arm should lie at
  rest. The values are `SO101DeskConfig.p_coefficient`; to undo, set them back to 16 and
  restart the executor.

**Why it matters for the pick**

A position servo with no integral term (I = 0) holding a load stops short of its target. It
settles where the P term's push balances the load, so the shortfall is roughly
load ÷ (gain × the motor's torque). The supply voltage sets the torque, and P sets the gain.

The encoders see the shortfall. It still hurt the pick in three ways:

1. **It changes mid-move.** The shortfall depends on how the arm got to a pose. After the low
   centring's sideways moves the arm sat 6–9 mm short of its command. In the first ~6 mm of
   the landing's straight descent it settled to the 2–3 mm it holds coming straight down. So
   the jaws slid that far sideways during the landing, and the fixed jaw came down on the
   brick.
2. **Corrections re-load it.** A correction is a new move with a new shortfall, so a
   correction made halfway down was undone by the rest of the descent.
3. **It fools the contact watch.** The executor's contact watch reads the gap between command
   and encoders. As the shortfall settled, the arm rose toward its command and the watch read
   that as "held up": a false contact at 17 mm over the table, with the jaws touching nothing.

More torque and more gain make the shortfall smaller, so all three shrink.

**Measured** with the descent probe, the encoders against the command (mm, x / z):

| State | 6 V, P 16 | 7.4 V, P 16 | 7.4 V, P 24 |
|---|---|---|---|
| Centre, at the hover (7 cm) | 8.9 / 8.2 | 6.2 / 6.2 | 4.1 / 4.3 |
| Centre, at the look height, arrived from below | 15.6 / 13.0 | 10.9 / 9.3 | 6.2 / 6.0 |
| Left spot, arrived from below (x / y / z) | 12.6 / 12.4 / 13.0 | 8.4 / 8.0 / 10.0 | 4.8 / 5.5 / 6.9 |
| Straight descents to the table | 1–3 | 1–3 | 0–3 |

- **No jitter or heat** at P 24 (the owner checked).
- **LeKiwi for comparison:** at the last centring look in its picks it averaged 4.4 mm short
  (x) and 4.9 mm (z); the desk arm at 6 V, P 16 averaged 8.2 and 8.0.
- **An integral term** (I > 0) would remove the steady shortfall altogether. It wasn't tried:
  - it winds up when the arm is blocked (lying at rest, or on contact), pressing harder and
    heating;
  - it can overshoot;
  - it would change the gap the contact watch relies on.

## Which landing rules are still needed: ablation, Nov 16 (night)

Over Nov 15–16 the desk landing had gained several hand-crafted rules to cope with the 6 V
servos' shortfall. With 7.4 V and P 24, each was switched off in turn: 10 pick-and-place runs
per variant (pick, place at a random spot in the ring, fold, pick again).

- **Script:** `desk_trials.py`, a scratch script outside the repo. It patches one rule off in
  memory.
- **Runs:** `runs/20261116T230504..T232649-desk-trials-off-*`.
- **What's counted:** only the grasps that reached the brick. The other runs failed earlier, in
  the search or the reach; see the next section.

| Rule switched off | Grasps that reached the brick | Held | Decision |
|---|---|---|---|
| none (baseline) | 6 | 6 | |
| room at the fixed jaw (5 mm step back) | 4 | 4 | removed |
| wide opening (jaws at 44.5 mm) | 4 | **2** | **kept**: narrowed to the brick, a jaw landed on it twice |
| landing to the table (reaching past the table model) | 10 | 10 | removed |
| settle descent (6 mm free before the contact watch) | 10 | 10 | removed |
| play allowance (shift for the servo shortfall) | 9 | 9 | removed (the 10th run failed at the align) |

Removed in `5eaadaf`. The desk landing is now LeKiwi's again, plus the wide opening.

In the held grasps the jaws closed within about 0–5 mm of the brick's middle along its length.
Before the room step was made to follow the wrist's roll (`9b9b401`) that was 5–12 mm. Without
the room step it no longer applies.

## The search, Nov 16 (night)

Most failed runs in the ablation never reached the brick:

1. **The search only panned left.** From far left, one straight line back to the right cuts
   past the arm's base, and the planner refused it before anything moved. The search now
   moves round the arc a step at a time (`84c1418`, after the owner spotted it).
2. **A false sighting off the table.** At +80° the wrist camera looks past the table's edge
   onto the floor mat, and the vision model took the mat's green letters for the light green
   block. The brick lay 33° to the right. The reach toward the false sighting asked past the
   wrist flex's limit and was refused, and every later run did the same.

Both fixed in `dccb7ae`:

- **Nearest first:** the search looks at 0°, then ±1 step, then ±2 steps, either side in turn.
- **Reach-check each sighting** ([`actions.sighting_in_reach`](../../packages/brain/src/gemma_bot/brain/actions.py)): it's located on the table from
  the one look, and the hover above it is planned without sending anything. If the planner
  refuses, the sighting is logged as out of reach and the search goes on.

## Verification, Nov 16–17 (night)

Two 20-run pick-and-place verifications with the trimmed landing and the new search:

| Run | Landing | Held | Failures |
|---|---|---|---|
| `20261116T234243` | LeKiwi's + wide opening | 14 / 20 | 5 landings met the brick 8–10 mm up (the contact frames show the fixed jaw on its edge; 3 in a row at one spot); 1 refused at its first move |
| `20261116T235512` | + room at the fixed jaw (5 mm along the jaws' closing direction) | **20 / 20** | none |

The room step's ablation (4 of 4 held without it) had too few grasps. With 19 landings it
showed it's needed, so it's back in `7570fef` as its own small step.

In the 20/20 run:

- **Spots:** 15–21 cm out, from 10 cm right to 6 cm left of the arm.
- **Time:** 17–27 s per pick.
- **Along the brick:** the jaws closed 0.4–6.3 mm from its middle, mostly within 3 mm.
- **Across:** the brick's edge sat within −0.039..+0.014 of the image from the taught spot,
  with the fixed jaw clear every time.

**The desk pick now:**

- hover over the reach point (7 cm up, 20 cm out);
- search nearest first, taking only sightings it can reach;
- wrist servo over the brick, square the jaws to it, centre high and low;
- open wide (44.5 mm), step 5 mm toward the fixed jaw's side along the jaws' closing
  direction;
- LeKiwi's landing, close, lift.

What's left that the desk arm does differently from LeKiwi: the hover height and reach point
(config), the reach by the arm instead of the base, the wide opening and the room step.

## Open

- **A run's first move is sometimes refused** (fixed Nov 17, afternoon). "segment 0 needs 63
  deg/s (max 60)": both logged cases were a session's first move (runs `20261116T213426`,
  `T234243`). Out of auto mode the executor's status kept the last auto tick's targets, or none
  on a fresh start, and the brain then planned from the measured joints (the folded arm lies a
  few degrees off its targets), while the executor checked the plan from its own targets. The
  bridge now keeps the status targets in step in every mode ([`AutoController.sync_targets`](../../packages/executor/src/gemma_bot/executor/auto_control.py)). Two
  fresh sessions after it: no refusal and no retry.
- **The wrist camera stalled twice** (Nov 16; a likely cause fixed Nov 17). The executor already
  reconnects a camera after 2 s of failed reads, and a reconnect from that worker thread works on
  this Mac (tested). But with the read stuck inside the driver, [`OpenCVCamera.disconnect()`](../../packages/executor/src/gemma_bot/executor/camera.py) gives
  up joining it after 2 s and then releases the capture under the blocked read, which can hang
  for good, and the recovery with it: its in-progress flag never cleared, so it never tried again.
  The release now runs on its own thread, bounded by the 8 s cooldown, and a camera still stuck
  is replaced by a new one (test: a camera whose release never returns). Not yet seen on a real
  stall: the next one's executor log will say which path ran.
- **[`actions.put_down`](../../packages/brain/src/gemma_bot/brain/actions.py) released early** (fixed Nov 17: a free descent to `PUT_DOWN_FREE_M`
  above the let-go first, then the contact-watched one; 40 of 40 set down).
- **A brick on its side isn't picked:** a narrower top (11.4 mm) at a 2.8 aspect ratio, and
  the pick assumes an upright brick's height.
- **LeKiwi:** its pick now has the desk work's heading-turned servo steps (`f3e642a`, under 5°
  on LeKiwi) and nothing else from the desk. Worth one 5-ball-pick run when it's next on.
- **The camera puts the table ~4.5 mm higher than the touches do** (the touches agree with a
  ruler to ~2 mm). Pinning the camera's board height to the touches doubled its fit error, so
  the arm model differs between hanging free and pressing down. The pick uses the touches'
  table, which matches the landing.
- **Place into the bowl:** done Nov 17 (the bowl sections below); its height comes from the owner.
- **Next (owner's list, Nov 17 night), in this order:**
  1. Finish the whole-task runs ([`plan-brain`](../../packages/brain/src/gemma_bot/brain/plan_brain.py), 3 of 3 so far, ~10 planned): the bowl at
     21-22 cm (near the place's reach limit), and the brick and bowl on opposite sides.
  2. The place search: it looks at the same left view twice before going further, and doesn't
     start on the side where the plan frame already saw the bowl (run `20261117T192607-plan`).
  3. The camera-stall recovery on a real stall: watch the executor log for which path ran.
  4. The I gain: a pick series at I = 8 on today's code (the owner kept I = 0 for now).
  5. The gripper motor warmed 24 -> 31 °C over an evening of LeKiwi runs: watch on long series.

## Put-down, side-lying bricks, the gripper curve, and the first bowl place, Nov 17

- **Put-down at 7.4 V** (`edc706a`). The repo's [`put_down`](../../packages/brain/src/gemma_bot/brain/actions.py) still let go early: its contact
  watch fired 48–52 mm up, the brick fell, and it landed on its side. On the desk arm it now
  descends freely to 3 cm above the release before the contact watch starts. Since then, five
  put-downs out of five set the brick down.
- **Bricks on their side are picked.** The miss that remained was the close's miss check
  rejecting a real hold, for two reasons:
  - the borrowed LeKiwi gripper curve read this arm's jaws 1–1.4 mm narrow;
  - the slanted top view shows a side face too, so a brick on its side measures
    11.6–12.1 mm for its 11.4 mm thickness.

  The desk curve now comes from its own closes (`a609d3f`): 1.80° on nothing, 7.50° on a
  brick's 11.4 mm, 10.30° on its 15.8 mm (92 closes). Since then, 2 of 2 side picks held,
  closing at 11.0–11.2 mm.
- **The align's angle fails in glare.** In a lamp's glare the fast vision model boxed only
  the brick's top quarter, so the angle couldn't be measured; this happened twice. The servo
  now asks the main model once before giving up.
- **First place into a container** (`0f883b3`): the owner's paper bowl, rim ~6.2 cm (the
  owner's estimate; the desk arm can't measure heights yet).
  - **How it goes:** the brick is held at the release height (its bottom 15 mm over the rim:
    8.1 cm), the bowl found from there with the pick's search, the gripper brought over its
    opening by the arm, then the brick let go and checked in the wrist image.
  - **Reach:** at 8.1 cm pointing down the arm reaches only ~16–20 cm out. The first try saw
    the bowl ~23 cm out and rejected it as out of reach.
  - **Moved closer, it worked:** pick 25 s, place 53 s, the brick in the bowl's centre (run
    `20261117T082506`).
  - **Centring took 5 looks:** the bowl's box was cut off at the image edge at first.
- **Open:**
  - the desk arm needs a way to know a container's height (or a measurement of it);
  - tall containers need a tilted place;
  - a run's first move is now retried with fresh targets, logged, and still to be explained.

## Bowl places: the reach limit and cut-off boxes, Nov 17 (morning)

**Runs** (pick, then place in a bowl; the bowl's height from the owner):

| Run | Brick, bowl | Result |
|---|---|---|
| `20261117T085907` | light green, paper bowl (6.2 cm) | placed, 6 looks to centre, let go 22.0 cm out |
| `20261117T090017` | light green, paper bowl | refused at the wrist flex's limit at 21.9 cm; the bowl's centre ~23 cm out |
| `20261117T090338` | light green, paper bowl (moved closer) | placed, 7 looks, 20.1 cm |
| `20261117T090939`, `T091138` | dark green | landing stopped 1.5-1.7 cm up (false contact), at 25.1 and 23.4 cm out |
| `20261117T091019` | dark green | reach refused at 25.6 cm (a sighting cut off at the frame's bottom passed the reach check) |
| `20261117T091316` | dark green, paper bowl | **stopped before moving:** the bowl's centre out of reach (~23 cm) |
| `20261117T092203` | dark green, grey paper bowl (2.5 cm) | placed, 3 looks |
| `20261117T092409` | dark green, grey bowl further out | **let go beside the bowl:** box cut at top and left read 1.4 cm off |
| `20261117T092848` | same spot, with the fixes | placed in the centre, 3 looks (one by the near edge) |

**Reach.** Held at the release height pointing down, the arm reaches ~22 cm from the pan axis
(releases at 21.7-22.0 cm; refusals at 21.9 cm). [`over_container_by_arm`](../../packages/brain/src/gemma_bot/brain/actions.py) now plans the move to
the bowl's estimated centre before each step, nothing sent, and stops with "out of reach" if the
planner refuses (run `091316`). The brick is still held then; the run folds with it.

**Cut-off boxes.** With the tall bowl a few cm under the camera, it fills the frame, and its far
rim is cut off by the image's top for the first 3-5 looks. The old centre (far edge plus half
the width, [`round_centre`](../../packages/brain/src/gemma_bot/brain/goals.py)) then stays put, 3-7 cm short, and the arm creeps in 1.6 cm steps.

- **Near edge:** [`geometry.opening_by_near_edge`](../../packages/brain/src/gemma_bot/brain/geometry.py). When the box's top is at the frame's (0), both
  sides show and the near rim ends above the held brick's bottom (`grasp_box`), the centre is the
  near rim's middle plus half the width, both located on the rim's plane by the camera model.
  Replayed on the logged looks of runs `082506`, `085907`, `090338`: 0.2-0.7 cm off where the
  arm let go (the old rule 3-7 cm; the same rule in image units 1.1-1.6 cm, as the view isn't
  linear that close). On the robot (`092848`, look 1) it was within ~1 cm.
- **Never over a cut-off box:** a box touching the frame's top, left or right isn't accepted as
  centred; the arm moves and looks again (run `092409` let go beside the bowl on such a box).
- No new parameters: "cut off" is a box edge exactly on the frame's edge (the model returns 0
  or 1 there).

**Open:**

- **Landings past ~21 cm stopped high** (fixed Nov 17, afternoon). Both landings at 23.4 and 25.1 cm stopped 1.5-1.7 cm up
  ("held up ~2 mm"); the 20/20 verification's landings were all at 16.1-21.2 cm. The search
  takes sightings out to 24 cm, so its reach check lets through spots the landing can't do.
  Why (Nov 17, afternoon; [`tools/far_landings.py`](../../tools/far_landings.py), empty jaws straight ahead, 2 per radius):
  - **Reach alone isn't it:** straight down from the hover to the look height and on, 8 of 8
    landed clean at 21-24 cm (run `20261117T171919`), the arm hanging < 1 mm below its command.
  - **The pick's last steps are:** after its last centring step (`move_measured`, forward) and
    the 5 mm step back for room at the fixed jaw, the arm starts the descent 6-8 mm below its
    command at every radius. At 21 cm that sag stays put (drift 0.3-0.5 mm/s, 2/2 clean); from
    22 cm out it eases as the arm comes down (7-9 mm/s), and the watch reads "held up" 15-17 mm
    up: 22 cm 1/2 clean, 23 and 24 cm 0/2 (run `20261117T172042`). The pick's own runs at 23.4
    and 25.1 cm matched (`090939`, `091138`).
  - **I 8 doesn't fix it:** the sag at the start shrinks to 1-4 mm, but the watch still fired
    15-21 mm up at 22 and 24 cm (0/2 each) while 21 and 23 cm were clean (run `20261117T172150`).
  - **The arm's geometry doesn't explain the easing** (a fixed joint sag gives the same height
    error, within 0.2 mm, at both ends of the descent).
  - **It's the order of the last two steps:** at 23-24 cm, the room step on its own 2/2 clean;
    the room step first and then a measured step forward, 6/6; a measured step back instead of a
    plain one, 1/6. A step back towards the arm right after a forward correction is what leaves
    the arm easing on the way down.
  - **Why (each joint's measured less commanded angle during the descent, 23.5 cm, runs
    `20261117T175459`, `T175515`):** after the step back, the shoulder lift sits 2.2-2.5 deg
    past its command, on the side the descent then drives it towards. Its command sweeps up to
    where it already is and the joint doesn't move for ~0.8 s (+2.5 -> +0.3 deg), so the TCP
    falls slower than commanded: ~7 mm at the tips, the "held up". Over and back, the shoulder
    ends 0.6 deg off; the elbow ends 1.4 deg off but catches up in 0.3 s, before the watch
    learns its baseline.
  - **Fixed (owner's choice, Nov 17):** [`room_at_the_fixed_jaw`](../../packages/brain/src/gemma_bot/brain/actions.py) steps twice the room towards the
    fixed jaw, then back by the room with `move_measured`, so the last move before the descent
    goes outwards. No new number. Empty-jaw landings: 6/6 clean at 23-24 cm. Picks of the dark
    green brick, each put down 22-24 cm out (run `20261117T173436`): 8 of 8 held and placed; the
    7 landings at 22.1-24.4 cm all clean, the gap flat (-1.1 to +0.8 mm/s).
- **The search's reach check takes cut-off sightings:** a brick boxed at the frame's bottom was
  located nearer than it was and passed (run `091019`). The same "cut-off box" rule applies.
- **A cut-off box reading "nearly there"** moves in small steps until the edge comes into view:
  more looks, not a miss.
- **A container's height:** skipped (owner, Nov 17). It's specific to a wrist-camera-only arm;
  an arm with a stereo camera measures it.
- **Name objects by their real colour:** the dark green brick was first asked for as the "light
  green block" (the fast model found it anyway). The owner: describe colours correctly.

## The integral gain (I), Nov 17 (afternoon; branch `desk-i-gain`)

> The branch was merged into `main`, and has since been deleted.

The question: does an I term on the servos make pick-and-place better? A P-only servo stops
short under the arm's weight. [`so101-desk-server --i-coefficient N`](src/gemma_bot/so101_desk/server.py) sets the STS3215's
`I_Coefficient` on the shoulder lift and elbow (P 24, D 32 as before; the others I 0); the
executor now reports every motor's temperature. [`tools/i_gain_trials.py`](../../tools/i_gain_trials.py) runs the probe (five
poses, the measured TCP against the command for 4 s, then 60 s at rest), three empty-jaw
landings, and N picks of the dark green brick each put down at a seeded spot 16-21 cm out.

**Ladder** (probe, then contact; runs `20261117T1623..1642`):

| I | Settled error | Overshoot | Settles | Empty-jaw landings (target 4 mm) |
|---|---|---|---|---|
| 0 | 4-9 mm short and low, flat | ≤ 1.8 mm | never | (not run: the brick under the spot) |
| 1 | 0.5-2 mm | ≤ 0.7 mm | 2-4 s | 5.3-6.3 mm |
| 2 | 0.3-2 mm | ≤ 0.8 mm | 1-4 s | 5.4-7.1 mm |
| 4 | 1.4-3.1 mm past | ≤ 2.0 mm | ~1 s | 4.9-5.2 mm |
| 8 | ≤ 2.2 mm | ≤ 1.1 mm | < 1 s, mostly during the move | 4.7-4.8 mm |
| 16 | ≤ 2 mm | ≤ 1.9 mm | < 1 s | 4.0-5.2 mm |

No buzzing reported. At rest (folded on the table), the elbow's load climbs to 150-180 in 60 s
for any I ≥ 2 (30-60 at I 0): the integral winds up against the rest. The heat was small: the
elbow went from 23 to 26 °C over the whole session (29 °C once at I 16), with no rise during the rests.

**Trials** (10 each, the same seeded spots):

| I | Run | Held | Placed | Looks | s | Last-look shortfall | Pre-close along, median |
|---|---|---|---|---|---|---|---|
| 0 | `20261117T162541` | 10/10 | 10 | 8.0 | 23.7 | 6.8 mm (max 7.9) | 6.2 mm |
| 8 | `20261117T164859` | 10/10 | 10 | 8.4 | 24.5 | 1.2 mm (max 1.8) | 3.8 mm |
| 16 | `20261117T164321` | 9/10 | 9 | 8.0 | 22.0 | 1.0 mm (max 1.6) | 13.0 mm |

- **The arm goes where it's told:** the last look's shortfall falls from ~7 mm to ~1 mm.
- **But the picks don't get better:** the wrist camera's servoing already takes out the
  shortfall (it's in the loop), so looks, time and holds are the same at I 0 and 8.
- **I 16 gave a false contact** (trial 4): at the start of the landing the arm moved 1.0 mm
  against a 5 mm command, and "not following from the start" stopped it 30 mm up. The integral
  changes how the arm starts to follow a step, and that is what the contact watch reads.
- The "along" numbers come from a colour threshold on the pre-close frame, with 22-31 mm
  outliers at every I, so read them loosely.

**Decision (owner):** use I 0 for now (the default). **I 8 is promising:** the arm lands about
1 mm from the command instead of about 7 mm short, it held 10 of 10, and the landings were the
tightest (4.7-4.8 mm). Pick-and-place doesn't need it yet, and it costs wind-up at rest and a
change to what the contact watch reads (I 16's false contact). Try `--i-coefficient 8` where
open-loop accuracy matters: moves without a look after them, a held load that sags, or an
arm without a wrist camera to correct the shortfall.

## The whole task from one request (plan-brain), Nov 17 (evening)

`GEMMA_BOT_ROBOT=so101_desk uv run plan-brain "put the dark green block in the grey paper bowl"
--height "grey paper bowl=0.025"`. The planner now works from the wrist frame alone when the robot
has no base ([`task_loop.required_cameras`](../../packages/brain/src/gemma_bot/brain/task_loop.py), the prompt says which images it gets); the front-camera
locate step is skipped; `--height` gives an object's height (the name must match the planner's,
which keeps the request's words). Plan ~6 s from the rest frame.

| run | brick | bowl | result | pick / place | note |
|---|---|---|---|---|---|
| `20261117T192400-plan` | ~23.5 cm, 8 cm left | ahead, right | ok, 56 s | first try / 3 looks | |
| `20261117T192607-plan` | ~21 cm, 3 cm right | ~13 cm left, out of the start view | ok, 58 s | first try / 2 looks | search found it on view 4 |
| `20261117T192731-plan` | ~22.5 cm, far right | ~13 cm left | ok, 63 s | first try / 5 looks | bowl under the held brick and jaws |

3 of 3. Paused here (owner switched to LeKiwi). Still to run: the bowl at 21–22 cm, the two on
opposite sides, ~10 runs in all.

- **The place search revisits a side:** it goes centre, left, centre, right, centre, left, far left,
  so the same left view twice before going further (run 2), though the bowl was at the left edge of
  the plan frame.
- **A bowl right under the jaws is mostly hidden** by the held brick and the jaws: two looks 2.5 cm
  apart gave the same box (not stale frames: consecutive frames differ), so two centring steps were
  wasted (run 3).

## Camera controls on the page, on the Mac, Nov 17 (night)

The page's camera panel (exposure, brightness, gain, ...) was LeKiwi-only: it drives
`v4l2-ctl`, which macOS doesn't have. [`camera_controls_uvc.py`](../../packages/executor/src/gemma_bot/executor/camera_controls_uvc.py) (gemma_bot.executor) sends the same
UVC requests over USB ([pyusb](https://pypi.org/project/pyusb/) + [libusb-package](https://pypi.org/project/libusb-package/), macOS-only dependencies of this package), a
backend for the same `CameraControls`, so the page and routes are unchanged. Probed on the wrist
camera (Innomaker U20CAM, 0c45:6366, LeKiwi's wrist model): every control reads and sets while
[OpenCV](https://github.com/opencv/opencv-python) streams, frames unaffected; values match LeKiwi's v4l2 listing. The executor offers the
controls when it has one camera and finds one UVC USB device; kept in
`~/.config/so101_desk/camera_controls.json`, applied at start, after a reconnect, and when the
camera comes back on its defaults.
