# Note for Human NOT Agent

## How to run uv
```bash
uv sync --all-packages --extra operator    # the leader arm and keyboard client need `operator`
```

## LeKiwi's executor on the Raspberry Pi
The Pi runs [`lekiwi-server`](src/gemma_bot/lekiwi/server.py) as the `lekiwi-web` systemd service
([docs/setup/lekiwi.md](../../docs/setup/lekiwi.md#2-the-raspberry-pi), section 2).

## Run teleoperation with SO101 arm + keyboard, only working on host laptop
With [`lekiwi-server`](src/gemma_bot/lekiwi/server.py) running on the Pi, and "Leader arm + keyboard" selected in its web page
(see [CONTROLS.md](CONTROLS.md)):
```bash
uv run python -m gemma_bot.lekiwi.leader_keyboard_client \
    --server ws://raspberrypi.local:8000/ws/control --leader-port /dev/ttyUSB0 --leader-id leader_arm_1
```

## Run teleoperation with gamepad
The gamepad pairs with the Pi and is read by [`lekiwi-server`](src/gemma_bot/lekiwi/server.py) itself ([gamepad_input.py](../../packages/executor/src/gemma_bot/executor/gamepad_input.py); see [CONTROLS.md](CONTROLS.md)).

## Calibrate the leader arm
[`leader_keyboard_client`](src/gemma_bot/lekiwi/leader_keyboard_client.py) calibrates the leader arm the first time it connects to it, when it has
no calibration file ([`leader.py`](src/gemma_bot/lekiwi/leader.py), `calibrate()`).

## Calibrate LeKiwi
[`calibrate_all`](../../packages/brain/src/gemma_bot/brain/calibration/calibrate_all.py) ([docs/setup/lekiwi.md](../../docs/setup/lekiwi.md#5-calibrate), section 5).

## How to connect Gamepad to Laptop via Bluetooth
1. Make sure the controller is turned off.
2. Press and hold X + Home simultaneously for 2–3 seconds.
3. The LED indicator will start flashing rapidly (green in my case).
4. Open your laptop's Bluetooth settings and search for devices.
5. Bluetooth Name: Look for "Gamepad"
6. Click to pair, and the LED will remain solid once connected. or when you SSH to the laptop, use "bluetoothctl" in the terminal:
    -Type "scan on" to find the MAC address. ("A0:5A:5D:AC:B9:5F")
    -Type pair [MAC Address]
    -Type trust [MAC Address] to ensure it reconnects automatically.
    -Type connect [MAC Address] to connect
    -Other commands, disconnect[MAC Address], and remove [MAC Address]

## Task runs over the Cereb Hub, Nov 17 (evening)

- "grab the tennis ball and put it into the box" (`20261117T193723-plan`): ok, 73 s. The marker
  approach drives back ~1.5 cm after its long drive, then in again after the arm rises: expected.
  The marker always measures ~6% more travel than the wheel odometry (1.054-1.069 over four drives,
  Nov 15 and 17), so the ~27 cm drive ends 1.4-1.6 cm past the stop, just over `REACH_TOL_M`.
  Which one is off (marker scale or wheel odometry) needs a tape-measure check; not done.
- `run-skills trials "red block" --n 5 --back 0.40` (`20261117T194247-skills-trials`): 5 of 5,
  each on the first landing, 51-59 s.
- "pick the red brick and put it into the paper bowl", both ~1 m off at the start
  (`20261117T194802-plan`): ok but 197 s. The pick: the far brick's fast and main boxes disagreed,
  so a full look-round, two retries. The place: the approach started from the bowl remembered at
  ~1 m, and its track allows no range error when started from memory (`start_from_memory` sets 0;
  a fresh sighting's track gets `front_range_error`), so the real bowl, seen 11-12 cm further
  along the line of sight, was rejected as "jumped" for 8 looks; the retry from a fresh look
  worked. Owner: no fix for now.
- The same task with both close in front (`20261117T195617-plan`): ok, 88 s, no retries.

## Open (Nov 17 night, owner's list; none started)

1. A track started from memory allows no range error (`start_from_memory` sets 0): a far-seen
   object is then rejected as "jumped" when seen 11-12 cm further along the line of sight
   (`20261117T194802-plan`). Fix: carry over the remembered sighting's `front_range_error`.
   Owner: parked.
2. Far sightings (~1 m): the fast and main models' boxes disagree, so a full look-round. A
   limit of seeing at that range, not a rule; maybe drive closer before trusting one.
3. The marker reads ~6% more travel than the wheel odometry (the ~1.5 cm back-off). Owner:
   fine; a tape-measure check would show which is off.
4. The brain's round-object aim (found in the sim, Nov 18; [`docs/simulation.md`](../../docs/simulation.md), "Phase 4, the
   sim-only failures"). Without a grasp teach the aim puts a ball's near side 4-5 mm into the
   fixed jaw (the camera model has no arm sag; the sim's sag is the robot's), and across the
   jaws the aim depends on the outline's height: right at the ball's middle (32 mm), 4.5 mm off
   at the robot's 42 mm. In the sim 4 of 5 ball landings met a jaw on the ball. May be why the
   robot's Nov 15 ball landings met the top at 5-6 cm. Owner: noted, look after the sim's
   step 2 (replay, camera matching).

5. The approach trapped at a remembered place (found in the sim, Nov 18; seen in the robot's
   logs: 10 of 11 approaches from memory never saw the object again, the Nov 15 place failed).
   Fixed on branch `brain-sim-findings` (merged, since deleted; `MEMORY_ARRIVED_LOOKS`): 3 of 3 robot runs done, Nov 18
   (`docs/simulation.md`, ["The sim's findings on the robot"](../../docs/simulation.md#the-sims-findings-on-the-robot-branch-brain-sim-findings-nov-18-evening)).

## The wheels: 108 mm, LeRobot's code assumed 100 (Nov 18)

The wheels are printed: "Easy Omniwheel for ST3215 Servo" by teknoman117,
https://www.thingiverse.com/thing:7079216 (CC BY-SA): effective 108 mm diameter (core 100 mm,
18 rollers of 20 mm). `LeKiwi._body_to_wheel_raw` / `_wheel_raw_to_body` ([`gemma_bot.lekiwi.robot`](src/gemma_bot/lekiwi/robot.py), ported from [LeRobot](https://github.com/jrklab/lerobot/blob/548f2ec/src/lerobot/robots/lekiwi/lekiwi.py)) use
`wheel_radius=0.05`, so the base travels ~6% further than commanded and than its odometry says
(the marker against the odometry: 1.054-1.069 over four drives, a rolling radius of ~53.1 mm; the
marker agrees with the front camera's floor geometry, so it's the wheels). That's the marker
approach's ~1.5 cm back-off. Since Dec 2 the radius is a measured value, not code:
`calibrate_all --steps drive` (or `drive_test --write`) measures it from the straight legs and
stores it on the Pi (`<id>.base.json`), and both wheel conversions use it
([docs/setup/lekiwi.md](../../docs/setup/lekiwi.md), step 5.5; issue #3).

Measured on the robot, Dec 2 (`20261202T194928-calibrate_all`, after a power swap, `0x0`): the
straight legs drove 99.7% +/-0.2% (6 legs; sideways 100.0%), so 50.0 -> 49.8 mm written. Not the
~53 mm the marker implied. Two 1 m drives back (odometry 0.990 m each) measured ~103 cm by tape:
~4% more than the odometry, so the front camera's board measurement may read a few % short, and
the marker's 1.054-1.069 is mostly the marker's own scale. Owner: close enough, keep the camera
value.

## Demo runs, power and the wrist camera's plug (Dec 1)

- **Under-voltage:** the first runs failed at their first move. `vcgencmd get_throttled` was
  `0x50005` (under-voltage now, throttled to 600 MHz), and the Pi reset by itself once. A
  swapped battery fixed it (`0x0`, 1.5 GHz).
- **The wrist camera's plug:** with good power, the first move still failed ("tracking error
  27.5 deg"). The kernel log: `usb 1-1.1: USB disconnect` 0.7 s into the move, then "error -71
  ... Maybe the USB cable is bad?", back 3 s later. Reseated, it stayed up through gamepad moves
  and both demo runs.
- **Why a camera dropout stopped the arm,** fixed in `edd2f04`: `LeKiwi.is_connected` counted
  the cameras, so while the watchdog reconnected one, every `send_action()` raised "not
  connected". Now the motors need only the bus, only the camera without frames is reconnected,
  and the brain waits up to 12 s for a fresh frame ([CONTROLS.md](CONTROLS.md), "Camera feed
  freezes or drops"). Checked on the robot by unbinding the wrist camera's USB mid-move, three
  times: the move done on time each time.
- **Demo videos** ([docs/setup/lekiwi.md](../../docs/setup/lekiwi.md)):
  - "put the red brick in the paper bowl" (`20261201T222104-plan`): SUCCESS, 131 s. At planning
    time the main model boxed the brick's spot for the bowl too (both remembered ~0.56 m ahead);
    the first place attempt found no bowl there, the retry found it ~0.3 m to the left.
  - "put the tennis ball into the box" (`20261201T223036-plan`): SUCCESS, 84 s, no retries.
- **The Pi's clock** was ~1,313,545 s (15.2 days) behind the Mac's (no network time on the
  Hub's hotspot); the brain's client measures the offset, so runs are unaffected.
