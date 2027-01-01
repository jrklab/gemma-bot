# LeKiwi

[LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi) is an [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm on a three-wheel omni base, with a front camera and a wrist camera. Its
executor runs on the robot's Raspberry Pi as a service, and the brain runs on your computer and
talks to it over a cable or the robot's Wi-Fi. At the end of this page, LeKiwi drives to a
brick on the floor, picks it up and puts it in a cup or next to another brick, from a typed or
spoken task.

| Red brick into the paper bowl | Tennis ball into the box |
|---|---|
| [![LeKiwi picking up a red brick and putting it in a paper bowl, from a typed task](lekiwi_demo_brick.jpg)](https://youtu.be/6YS1kqHdCO8) | [![LeKiwi picking up a tennis ball and putting it in a box, from a typed task](lekiwi_demo_ball.jpg)](https://youtu.be/KieGWsDwWtI) |

Two typed tasks in real time (Dec 1), each with the brain's output on the left, trimmed to its
key lines, and both cameras on the right:
- **[The red brick](https://youtu.be/6YS1kqHdCO8)**, `plan-brain "put the red brick in the paper bowl"` (run
  `20261201T222104-plan`, 131 s). The first place attempt drove to where the bowl was first seen
  and didn't find it there; the retry found it and placed the brick.
- **[The tennis ball](https://youtu.be/KieGWsDwWtI)**, `plan-brain "put the tennis ball into the box"` (run
  `20261201T223036-plan`, 84 s, no retries). The box is found by the marker on its side.

The commands are in [step 7](#7-pick-and-place-from-a-typed-task).

**Before you start:** finish [computer.md](computer.md) first, including its check in
simulation. This page doesn't need the desk arm's ([so101_desk.md](so101_desk.md)); the two robots
are set up independently.

**The page has two parts:**
- **[Part A, one-time setup](#part-a-one-time-setup):** the parts, the Pi and its service, the
  link, the gamepad and calibration (steps 1-5).
- **[Part B, every session](#part-b-every-session):** what you do each time you use the robot.
  Power it on, start the model servers, bring up the link, run tasks, then shut down (steps 6-9).
- **[Reference](#reference):** single moves for checking and debugging, safety, limits and
  troubleshooting (steps 10-13).

> **Tested:** the brain on macOS, and the Pi as described below, which is how this robot runs
> (checked on its Pi, Nov 27).

## Part A: one-time setup

### 1. What you need

| Part | Notes |
|---|---|
| LeKiwi | built following the [LeKiwi guide](https://github.com/SIGRobotics-UIUC/LeKiwi): SO-101 arm (motors 1-6) and three wheel motors (7-9), all STS3215 on one bus, through a CH341 USB serial adapter |
| Wheels | the printed **108 mm** [omni wheels](https://www.thingiverse.com/thing:7079216). The wheel radius the odometry uses is measured in [step 5.5](#5-calibrate) (49.8 mm on our robot, Dec 2) |
| Raspberry Pi 4 | **a solid 5.1 V / 3 A supply.** On a weak one, the Pi throttled and the motor bus dropped |
| Cameras | front and wrist, the same model (Innomaker U20CAM), 640 × 480 MJPG. Front in USB port 1.2, wrist in port 1.1 (they're told apart by port) |
| Link | an Ethernet cable and a USB LAN adapter for your computer (recommended), or the robot's own Wi-Fi hotspot |
| Gamepad | a Bluetooth gamepad paired to the Pi. **Its RB button is the emergency stop**, so keep it in hand |
| Calibration boards | three [ChArUco](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html) boards printed at **100 %** from [`packages/brain/src/gemma_bot/brain/calibration/targets/`](../../packages/brain/src/gemma_bot/brain/calibration/targets): [`wrist_charuco_10x7_25mm`](../../packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_a4.pdf), [`front_charuco_7x5_35mm`](../../packages/brain/src/gemma_bot/brain/calibration/targets/front_charuco_7x5_35mm_a4.pdf), [`side_charuco_7x5_35mm`](../../packages/brain/src/gemma_bot/brain/calibration/targets/side_charuco_7x5_35mm_a4.pdf) (A4 or letter) |
| Space and objects | a clear floor, about 1 × 1.5 m; LEGO 2 × 4 bricks; a paper cup |

### 2. The Raspberry Pi

**2.1 Operating system.** Raspberry Pi OS (64-bit), the 2025-10-01 release (Debian 13
"trixie", the full desktop image), on a Raspberry Pi 4 Model B. That's what this robot runs.
Flash it with [Raspberry Pi Imager](https://www.raspberrypi.com/software/), enabling SSH and a user account there. The steps below use
the user `<user>`; use your own.

**2.2 The repository and the executor's packages.** The Pi installs only what the executor
needs, not the brain:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/Work && cd ~/Work && git clone https://github.com/jrklab/gemma-bot.git gemma-bot && cd gemma-bot
uv venv --python 3.12
uv pip install -e packages/protocol -e packages/models -e packages/feetech -e packages/executor -e embodiments/lekiwi
```
If the Pi has no internet (for example, it's on its own hotspot), bring the repository over as
a git bundle and install offline, as [`embodiments/lekiwi/lekiwi_web_server.md`](../../embodiments/lekiwi/lekiwi_web_server.md) describes:
```bash
# on your computer
git bundle create /tmp/gb.bundle <branch> && scp /tmp/gb.bundle lekiwi:/tmp/
# on the Pi
cd ~/Work/gemma-bot && git pull --ff-only /tmp/gb.bundle <branch>
~/.local/bin/uv pip install --offline --python .venv/bin/python --no-deps --no-build-isolation \
    -e packages/protocol -e packages/models -e packages/feetech -e packages/executor -e embodiments/lekiwi
```
([`packages/feetech`](../../packages/feetech) is the servo bus; [`packages/executor`](../../packages/executor), the server and web page every robot shares.)

**2.3 Try the executor by hand,** first without motors, then with them:
```bash
cd ~/Work/gemma-bot
.venv/bin/lekiwi-server --mock                       # no hardware: the web page should load
ls /dev/serial/by-id/                                # the servo adapter: usb-1a86_USB_Serial-if00-port0
.venv/bin/lekiwi-server --allow-uncalibrated \
    --port-name /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0
```
**Prop the wheels off the ground** before the first run with motors.

**2.4 Run it as a service** (`lekiwi-web`), so it starts at boot and restarts if it fails.
This is the robot's unit, as it runs on its Pi (`<user>` is the Pi's login):
```ini
# /etc/systemd/system/lekiwi-web.service
[Unit]
Description=LeKiwi web control server (gemma-bot executor: /v1 auto mode, web app, gamepad)
After=network.target bluetooth.target
Wants=bluetooth.target

[Service]
Type=simple
User=<user>
WorkingDirectory=/home/<user>/Work/gemma-bot
ExecStart=/home/<user>/Work/gemma-bot/.venv/bin/lekiwi-server --port 8000 --port-name /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 --ssl-keyfile /home/<user>/Work/gemma-bot/embodiments/lekiwi/src/gemma_bot/lekiwi/certs/key.pem --ssl-certfile /home/<user>/Work/gemma-bot/embodiments/lekiwi/src/gemma_bot/lekiwi/certs/cert.pem --ssl-port 8443 --allow-uncalibrated
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```
The `--ssl-*` options serve the [Quest](https://www.meta.com/quest/) VR page on :8443 ([`embodiments/lekiwi/CONTROLS.md`](../../embodiments/lekiwi/CONTROLS.md#quest-2-vr)).
Without VR, leave them out. The certificate isn't in the repository. Make a self-signed one on
the Pi:
```bash
mkdir -p ~/Work/gemma-bot/embodiments/lekiwi/src/gemma_bot/lekiwi/certs && cd $_
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout key.pem -out cert.pem -subj "/CN=lekiwi"
```
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now lekiwi-web
systemctl status lekiwi-web
sudo journalctl -u lekiwi-web --since '10 min ago'     # its log
```
After power-on, allow about 2 minutes: the service starts at boot, and the cameras can take up
to ~90 s more to deliver frames.

### 3. Connect your computer to the robot

Pick one:
- **Ethernet cable (recommended, ~17 ms).** Both ends have fixed addresses, with no DHCP: on
  your computer, give the USB LAN adapter `10.55.0.1/24` (no router); on the Pi, `eth0` is set
  to `10.55.0.102/24` ([NetworkManager](https://networkmanager.dev/docs/api/latest/nmcli.html), `ipv4.method manual`, gateway `10.55.0.1`).
  ([`networking_setup.md`](../../embodiments/lekiwi/networking_setup.md) describes the earlier setup, a Linux computer serving DHCP.)
- **The robot's Wi-Fi hotspot `LeKiwi-RoboNet`.** Join it from your computer; the Pi is
  `10.42.0.1`. Your computer has no internet while on it, which is fine, since the models run
  locally. Setting up the hotspot on the Pi is in [`embodiments/lekiwi/networking_setup.md`](../../embodiments/lekiwi/networking_setup.md)
  ([step 3](../../embodiments/lekiwi/networking_setup.md#step-3--raspberry-pi-create-the-lekiwi-robonet-hotspot)). To read its password:
  `ssh lekiwi 'sudo nmcli -s -g 802-11-wireless-security.psk con show LeKiwi-RoboNet'`.
- **Through a [Cereb Hub](https://github.com/MoissanClub/Cereb) (how this robot is connected now).** A Cereb Hub on the computer's USB
  joins the robot's `LeKiwi-RoboNet` hotspot, and the computer keeps its own Wi-Fi and internet.
  It needs a clone of [the Cereb repository](https://github.com/MoissanClub/Cereb) (here `~/Work/Cereb`). Start the route in
  Terminal each session, and leave it running; it needs `sudo`:
  ```bash
  cd ~/Work/Cereb && sudo PYTHONPATH=host "$(which python3)" -m cereb.tools.usb_wifi /dev/cu.usbmodem<N>
  ```
  Leave out its `--default-route` option: that sends all of the computer's internet traffic
  through the Hub, and the robot's hotspot has no internet (Dec 1: GitHub stopped answering).
  The Pi is then at `10.42.0.1`. The Hub is a USB serial device like the desk arm's servo board,
  so check `ls /dev/cu.usb*` and don't confuse the two. The Cereb repository and the Hub's setup
  aren't part of this repository.

Don't use a shared office or home Wi-Fi. Replies took 0.2-1.5 s, and the Pi stops any motion
that goes too long without the brain's heartbeat.

The brain finds the robot on whichever link is up (`10.55.0.102`, then `10.42.0.1`, then
`raspberrypi.local`). To name it yourself, pass `--robot http://<address>:8000` or set
`GEMMA_BOT_EXECUTOR_URL`. Check the link:
```bash
curl -s -m 3 http://10.55.0.102:8000/v1/status | head -c 120; echo      # {"mode":"gamepad",...
```
An SSH key and a host alias (`lekiwi`) in `~/.ssh/config` make the Pi commands below shorter.

### 4. The gamepad and the web page

**Pair the gamepad** on the Pi with `bluetoothctl`: `power on`, `scan on`, then `pair`,
`trust` and `connect` with its address ([`embodiments/lekiwi/CONTROLS.md`](../../embodiments/lekiwi/CONTROLS.md#one-time-bluetooth-pairing-on-the-pi) has the details).

| Control | Does |
|---|---|
| **RB (hold)** | **emergency stop** |
| any stick | takes control from the brain at once |
| A | switches between base and arm modes |
| LB | cycles the speed |
| B | folds the arm to rest |

If the gamepad disconnects, the robot stops all motion.

The web page is at **http://10.55.0.102:8000** (or `http://10.42.0.1:8000`). It has Base, Arm
and Record tabs and a **STOP** button (also Esc or Space). **Close the page during brain runs:**
its video stream (~11 Mbit/s) slows the link.

### 5. Calibrate

Nobody moves the robot by hand: it probes its joints' ends, fits its cameras and zeros from the
boards, and touches the floor. It also works on a brand-new arm; a full run took 8.4 min.

**5.1 The scene** (details and a diagram: [`packages/brain/src/gemma_bot/brain/calibration/CAMERA_CALIBRATION.md`](../../packages/brain/src/gemma_bot/brain/calibration/CAMERA_CALIBRATION.md))
1. Glue each printed board flat onto stiff card. Check the printed scale bar measures 99.5-100.5 mm.
2. **[Wrist board](../../packages/brain/src/gemma_bot/brain/calibration/targets/wrist_charuco_10x7_25mm_a4.pdf), flat on the floor**, centred on the arm, its near edge ~6 cm from the robot's
   front edge. Tape it down.
3. **[Front board](../../packages/brain/src/gemma_bot/brain/calibration/targets/front_charuco_7x5_35mm_a4.pdf), upright**, facing the robot, ~50-55 cm from its front edge, propped so it can't tip.
4. **[Side board](../../packages/brain/src/gemma_bot/brain/calibration/targets/side_charuco_7x5_35mm_a4.pdf), upright**, beside the robot, ~50-60 cm from its side, on either side.
5. Keep ~30 cm clear behind the robot. Fold the arm at rest, with nothing in its reach.
6. Keep the computer awake and plugged in, and close the robot's web page.

**5.2 [Run it](../../packages/brain/src/gemma_bot/brain/calibration/calibrate_all.py)** from the brain's computer. Measure the board's thickness with a ruler (1.25 mm here):
```bash
uv run python -m gemma_bot.brain.calibration.calibrate_all --board-thickness 0.00125 --check-only   # no motion
uv run python -m gemma_bot.brain.calibration.calibrate_all --board-thickness 0.00125
```
It runs **coarse** (joint ends), **position**, **fine** (cameras and joint zeros), **floor**
(three floor touches) and **gripper** (the opening curve, on a 2 × 4 brick).
- It passes when the touches agree within 3 mm.
- Results go to [`configs/lekiwi/calib.json`](../../configs/lekiwi/calib.json), and the motors' calibration to
  `~/.cache/huggingface/lerobot/calibration/robots/lekiwi/kiwi_sn_0.json` on the Pi.
- A summary and backups go to `runs/<time>-calibrate_all/`.

To restore the previous motor calibration:
```bash
uv run python -m gemma_bot.brain.calibration.self_calibrate --state runs/<time>-calibrate_all/self_calibration.json restore
```

**5.3 Check it:** `/v1/status` should show `"arm_calibration": "calibrated"`. The planner
refuses to run on a `provisional` arm.

**5.4 [Teach the grasp point](../../packages/brain/src/gemma_bot/brain/calibration/teach_grasp.py)** (optional, recommended):
```bash
uv run python -m gemma_bot.brain.calibration.teach_grasp "red block" --write --close
```
It asks the main model where the brick is, so start the model servers first
(`tools/start_models.sh`, [step 6](#6-start-a-session)). Put the brick between the open jaws by
hand, then press Enter.

**5.5 [The wheels' rolling radius](../../packages/brain/src/gemma_bot/brain/calibration/drive_test.py)** (once, and again after changing the wheels; ~2 min). Right after
5.2, the robot still at the calibration scene's start, run calibration's drive step on its own;
it uses the cameras just calibrated, so they aren't measured again:
```bash
uv run python -m gemma_bot.brain.calibration.calibrate_all --board-thickness 0.00125 --steps drive
```
- **The scene:** the base drives 20 cm back, forward, left and right, three times each, measured
  by the front camera against the boards. Keep about 25 cm clear behind and to the left: put the
  side board on the right, or move it out of the way.
- **What it measures:** the Pi ends each drive by its odometry, so on the straight legs the
  distance driven over the distance commanded is the true wheel radius over the one it uses
  (0.05 m, for LeRobot's 100 mm wheels, until measured). Our printed 108 mm wheels came to
  49.8 mm (99.7% +/-0.2% over 6 legs, Dec 2, `20261202T194928-calibrate_all`); two 1 m drives
  measured with a tape read ~103 cm for 99 cm of odometry, ~4% more, close enough to keep it.
- **What it writes:** when the straight legs agree within 1%, the radius goes on the Pi beside the
  motors' calibration (`kiwi_sn_0.base.json`) and is used from then on; `/v1/calibration` shows
  it as `measured`. The summary prints it before and after.
- **Check:** run it again; the straight legs should now drive about 100% of the distance.
  `drive_test --write` does the same on its own.

**After a motor swap:** [recalibrate just that joint](../../embodiments/lekiwi/scripts/calibrate_joint.py) on the Pi, with the service stopped:
```bash
sudo systemctl stop lekiwi-web
.venv/bin/python embodiments/lekiwi/scripts/calibrate_joint.py --joint arm_wrist_flex \
    --robot-id kiwi_sn_0 --port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0   # --setup-id-only first for a new motor
sudo systemctl start lekiwi-web
```

## Part B: every session

### 6. Start a session

Do these in order, each time. The brain's commands check the model servers before anything
moves. If one isn't up, they stop with `Model server not ready` and the command to start it.

1. **Power on the robot** on the floor, with the arm folded at rest. The executor's service
   starts by itself. Allow about 2 minutes: the cameras can take up to ~90 s more to deliver
   frames.
2. **Start the model servers** in a terminal of their own, and leave it running
   ([computer.md, section 6](computer.md#6-start-the-two-model-servers)):
   ```bash
   cd ~/Work/gemma-bot
   tools/start_models.sh            # both models (~26 GB); wait for "models ready"
   ```
   Use both models with LeKiwi, not `--small` (step 7 says why).
3. **Bring up the link** you set up in [step 3](#3-connect-your-computer-to-the-robot): plug
   in the cable, or join the `LeKiwi-RoboNet` hotspot, or start the [Cereb Hub](https://github.com/MoissanClub/Cereb)'s route in
   Terminal and leave it running (without `--default-route`):
   ```bash
   cd ~/Work/Cereb && sudo PYTHONPATH=host "$(which python3)" -m cereb.tools.usb_wifi /dev/cu.usbmodem<N>
   ```
4. **Check,** in the terminal you'll run the brain from (use `10.42.0.1` on the hotspot or the
   Hub):
   ```bash
   cd ~/Work/gemma-bot
   curl -s -m 3 http://10.55.0.102:8000/v1/status | python3 -m json.tool | grep arm_calibration   # "calibrated"
   curl -s http://127.0.0.1:8081/health; curl -s http://127.0.0.1:8082/health; echo               # {"status":"ok"} twice
   ```
5. **Turn the gamepad on** and keep it in hand. Once paired (step 4), it reconnects to the Pi by
   itself. Its **RB** is the emergency stop.
6. **Close the robot's web page** if it's open. Its video stream slows the link during brain
   runs.

Then give it a task, typed (step 7) or spoken (step 8). First time on this robot, or after
changing something? Try single moves first (step 10). LeKiwi is the default robot, so the
brain's commands need no `GEMMA_BOT_ROBOT`.

### 7. Pick and place from a typed task

```bash
uv run plan-brain "put the red block in the paper cup"
uv run plan-brain "put the red block next to the green block"
uv run plan-brain --holding "red block" "put the red block in the paper cup"   # already holding it
uv run plan-brain --plan-only "put the red block in the paper cup"           # plan and check only
```
- The main model plans once from both cameras, then each step runs. A failed step folds the
  arm and replans.
- The run ends with `SUCCESS` or `NOT DONE` and `runs/<time>-plan/`.
- **What a task can say:** pick, put *in*, put *next to*, or put the held object down ("drop
  it"; not yet tried on LeKiwi itself). Other relations are refused before anything moves.
- **Don't use `--small` (E2B only) with LeKiwi.** In LeKiwi's simulation it finished 2 of 10
  tasks against 7 of 10 with both models, and it reported success for 5 that had failed
  ([computer.md](computer.md), [section 6.1](computer.md#61-the-small-option-e2b-only)). Use both models.

### 8. Pick and place by voice

Set up voice first ([computer.md](computer.md), [step 7](computer.md#7-voice-optional)). Then, in **Terminal** (on Ubuntu, a
terminal on the desktop; tested with LeKiwi from macOS only):
```bash
uv run voice-brain                    # --lang en | zh | auto
```
1. Press **Enter**, then say the task.
2. It reads the plan back. Say **"go"** or **"cancel"**.
3. Say **"stop"** to stop. It takes 1-2 s, so the gamepad's RB and the web STOP stay the
   emergency stops.

### 9. End a session

1. **Stop the brain:** `plan-brain` and `run-skills` end by themselves when the task does
   (Ctrl-C stops one early); quit `voice-brain` by typing `q` then Enter.
2. **Fold the arm** with the gamepad's **B** if a run didn't end folded.
3. **Stop the model servers:** Ctrl-C in their terminal. That frees their memory (~26 GB).
4. **Stop the Cereb Hub's route** (Ctrl-C in its Terminal), if you used it.
5. **To switch the robot off,** fold the arm first: its motors go limp without power. Shut the Pi
   down first (`sudo poweroff` on the Pi), then cut the power.

## Reference

### 10. Single moves, for checking and debugging

Not needed to run a task. Use them:
- the first time after calibrating, to see each skill work on its own;
- after changing something on the robot;
- to narrow down a failed task: run the step that failed by itself, and look at its frames in
  `runs/<time>-skills-<what>/`.

With the session started (step 6): the robot on the floor with room to turn and drive, a
brick about 0.5-1 m in front of it, the gamepad in hand:
```bash
uv run run-skills land                        # hover at the reach point, touch down, back up, fold
uv run run-skills pick "red block"            # drive to the brick, pick it up
uv run run-skills place-in "red block" --to "paper cup"         # holding it
uv run run-skills next-to "red block" --to "green block"         # holding it
```
Each run prints `[result] ok=True` or the step that failed, and `log runs/<time>-skills-<what>`.

### 11. Stopping and safety

- **The gamepad's RB, or the web page's STOP,** stops everything. Any stick input also takes
  control away from the brain. **B** folds the arm afterwards.
- **Ctrl-C** stops the brain. If the computer sleeps or the link drops, the Pi stops the motion
  itself: it needs the brain's heartbeat.
- Prop the wheels off the ground for any motor test on a table. Restart the service only with
  the arm folded at rest.

### 12. Known limits

- Only "in" and "next to" placements, and putting the held object down.
- Keep objects apart. Two bricks of similar shades can't be told apart.
- A brick hidden behind the cup can make the "is it in?" check wrong.
- Sightings about 1 m away are less reliable than near ones.
- A long drive can end a few cm past its target (about 4% over 1 m, by tape).

### 13. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Model server not ready` | A model server isn't running or is still loading. Start them with `tools/start_models.sh` and wait for `models ready` (step 6). |
| The link check prints nothing | Run `ssh lekiwi 'systemctl status lekiwi-web'`. Check the cable or hotspot, and wait 2 minutes after power-on. |
| "Port is in use" in the service's log | The USB adapter re-enumerated. Check `ls /dev/serial/by-id/`, then `sudo systemctl restart lekiwi-web` (arm folded). |
| A camera's frames stop | The executor reconnects it by itself 2 s in; moves carry on, and the brain waits up to 12 s for a fresh frame. If it doesn't come back, restart the service (arm folded). |
| A run's first move fails with `tracking error ... (blocked or in contact)`, nothing in the way | A camera dropping off USB as the arm moves. On the Pi, `journalctl -k \| grep -i usb`: `USB disconnect` and "error -71 ... Maybe the USB cable is bad?" mean a loose plug (Dec 1: the wrist camera's). Reseat both ends and give its cable slack at the joints. |
| The Pi resets by itself, a camera drops, or a move stalls | Under-voltage: on the Pi, `vcgencmd get_throttled` should print `0x0` (`0x50005`: under-voltage now, CPU throttled to 600 MHz). Charge or swap the battery (the Pi needs a solid 5.1 V / 3 A). |
| `NOT DONE` | Read the failed step in the output, and look at its frames in `runs/<time>-plan/`. |
