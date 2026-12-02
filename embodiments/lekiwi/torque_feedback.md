# Torque Feedback for Teleoperation

Torque feedback lets the operator **feel** resistance on the leader arm that mirrors what the follower arm is experiencing. When the follower arm collides with an object or reaches its joint limits, the leader arm stiffens proportionally, giving the human operator a haptic cue.

---

## 1. Motor Registers

### Reading load from the follower arm

| Register | Address (STS/SMS) | Size | Direction | Description |
|---|---|---|---|---|
| `Present_Load` | `0x3C` (60) | 2 bytes | Read-only | Current motor load. Uses **sign-magnitude encoding**: bit 10 is the sign (direction), bits 0-9 are the magnitude (0–1000, where 1000 = 100% load). |

The bus ([`gemma_bot.feetech`](../../packages/feetech)) decodes the sign-magnitude value, and LeKiwi's
`get_observation()` takes its `abs()`, so the load is always non-negative.

The speed for the speed gate (below) isn't read from `Present_Velocity`. `LeKiwi._arm_speeds()`
works it out from the change in each arm motor's position since the previous read, through its
calibration range, in the same unit as `Present_Velocity` (raw steps/s):

```python
# src/gemma_bot/lekiwi/robot.py  LeKiwi.get_observation()
arm_load = self.bus.sync_read("Present_Load", self.arm_motors)
arm_load_state = {f"{k}.load": abs(v) for k, v in arm_load.items()}
...
arm_speed_state = {f"{k}.speed": v for k, v in self._arm_speeds(arm_pos, start).items()}
```

### Writing torque limit to the leader arm

| Register | Address (STS/SMS) | Size | Direction | Description |
|---|---|---|---|---|
| `Torque_Enable` | `0x28` (40) | 1 byte | Read/Write | `1` = torque on (motor resists movement), `0` = torque off (motor is passive/compliant). |
| `Torque_Limit` | `0x30` (48) | 2 bytes | Read/Write | Maximum torque the motor will apply (0–1000, where 1000 = 100% of rated torque). Effective only when `Torque_Enable = 1`. |

Both registers live in **SRAM** (volatile; reset on power cycle).

```python
# src/gemma_bot/lekiwi/leader.py  SO101Leader.send_feedback()
self.bus.sync_write("Torque_Enable", torque_enable_dict)   # 1 if feedback > 0, else 0
self.bus.sync_write("Torque_Limit",  torque_limit_dict)    # only for motors with feedback > 0
```

Motors with zero computed feedback have their torque **disabled**, keeping the arm fully back-drivable and preventing stiff joints when the follower is unloaded.

---

## 2. Load → Torque Limit Mapping Formula

The mapping is implemented in `map_load_to_torque_limit()` ([src/gemma_bot/lekiwi/torque_feedback.py](src/gemma_bot/lekiwi/torque_feedback.py)) and consists of a speed gate followed by three sequential load-scaling layers.

### Layer 0 — Speed gate (stall detection)

A high `Present_Load` does not always mean a stalled motor; an accelerating or fast-moving joint can also draw large current. To avoid false haptic feedback, the motor's speed is checked first:

$$
T_\text{limit} = 0 \quad \text{if } |v_\text{motor}| > v_\text{threshold}
$$

Where $v_\text{motor}$ is the motor's speed in raw steps/s, from its change in position (above), and $v_\text{threshold}$ is `speed_threshold` in `TorqueFeedbackConfig`. Only when the motor is near-stationary (speed below the threshold) does the load-based feedback proceed. Set `speed_threshold = 0` (default) to disable this gate entirely.

### Layer 1 — Threshold gate

$$
\text{load\_effective} = \begin{cases} 0 & \text{if } L \le \theta_\text{motor} \cdot 1000 \\ L & \text{otherwise} \end{cases}
$$

Where $L \in [0, 1000]$ is the absolute `Present_Load` value and $\theta_\text{motor} \in [0, 1]$ is the per-motor threshold ratio. Values at or below the threshold are discarded; the motor remains compliant at those load levels.

### Layer 2 — Scaled normalisation

$$
L_\text{norm} = \frac{L - \theta_\text{motor} \cdot 1000}{1000 - \theta_\text{motor} \cdot 1000}
\quad \in [0, 1]
$$

$$
L_\text{scaled} = L_\text{norm} \cdot g
$$

Where $g \in [0, 1]$ is `global_scale_factor`. This maps the load range $[\theta \cdot 1000,\ 1000]$ linearly onto $[0,\ g]$.

### Layer 3 — Per-motor gain

$$
T_\text{limit} = \text{clamp}\!\left(L_\text{scaled} \cdot s_\text{motor} \cdot 1000,\ 0,\ 1000\right)
$$

Where $s_\text{motor} \in [0, 1]$ is `per_motor_scales[motor]`.

### Combined closed-form

$$
\boxed{
T_\text{limit} = \text{clamp}\!\left(
  \frac{L - \theta \cdot 1000}{1000(1 - \theta)} \cdot g \cdot s \cdot 1000,\quad 0,\quad 1000
\right)
\quad \text{if } L > \theta \cdot 1000, \text{ else } 0
}
$$

**Example** (gripper, $\theta=0.2$, $g=1.0$, $s=0.3$, $L=600$):

$$
T = \frac{600 - 200}{800} \times 1.0 \times 0.3 \times 1000 = 0.5 \times 300 = 150
$$

---

## 3. Where it lives

This feature was first written as changes to a [LeRobot fork](https://github.com/jrklab/lerobot/tree/548f2ec). In gemma-bot, which no longer uses
LeRobot, it lives in:

- **[`src/gemma_bot/lekiwi/torque_feedback.py`](src/gemma_bot/lekiwi/torque_feedback.py)**: `TorqueFeedbackConfig` and
  `map_load_to_torque_limit()`, the thresholds, scaling and input checks.

- **[`src/gemma_bot/lekiwi/robot.py`](src/gemma_bot/lekiwi/robot.py)** (`LeKiwi.get_observation()`): the arm motors' `Present_Load`,
  and their speeds from the change in position, as `arm_{motor}.load` and `arm_{motor}.speed`.
- **[`src/gemma_bot/lekiwi/leader.py`](src/gemma_bot/lekiwi/leader.py)** (the [SO-101](https://huggingface.co/docs/lerobot/so101) leader arm): `send_feedback()` writes
  `Torque_Enable` and `Torque_Limit` from `{motor}.torque` values.
- **[`src/gemma_bot/lekiwi/leader_keyboard_client.py`](src/gemma_bot/lekiwi/leader_keyboard_client.py)**: reads the follower's loads and speeds
  from [`lekiwi-server`](src/gemma_bot/lekiwi/server.py), maps them with `map_load_to_torque_limit()`, and sends them to the leader.
  Its `TorqueFeedbackConfig` has per-motor scales and thresholds and `speed_threshold=50`; the
  feedback starts off and `'b'` toggles it. Turned off, it sends all zeros so the leader is
  compliant again at once.

## 4. Hyperparameters to Tune

### `TorqueFeedbackConfig` fields

| Parameter | Type | Default | Effect |
|---|---|---|---|
| `enabled` | `bool` | `True` | Master on/off switch. Set to `False` at startup and toggle with `'b'` in the example script. |
| `global_scale_factor` (`g`) | `float` [0, 1] | `1.0` | Global multiplier applied before per-motor scales. Reduce to soften feedback across **all** motors simultaneously. Good first knob for overall intensity. |
| `per_motor_scales` (`s`) | `dict[str, float]` each in [0, 1] | `0.0` (no feedback) | Individual gain per joint. Joints not listed default to **0** (no feedback). Tune to balance the felt resistance between large joints (shoulder) and delicate ones (wrist, gripper). |
| `per_motor_thresholds` (`θ`) | `dict[str, float]` each in [0, 1] | `1.0` (disabled) | Dead-zone threshold as a fraction of full load. Motors not listed default to `1.0`, meaning feedback is **off** unless explicitly configured. Higher threshold = less sensitivity, more noise rejection. |
| `speed_threshold` ($v_t$) | `float` ≥ 0 | `0.0` (disabled) | Speed in raw steps/s above which a motor is considered moving rather than stalled. Feedback is suppressed for fast-moving motors. `0` disables the gate. Start around **50** (≈ 4 deg/s) and increase if false positives occur when the arm moves quickly. |

### Recommended starting point (SO-101; what `leader_keyboard_client.py` uses)

```python
TorqueFeedbackConfig(
    enabled=False,          # toggle on with 'b'
    global_scale_factor=1.0,
    per_motor_scales={
        "shoulder_pan":  0.5,
        "shoulder_lift": 0.5,
        "elbow_flex":    0.5,
        "wrist_flex":    0.5,
        "wrist_roll":    0.5,
        "gripper":       0.3,   # lower: gripper motor is weaker
    },
    per_motor_thresholds={
        "shoulder_pan":  0.3,   # 30% dead zone
        "shoulder_lift": 0.5,   # 50% dead zone (noisier joint)
        "elbow_flex":    0.5,
        "wrist_flex":    0.5,
        "wrist_roll":    0.3,
        "gripper":       0.2,   # 20% dead zone (sensitive)
    },
    speed_threshold=50,     # suppress feedback if motor speed > 50 raw units (~4 deg/s)
)
```

### Tuning guidelines

- **Feedback feels too strong / arm locks up**: decrease `global_scale_factor` or lower individual `per_motor_scales`.
- **Feedback feels too weak / unnoticeable**: increase `per_motor_scales` or lower `per_motor_thresholds` to activate at lower loads.
- **Arm buzzes or feels noisy at rest**: raise the threshold (`per_motor_thresholds`) for the offending joint so small static loads are filtered out.
- **Gripper stalls or burns out**: keep `per_motor_scales["gripper"]` ≤ 0.3. The servo's `Max_Torque_Limit` (EEPROM) also caps
  `Torque_Limit`; LeRobot's SO-101 setup writes 500 (50%) to the gripper's, and so does
  [`calibrate_joint.py`](scripts/calibrate_joint.py)'s `so101_follower` type, but the leader's `configure()` leaves it as it is.
- **Latency feels high**: the feedback path runs synchronously in the main loop at `FPS = 30`. Reducing the number of sync writes (e.g. skipping motors with near-zero load) can help on slower USB connections.
- **Feedback triggers while arm is moving freely**: increase `speed_threshold` so that joints moving above that speed are gated out. If feedback should only fire when the arm is essentially stopped, try values in the 100–200 range.
- **Feedback doesn't trigger even when clearly stalled**: `speed_threshold` may be too high. Lower it, or set it to `0` to rely on load thresholds alone.
