# SO-101 desk arm: working notes

Phase 3 (Nov 15-16, 2026). The newest entries are at the bottom.

## The servo supply (7.4 V) and the position gain (P = 24), Nov 16

**What changed**

- **Supply:** the desk arm's STS3215 servos are the 7.4 V version. They ran on a 6 V supply;
  the owner changed it to 7.4 V. LeKiwi uses the 12 V version on 12 V.
- **Position gain:** `SO101Desk.configure()` (`src/gemma_bot/so101_desk/robot.py`) raises the
  servos' position gain on the two joints that carry the arm's weight:
  - shoulder lift and elbow flex: `P_Coefficient` 24;
  - every other motor: LeRobot's 16;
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
