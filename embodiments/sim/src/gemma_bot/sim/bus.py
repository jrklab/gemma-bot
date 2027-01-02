"""The simulated SO-101's motor bus: gemma_bot.feetech's FeetechBus (LeRobot's, ported) with its four transfers
(_read, _write, _sync_read, _sync_write) answered by six emulated STS3215s on a SimWorld instead
of a serial port. Everything above them is the real bus's own: register names, sign encoding,
normalization, calibration, torque on and off, so the executor meets the same bus as on the desk.

The servo's rules emulated (STS3215, LeRobot's feetech tables):
- Present_Position = Actual_Position - Homing_Offset; a goal is Actual - Homing_Offset too, held
  within Min/Max_Position_Limit.
- Actual tick 2047 is the joint's zero (the URDF's, as robot_bridge.HOMING_TICK), 4096 a turn.
- Present_Load: 0..1000 (a thousandth of full torque), the sign in bit 10.
- Torque_Enable, P_Coefficient and Torque_Limit change the joint's actuator (world.py).
- LeKiwi's wheels (base_left/back/right_wheel, ids 7-9, velocity mode): Goal_Velocity in LeRobot's
  raw steps/s (sign bit 15), turned into the base's body velocity by LeRobot's own wheel matrix
  (LeKiwi._body_to_wheel_raw: wheels at 240, 0, 120 deg less 90; base radius 0.125 m; wheel radius
  0.05 m). The base then moves TRUE_WHEEL_RADIUS_M / 0.05 times that: the owner's printed wheels
  are bigger than LeRobot's formula. Present_Velocity is the wheels' spin from the base's true
  motion, so the executor's odometry reads what LeKiwi's does (~6% short), and a blocked base
  reads still.
Other registers keep what's written and answer it back.
"""

from __future__ import annotations

import math

import numpy as np

from gemma_bot.feetech import FeetechBus, Motor
from gemma_bot.feetech.tables import STS_SMS_SERIES_CONTROL_TABLE as TABLE
from gemma_bot.sim.world import SimWorld

COMM_SUCCESS = 0
RESOLUTION = 4096
ZERO_TICK = RESOLUTION // 2 - 1  # 2047
ADDR = {name: addr for name, (addr, _) in TABLE.items()}
LOAD_SIGN_BIT, HOMING_SIGN_BIT, POSITION_SIGN_BIT = 10, 11, 15
# A fresh STS3215's registers that matter here (the rest read 0).
DEFAULTS = {"Model_Number": 777, "Min_Position_Limit": 0, "Max_Position_Limit": RESOLUTION - 1,
            "Max_Torque_Limit": 1000, "Torque_Limit": 1000, "P_Coefficient": 32, "D_Coefficient": 32,
            "Present_Voltage": 74, "Present_Temperature": 25, "Max_Temperature_Limit": 70}
# The gripper's servo holds half torque: LeRobot's SO-101 setup writes Max_Torque_Limit 500 to it
# ("to avoid burnout", so_follower.py), which the servo takes as its Torque_Limit at power-on. Both
# robots' grips read it: Present_Load stops at 500 (the tennis ball at 45 units, Nov 15-17).
GRIPPER_TORQUE_LIMIT = 500


# LeRobot's LeKiwi wheel matrix (lekiwi.py _body_to_wheel_raw / _wheel_raw_to_body), rows: the
# left, back and right wheels; a wheel's rim speed from the body's (vx, vy, w).
WHEELS = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
FORMULA_WHEEL_RADIUS_M, FORMULA_BASE_RADIUS_M = 0.05, 0.125
WHEEL_MATRIX = np.array([[np.cos(a), np.sin(a), FORMULA_BASE_RADIUS_M] for a in np.radians(np.array([240, 0, 120]) - 90)])
# The owner's wheels' rolling radius: the box's marker against the odometry over four drives
# (1.054-1.069; docs/simulation.md "LeKiwi's wheels"), the printed wheel's outer 54 mm a little more.
TRUE_WHEEL_RADIUS_M = 0.0531
STEPS_PER_RAD = RESOLUTION / (2 * math.pi)


def _signed(raw: int, bit: int) -> int:
    return -(raw & ((1 << bit) - 1)) if raw >> bit & 1 else raw


def sign_magnitude(v: int, bit: int) -> int:
    return (1 << bit) | -v if v < 0 else v


def ticks(rad: float) -> int:
    return int(round(ZERO_TICK + rad * RESOLUTION / (2 * math.pi)))


def radians(tick: float) -> float:
    return (tick - ZERO_TICK) * 2 * math.pi / RESOLUTION


class SimBus(FeetechBus):
    def __init__(self, world: SimWorld, motors: dict[str, Motor], calibration=None, joints: dict[str, str] | None = None,
                 horns: dict[str, int] | None = None):
        """horns: how many ticks past 2047 each motor's encoder reads at its joint's zero (the
        default, none: an arm whose horns sit on the URDF's zeros). joints: each motor's joint in the world (default: the motor's name less "arm_")."""
        super().__init__(port="sim", motors=motors, calibration=calibration)
        self.world = world
        self._joint = joints or {m: m.removeprefix("arm_") for m in motors}
        self._horns = horns or {}
        self._regs = {m.id: {ADDR[k]: v for k, v in DEFAULTS.items()} for m in motors.values()}
        self._name = {m.id: name for name, m in motors.items()}
        for name, m in motors.items():
            if self._joint.get(name) == "gripper":
                self._regs[m.id][ADDR["Max_Torque_Limit"]] = self._regs[m.id][ADDR["Torque_Limit"]] = GRIPPER_TORQUE_LIMIT
                world.set_torque_limit("gripper", GRIPPER_TORQUE_LIMIT)
        self._wheel_goal = dict.fromkeys(WHEELS, 0)  # raw steps/s
        self._open = False

    # --- the port ---

    @property
    def is_connected(self) -> bool:
        return self._open

    def _connect(self, handshake: bool = True) -> None:
        self._open = True

    def set_timeout(self, *args, **kwargs) -> None:
        pass

    def disconnect(self, disable_torque: bool = True) -> None:
        if disable_torque:
            self.disable_torque()
        self._open = False

    # --- the servos ---

    def _homing(self, id_: int) -> int:
        return _signed(self._regs[id_].get(ADDR["Homing_Offset"], 0), HOMING_SIGN_BIT)

    def _present(self, name: str, id_: int, angle: float) -> int:
        """Actual_Position less Homing_Offset, within the turn."""
        return (ticks(angle) + self._horns.get(name, 0) - self._homing(id_)) % RESOLUTION

    def _wheel_speed(self, name: str) -> int:
        """A wheel's spin (raw steps/s) from the base's true motion."""
        rim = WHEEL_MATRIX @ self.world.base_velocity()  # m/s at the true wheel's rim
        return int(round(rim[WHEELS.index(name)] / TRUE_WHEEL_RADIUS_M * STEPS_PER_RAD))

    def _drive(self) -> None:
        """The wheels' goals as the base's body velocity: LeRobot's matrix, then the true wheels."""
        spin = np.array([self._wheel_goal[w] for w in WHEELS]) / STEPS_PER_RAD  # rad/s
        body = np.linalg.solve(WHEEL_MATRIX, spin * FORMULA_WHEEL_RADIUS_M)
        self.world.set_base_velocity(*(body * TRUE_WHEEL_RADIUS_M / FORMULA_WHEEL_RADIUS_M))

    def _get(self, id_: int, addr: int) -> int:
        name = self._name[id_]
        if name in WHEELS:
            if addr == ADDR["Present_Velocity"]:
                return sign_magnitude(self._wheel_speed(name), POSITION_SIGN_BIT)
            if addr == ADDR["Present_Position"]:
                return 0
            return self._regs[id_].get(addr, 0)
        j = self._joint[name]
        if addr == ADDR["Present_Position"]:
            return self._present(name, id_, self.world.angle(j))
        if addr == ADDR["Goal_Position"]:
            return self._present(name, id_, self.world.goal(j))
        if addr == ADDR["Present_Velocity"]:
            return sign_magnitude(int(round(self.world.velocity(j) * RESOLUTION / (2 * math.pi))), POSITION_SIGN_BIT)
        if addr == ADDR["Present_Load"]:
            return sign_magnitude(int(round(1000 * max(-1.0, min(1.0, self.world.load(j))))), LOAD_SIGN_BIT)
        if addr == ADDR["Moving"]:
            return int(abs(self.world.velocity(j)) > 0.01)  # convention: ~0.6 deg/s
        return self._regs[id_].get(addr, 0)

    def _set(self, id_: int, addr: int, value: int) -> None:
        name = self._name[id_]
        regs = self._regs[id_]
        if name in WHEELS:
            regs[addr] = value
            if addr == ADDR["Goal_Velocity"]:
                self._wheel_goal[name] = _signed(value, POSITION_SIGN_BIT)
                self._drive()
            return
        j = self._joint[name]
        if addr == ADDR["Goal_Position"]:
            lo, hi = regs[ADDR["Min_Position_Limit"]], regs[ADDR["Max_Position_Limit"]]
            present = min(max(_signed(value, POSITION_SIGN_BIT), lo), hi)  # the servo holds a goal within its limits
            turn = present + self._homing(id_) - self._horns.get(name, 0) - ZERO_TICK  # the joint's, in ticks from its zero
            self.world.set_goal(j, radians(ZERO_TICK + (turn + RESOLUTION // 2) % RESOLUTION - RESOLUTION // 2))
            return
        regs[addr] = value
        if addr == ADDR["Torque_Enable"]:
            self.world.set_torque(j, bool(value))
        elif addr == ADDR["P_Coefficient"]:
            self.world.set_p(j, value)
        elif addr == ADDR["Torque_Limit"]:
            self.world.set_torque_limit(j, value)

    def _read(self, address, length, motor_id, *, num_retry=0, raise_on_error=True, err_msg=""):
        return self._get(motor_id, address), COMM_SUCCESS, 0

    def _write(self, addr, length, motor_id, value, *, num_retry=0, raise_on_error=True, err_msg=""):
        self._set(motor_id, addr, int(value))
        return COMM_SUCCESS, 0

    def _sync_read(self, addr, length, motor_ids, *, num_retry=0, raise_on_error=True, err_msg=""):
        return {id_: self._get(id_, addr) for id_ in motor_ids}, COMM_SUCCESS

    def _sync_write(self, addr, length, ids_values, num_retry=0, raise_on_error=True, err_msg=""):
        for id_, value in ids_values.items():
            self._set(id_, addr, int(value))
        return COMM_SUCCESS
