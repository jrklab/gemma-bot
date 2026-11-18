"""The simulated SO-101's motor bus: LeRobot's FeetechMotorsBus with its four transfers
(_read, _write, _sync_read, _sync_write) answered by six emulated STS3215s on a SimWorld instead
of a serial port. Everything above them is LeRobot's own: register names, sign encoding,
normalization, calibration, torque on and off, so the executor meets the same bus as on the desk.

The servo's rules emulated (STS3215, LeRobot's feetech tables):
- Present_Position = Actual_Position - Homing_Offset; a goal is Actual - Homing_Offset too, held
  within Min/Max_Position_Limit.
- Actual tick 2047 is the joint's zero (the URDF's, as robot_bridge.HOMING_TICK), 4096 a turn.
- Present_Load: 0..1000 (a thousandth of full torque), the sign in bit 10.
- Torque_Enable, P_Coefficient and Torque_Limit change the joint's actuator (world.py).
Other registers keep what's written and answer it back.
"""

from __future__ import annotations

import math

from lerobot.motors import Motor
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.feetech.tables import STS_SMS_SERIES_CONTROL_TABLE as TABLE

from gemma_bot.so101_sim.world import SimWorld

COMM_SUCCESS = 0
RESOLUTION = 4096
ZERO_TICK = RESOLUTION // 2 - 1  # 2047
ADDR = {name: addr for name, (addr, _) in TABLE.items()}
LOAD_SIGN_BIT, HOMING_SIGN_BIT, POSITION_SIGN_BIT = 10, 11, 15
# A fresh STS3215's registers that matter here (the rest read 0).
DEFAULTS = {"Model_Number": 777, "Min_Position_Limit": 0, "Max_Position_Limit": RESOLUTION - 1,
            "Max_Torque_Limit": 1000, "Torque_Limit": 1000, "P_Coefficient": 32, "D_Coefficient": 32,
            "Present_Voltage": 74, "Present_Temperature": 25, "Max_Temperature_Limit": 70}


def _signed(raw: int, bit: int) -> int:
    return -(raw & ((1 << bit) - 1)) if raw >> bit & 1 else raw


def _sign_magnitude(v: int, bit: int) -> int:
    return (1 << bit) | -v if v < 0 else v


def ticks(rad: float) -> int:
    return int(round(ZERO_TICK + rad * RESOLUTION / (2 * math.pi)))


def radians(tick: float) -> float:
    return (tick - ZERO_TICK) * 2 * math.pi / RESOLUTION


class SimBus(FeetechMotorsBus):
    def __init__(self, world: SimWorld, motors: dict[str, Motor], calibration=None, joints: dict[str, str] | None = None):
        """joints: each motor's joint in the world (default: the motor's name less "arm_")."""
        super().__init__(port="sim", motors=motors, calibration=calibration)
        self.world = world
        self._joint = joints or {m: m.removeprefix("arm_") for m in motors}
        self._regs = {m.id: {ADDR[k]: v for k, v in DEFAULTS.items()} for m in motors.values()}
        self._name = {m.id: name for name, m in motors.items()}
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

    def _get(self, id_: int, addr: int) -> int:
        j = self._joint[self._name[id_]]
        if addr == ADDR["Present_Position"]:
            return max(0, ticks(self.world.angle(j)) - self._homing(id_))
        if addr == ADDR["Goal_Position"]:
            return max(0, ticks(self.world.goal(j)) - self._homing(id_))
        if addr == ADDR["Present_Velocity"]:
            return _sign_magnitude(int(round(self.world.velocity(j) * RESOLUTION / (2 * math.pi))), POSITION_SIGN_BIT)
        if addr == ADDR["Present_Load"]:
            return _sign_magnitude(int(round(1000 * max(-1.0, min(1.0, self.world.load(j))))), LOAD_SIGN_BIT)
        if addr == ADDR["Moving"]:
            return int(abs(self.world.velocity(j)) > 0.01)  # convention: ~0.6 deg/s
        return self._regs[id_].get(addr, 0)

    def _set(self, id_: int, addr: int, value: int) -> None:
        j = self._joint[self._name[id_]]
        regs = self._regs[id_]
        if addr == ADDR["Goal_Position"]:
            lo, hi = regs[ADDR["Min_Position_Limit"]], regs[ADDR["Max_Position_Limit"]]
            present = min(max(_signed(value, POSITION_SIGN_BIT), lo), hi)  # the servo holds a goal within its limits
            self.world.set_goal(j, radians(present + self._homing(id_)))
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
