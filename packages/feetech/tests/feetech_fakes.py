"""A scripted stand-in for Feetech's SDK (scservo_sdk): a chain of servos as register memory, and
fakes of the SDK's PortHandler, PacketHandler, GroupSyncRead and GroupSyncWrite that answer from it
and record every call (id, address, length, data) in FakeServos.log.

`fake_sdk(servos)` swaps the fakes into the scservo_sdk module while a bus is built, so any bus
that makes its handlers with `scs.PortHandler(...)` etc. (LeRobot's FeetechMotorsBus and
gemma_bot.feetech's FeetechBus alike) talks to the servos; the bus keeps them after.
"""

from __future__ import annotations

from contextlib import contextmanager

import scservo_sdk as scs

COMM_SUCCESS = scs.COMM_SUCCESS
COMM_RX_TIMEOUT = scs.COMM_RX_TIMEOUT
COMM_TX_FAIL = scs.COMM_TX_FAIL

MODEL_NUMBER_ADDR, FIRMWARE_MAJOR_ADDR, FIRMWARE_MINOR_ADDR = 3, 0, 1
STS3215 = 777


class FakeServos:
    """Servos by id, each a 256-byte little-endian register memory, plus the log and the scripted
    failures: failures[(kind, id or None, address)] is a list of (comm, error) answers used before
    the real one, one per call (kind "ping", "read", "write", "sync_read", "sync_write")."""

    def __init__(self, ids, model_number=STS3215, firmware=(3, 10), baudrate=1_000_000):
        self.mem = {id_: bytearray(256) for id_ in ids}
        self.baud = dict.fromkeys(ids, baudrate)
        for id_ in ids:
            self.set(id_, MODEL_NUMBER_ADDR, 2, model_number)
            self.set(id_, FIRMWARE_MAJOR_ADDR, 1, firmware[0])
            self.set(id_, FIRMWARE_MINOR_ADDR, 1, firmware[1])
            self.set(id_, 11, 2, 4095)  # Max_Position_Limit, as a fresh servo
        self.log: list[tuple] = []
        self.failures: dict[tuple, list[tuple[int, int]]] = {}
        self.open_ok = True
        self.on_sync_read = None  # called with (servos, address) before a sync read answers

    def get(self, id_, addr, length):
        return int.from_bytes(self.mem[id_][addr : addr + length], "little")

    def set(self, id_, addr, length, value):
        self.mem[id_][addr : addr + length] = int(value).to_bytes(length, "little")

    def _scripted(self, kind, id_, addr):
        queue = self.failures.get((kind, id_, addr))
        return queue.pop(0) if queue else None


class FakePortHandler:
    def __init__(self, servos: FakeServos, port_name):
        self.servos = servos
        self.port_name = port_name
        self.is_open = False
        self.baudrate = 1_000_000
        self.packet_start_time = 0.0
        self.packet_timeout = 0.0
        self.tx_time_per_byte = 0.0
        self.is_using = False
        self.rx: list[int] = []

    def openPort(self):  # noqa: N802
        self.servos.log.append(("openPort",))
        self.is_open = self.servos.open_ok
        return self.is_open

    def closePort(self):  # noqa: N802
        self.servos.log.append(("closePort",))
        self.is_open = False

    def clearPort(self):  # noqa: N802
        self.servos.log.append(("clearPort",))

    def setBaudRate(self, baudrate):  # noqa: N802
        self.servos.log.append(("setBaudRate", baudrate))
        self.baudrate = baudrate
        self.tx_time_per_byte = (1000.0 / baudrate) * 10.0
        return True

    def getBaudRate(self):  # noqa: N802
        return self.baudrate

    def setPacketTimeoutMillis(self, msec):  # noqa: N802
        self.servos.log.append(("setPacketTimeoutMillis", msec))

    def isPacketTimeout(self):  # noqa: N802
        return not self.rx

    def readPort(self, length):  # noqa: N802
        out, self.rx = self.rx[:length], self.rx[length:]
        return out

    def getCurrentTime(self):  # noqa: N802
        return 0.0


class FakePacketHandler:
    def __init__(self, servos: FakeServos):
        self.servos = servos

    def getTxRxResult(self, result):  # noqa: N802
        return f"[comm {result}]"

    def getRxPacketError(self, error):  # noqa: N802
        return f"[error {error}]"

    def _present(self, port, id_):
        return id_ in self.servos.mem and self.servos.baud[id_] == port.baudrate

    def ping(self, port, id_):
        self.servos.log.append(("ping", id_))
        scripted = self.servos._scripted("ping", id_, None)
        if scripted:
            return 0, *scripted
        if not self._present(port, id_):
            return 0, COMM_RX_TIMEOUT, 0
        return self.servos.get(id_, MODEL_NUMBER_ADDR, 2), COMM_SUCCESS, 0

    def _read(self, port, id_, addr, length):
        self.servos.log.append(("read", id_, addr, length))
        scripted = self.servos._scripted("read", id_, addr)
        if scripted:
            return 0, *scripted
        if not self._present(port, id_):
            return 0, COMM_RX_TIMEOUT, 0
        return self.servos.get(id_, addr, length), COMM_SUCCESS, 0

    def read1ByteTxRx(self, port, id_, addr):  # noqa: N802
        return self._read(port, id_, addr, 1)

    def read2ByteTxRx(self, port, id_, addr):  # noqa: N802
        return self._read(port, id_, addr, 2)

    def read4ByteTxRx(self, port, id_, addr):  # noqa: N802
        return self._read(port, id_, addr, 4)

    def writeTxRx(self, port, id_, addr, length, data):  # noqa: N802
        self.servos.log.append(("write", id_, addr, length, list(data)))
        scripted = self.servos._scripted("write", id_, addr)
        if scripted:
            return scripted
        if not self._present(port, id_):
            return COMM_RX_TIMEOUT, 0
        self.servos.mem[id_][addr : addr + length] = bytes(data)
        if addr == 5:  # ID
            self.servos.mem[data[0]] = self.servos.mem.pop(id_)
            self.servos.baud[data[0]] = self.servos.baud.pop(id_)
        elif addr == 6:  # Baud_Rate: the code's rate, after the reply
            rates = {0: 1_000_000, 1: 500_000, 2: 250_000, 3: 128_000, 4: 115_200, 5: 57_600, 6: 38_400, 7: 19_200}
            self.servos.baud[id_] = rates[data[0]]
        return COMM_SUCCESS, 0

    def txPacket(self, port, txpacket):  # noqa: N802
        """Only the broadcast ping goes through here: each servo at the port's rate answers."""
        self.servos.log.append(("txPacket", list(txpacket)))
        port.rx = []
        for id_ in sorted(self.servos.mem):
            if self._present(port, id_):
                body = [id_, 2, 0]
                port.rx += [0xFF, 0xFF, *body, ~sum(body) & 0xFF]
        return COMM_SUCCESS


class FakeGroupSyncRead:
    def __init__(self, servos: FakeServos, port, ph, start_address, data_length):
        self.servos, self.port = servos, port
        self.start_address, self.data_length = start_address, data_length
        self.ids: list[int] = []

    def clearParam(self):  # noqa: N802
        self.ids = []

    def addParam(self, id_):  # noqa: N802
        self.ids.append(id_)
        return True

    def txRxPacket(self):  # noqa: N802
        self.servos.log.append(("sync_read", self.start_address, self.data_length, list(self.ids)))
        scripted = self.servos._scripted("sync_read", None, self.start_address)
        if scripted:
            return scripted[0]
        if self.servos.on_sync_read:
            self.servos.on_sync_read(self.servos, self.start_address)
        return COMM_SUCCESS

    def getData(self, id_, addr, length):  # noqa: N802
        return self.servos.get(id_, addr, length) if id_ in self.servos.mem else 0


class FakeGroupSyncWrite:
    def __init__(self, servos: FakeServos, port, ph, start_address, data_length):
        self.servos, self.port = servos, port
        self.start_address, self.data_length = start_address, data_length
        self.params: list[tuple[int, list[int]]] = []

    def clearParam(self):  # noqa: N802
        self.params = []

    def addParam(self, id_, data):  # noqa: N802
        self.params.append((id_, list(data)))
        return True

    def txPacket(self):  # noqa: N802
        self.servos.log.append(("sync_write", self.start_address, self.data_length, list(self.params)))
        scripted = self.servos._scripted("sync_write", None, self.start_address)
        if scripted:
            return scripted[0]
        for id_, data in self.params:
            if id_ in self.servos.mem:
                self.servos.mem[id_][self.start_address : self.start_address + self.data_length] = bytes(data)
        return COMM_SUCCESS


@contextmanager
def fake_sdk(servos: FakeServos):
    """scservo_sdk's handlers replaced by fakes on `servos` (the bus built inside keeps them)."""
    saved = {n: getattr(scs, n) for n in ("PortHandler", "PacketHandler", "GroupSyncRead", "GroupSyncWrite")}
    scs.PortHandler = lambda port_name: FakePortHandler(servos, port_name)
    scs.PacketHandler = lambda protocol_end: FakePacketHandler(servos)
    scs.GroupSyncRead = lambda port, ph, a, n: FakeGroupSyncRead(servos, port, ph, a, n)
    scs.GroupSyncWrite = lambda port, ph, a, n: FakeGroupSyncWrite(servos, port, ph, a, n)
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(scs, n, v)


def make_bus(bus_cls, servos: FakeServos, motors, calibration=None, **kwargs):
    with fake_sdk(servos):
        return bus_cls(port="/dev/fake", motors=motors, calibration=calibration, **kwargs)
