# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The cameras' image controls on macOS, where there's no v4l2-ctl: the UVC class requests
(GET_CUR/MIN/MAX/RES/DEF/INFO, SET_CUR) sent as USB control transfers, a backend for
camera_controls.CameraControls with the same controls, names and menus as v4l2-ctl gives.

macOS's camera driver offers none of these controls (nor do AVFoundation or OpenCV), but it
leaves endpoint 0 to anyone: on the desk's wrist camera (Innomaker U20CAM-1080p, 0c45:6366, the
same model as LeKiwi's wrist camera) every control read and set while OpenCV streamed it, the
frames unaffected (Nov 17). pyusb's own ctrl_transfer first claims the interface a request is
addressed to, which the driver holds ("Access denied"): the requests go to its backend directly.
"""

from __future__ import annotations

import array
import logging
import struct

from gemma_bot.executor.camera_controls import CONTROLS

logger = logging.getLogger(__name__)

VIDEO, VIDEO_CONTROL = 14, 1  # USB interface class and subclass: a UVC camera's control interface
CS_INTERFACE, VC_INPUT_TERMINAL, VC_PROCESSING_UNIT, CAMERA_TERMINAL = 0x24, 0x02, 0x05, 0x0201
SET_CUR, GET_CUR, GET_MIN, GET_MAX, GET_RES, GET_INFO, GET_DEF = 0x01, 0x81, 0x82, 0x83, 0x84, 0x86, 0x87
INFO_DISABLED_BY_AUTO = 0x04  # GET_INFO's bit: the camera sets this value itself now
TIMEOUT_MS = 1000

# Each control: (unit: the camera terminal "ct" or the processing unit "pu", UVC selector,
# bytes, signed, v4l2-ctl type). UVC 1.5, tables 4-12 to 4-14 and 4-29.
SELECTORS = {
    "auto_exposure": ("ct", 0x02, 1, False, "menu"),
    "exposure_time_absolute": ("ct", 0x04, 4, False, "int"),
    "exposure_dynamic_framerate": ("ct", 0x03, 1, False, "bool"),
    "brightness": ("pu", 0x02, 2, True, "int"),
    "gain": ("pu", 0x04, 2, False, "int"),
    "backlight_compensation": ("pu", 0x01, 2, False, "int"),
    "white_balance_automatic": ("pu", 0x0B, 1, False, "bool"),
    "power_line_frequency": ("pu", 0x05, 1, False, "menu"),
}
assert set(SELECTORS) == set(CONTROLS)
# UVC's exposure modes are bits (its GET_RES the camera's set); v4l2-ctl's menu numbers them.
AE_MODES = {1: (1, "Manual Mode"), 2: (0, "Auto Mode"), 4: (2, "Shutter Priority Mode"), 8: (3, "Aperture Priority Mode")}
MANUAL = 1  # v4l2's auto_exposure value for manual: the exposure time only takes then
POWER_LINE = {0: "Disabled", 1: "50 Hz", 2: "60 Hz", 3: "Auto"}


def units(extra: bytes) -> dict[str, int]:
    """The camera terminal's and processing unit's ids from the control interface's
    class-specific descriptors."""
    out: dict[str, int] = {}
    k = 0
    while k + 3 < len(extra) and extra[k] > 0:
        n, kind, sub = extra[k], extra[k + 1], extra[k + 2]
        if kind == CS_INTERFACE and sub == VC_INPUT_TERMINAL and struct.unpack_from("<H", extra, k + 4)[0] == CAMERA_TERMINAL:
            out["ct"] = extra[k + 3]
        elif kind == CS_INTERFACE and sub == VC_PROCESSING_UNIT:
            out["pu"] = extra[k + 3]
        k += n
    return out


def _control_interface(dev):
    for cfg in dev:
        for intf in cfg:
            if intf.bInterfaceClass == VIDEO and intf.bInterfaceSubClass == VIDEO_CONTROL:
                return intf
    return None


def uvc_cameras(find=None) -> list:
    """The USB devices with a UVC control interface (the Mac's own camera isn't on USB)."""
    if find is None:
        import libusb_package

        find = libusb_package.find
    return [d for d in find(find_all=True) if _control_interface(d) is not None]


class UvcUsb:
    """read/write for CameraControls, by camera name, each camera a USB device."""

    def __init__(self, cameras: dict[str, object], find=None):
        self._devs, self._find = dict(cameras), find
        self._at: dict[str, tuple[int, dict[str, int]]] = {}  # camera: (interface, unit ids)
        self._ids = {cam: (d.idVendor, d.idProduct) for cam, d in self._devs.items()}
        self._lost: set[str] = set()  # cameras whose last request failed: found again first

    @classmethod
    def for_cameras(cls, names, find=None) -> UvcUsb | None:
        """The backend for the executor's cameras, if they can be told apart on USB: one
        camera and one UVC device (the desk arm). Else None, logged: no controls on the page."""
        names = list(names)
        found = uvc_cameras(find)
        if len(names) == 1 and len(found) == 1:
            return cls({names[0]: found[0]}, find)
        logger.info("camera controls: %d camera(s), %d UVC USB device(s): not matched, none offered", len(names), len(found))
        return None

    def devices(self) -> dict[str, str]:
        return {cam: f"usb {d.idVendor:04x}:{d.idProduct:04x}" for cam, d in self._devs.items()}

    def _where(self, cam: str) -> tuple[int, dict[str, int]]:
        if cam not in self._at:
            intf = _control_interface(self._devs[cam])
            self._at[cam] = (intf.bInterfaceNumber, units(bytes(intf.extra_descriptors)))
        return self._at[cam]

    def _found_again(self, cam: str) -> None:
        """A camera unplugged and back is a new USB device: the one with its ids."""
        again = [d for d in uvc_cameras(self._find) if (d.idVendor, d.idProduct) == self._ids[cam]]
        if len(again) != 1:
            raise RuntimeError(f"the {cam} camera isn't on USB (unplugged?)")
        self._devs[cam] = again[0]
        self._at.pop(cam, None)
        self._lost.discard(cam)

    def _request(self, cam: str, name: str, req: int, data=None) -> int:
        if cam in self._lost:
            self._found_again(cam)
        unit, sel, n, signed, _ = SELECTORS[name]
        intf, ids = self._where(cam)
        if unit not in ids:
            raise LookupError(f"no {unit} unit")
        dev = self._devs[cam]
        import usb.core
        import usb.util

        try:
            dev._ctx.managed_open()  # pyusb's ctrl_transfer would claim the interface the driver holds
            index = (ids[unit] << 8) | intf
            if data is None:
                buf = usb.util.create_buffer(n)
                got = dev._ctx.backend.ctrl_transfer(dev._ctx.handle, 0xA1, req, sel << 8, index, buf, TIMEOUT_MS)
                raw = bytes(buf[:got])
                return raw[0] if req == GET_INFO else int.from_bytes(raw, "little", signed=signed)
            payload = array.array("B", int(data).to_bytes(n, "little", signed=signed))
            dev._ctx.backend.ctrl_transfer(dev._ctx.handle, 0x21, req, sel << 8, index, payload, TIMEOUT_MS)
            return int(data)
        except usb.core.USBError as e:
            if e.errno == 32:  # a stall: the camera doesn't answer this request for this control
                raise LookupError(str(e)) from e
            self._lost.add(cam)
            raise RuntimeError(f"USB request to the {cam} camera ({name}): {e}") from e

    def _get(self, cam: str, name: str, req: int, fallback=None):
        try:
            return self._request(cam, name, req)
        except LookupError:
            return fallback

    def read(self, cam: str) -> dict[str, dict]:
        """The controls as camera_controls.parse_ctrls gives them; a control the camera doesn't
        answer GET_CUR for is left out. Bools and menus answer no min/max (the U20CAM stalls)."""
        out: dict[str, dict] = {}
        for name in CONTROLS:
            kind = SELECTORS[name][4]
            cur = self._get(cam, name, GET_CUR)
            if cur is None:
                continue
            info = self._get(cam, name, GET_INFO, 0)
            # No GET_DEF (the U20CAM's dynamic frame rate): 0 for a bool, as Linux's driver gives.
            c = {"type": kind, "value": cur, "default": self._get(cam, name, GET_DEF, 0 if kind == "bool" else cur),
                 "inactive": bool(info & INFO_DISABLED_BY_AUTO)}
            if name == "auto_exposure":
                res = self._get(cam, name, GET_RES, cur)
                menu = {AE_MODES[b][0]: AE_MODES[b][1] for b in AE_MODES if res & b}
                c.update(value=AE_MODES.get(cur, (cur,))[0], default=AE_MODES.get(c["default"], (c["default"],))[0],
                         menu=dict(sorted(menu.items())))
                c.update(min=0, max=max(v for v, _ in AE_MODES.values()), step=1)  # v4l2's: the menu's whole numbering
            elif kind == "bool":
                c.update(min=0, max=1, step=1, value=int(bool(cur)), default=int(bool(c["default"])))
            else:
                c.update(min=self._get(cam, name, GET_MIN, cur), max=self._get(cam, name, GET_MAX, cur),
                         step=max(1, self._get(cam, name, GET_RES, 1)))
                if name == "power_line_frequency":
                    c["menu"] = {v: POWER_LINE.get(v, str(v)) for v in range(c["min"], c["max"] + 1)}
            out[name] = c
        # The U20CAM never sets GET_INFO's auto bit (Nov 17): the exposure time is the camera's
        # own unless the exposure mode is manual, as v4l2-ctl's flags=inactive says.
        if "exposure_time_absolute" in out and out.get("auto_exposure", {}).get("value", MANUAL) != MANUAL:
            out["exposure_time_absolute"]["inactive"] = True
        return out

    def write(self, cam: str, name: str, value: int) -> None:
        if name == "auto_exposure":
            value = next((b for b, (v, _) in AE_MODES.items() if v == value), None)
            if value is None:
                raise ValueError("not an exposure mode this camera has")
        try:
            self._request(cam, name, SET_CUR, value)
        except LookupError as e:
            raise RuntimeError(f"the {cam} camera refused {name}={value}: {e}") from e
