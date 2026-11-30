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

"""camera_controls_uvc.py against a fake USB camera that answers as the desk's wrist camera
(Innomaker U20CAM-1080p, 0c45:6366) did on the Mac, Nov 17."""

import pytest

usb_core = pytest.importorskip("usb.core")  # pyusb: the desk arm's package brings it, on macOS

from test_camera_controls import LISTING  # noqa: E402  (the same model's v4l2-ctl listing, Nov 11)

from gemma_bot.executor.camera_controls import CameraControls, parse_ctrls  # noqa: E402
from gemma_bot.executor.camera_controls_uvc import UvcUsb, units  # noqa: E402

CT, PU, INTF = 1, 2, 0
# The probe (Nov 17): {(unit, selector): {request: value}}, absent requests stall.
ANSWERS = {
    (CT, 0x02): {0x81: 8, 0x84: 9, 0x86: 3, 0x87: 8},  # exposure mode: aperture priority; manual or aperture
    (CT, 0x03): {0x81: 1, 0x86: 3},  # dynamic frame rate (on, as LISTING has it)
    (CT, 0x04): {0x81: 60, 0x82: 1, 0x83: 5000, 0x84: 1, 0x86: 3, 0x87: 157},
    (PU, 0x01): {0x81: 12, 0x82: 0, 0x83: 160, 0x84: 1, 0x86: 3, 0x87: 12},
    (PU, 0x02): {0x81: 0, 0x82: -64, 0x83: 64, 0x84: 1, 0x86: 3, 0x87: 0},
    (PU, 0x04): {0x81: 0, 0x82: 0, 0x83: 100, 0x84: 1, 0x86: 3, 0x87: 0},
    (PU, 0x05): {0x81: 1, 0x82: 0, 0x83: 2, 0x84: 1, 0x86: 3, 0x87: 1},
    (PU, 0x0B): {0x81: 1, 0x86: 3, 0x87: 1},
}
LENGTHS = {(CT, 0x02): 1, (CT, 0x03): 1, (CT, 0x04): 4, (PU, 0x01): 2, (PU, 0x02): 2, (PU, 0x04): 2,
           (PU, 0x05): 1, (PU, 0x0B): 1}
SIGNED = {(PU, 0x02)}
# The control interface's class-specific descriptors, as the U20CAM's: a header, the camera
# terminal (id 1), the processing unit (id 2), an output terminal (id 3).
EXTRA = bytes([13, 0x24, 0x01, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 1, 1,
               18, 0x24, 0x02, CT, 0x01, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0x0E, 0x00, 0x00,
               11, 0x24, 0x05, PU, CT, 0, 0, 2, 0x3F, 0x05, 0,
               9, 0x24, 0x03, 3, 0x01, 0x01, 0, PU, 0])


class FakeIntf:
    bInterfaceClass, bInterfaceSubClass, bInterfaceNumber = 14, 1, INTF  # noqa: N815 (pyusb's names)
    extra_descriptors = list(EXTRA)


class FakeBackend:
    def __init__(self, cam):
        self.cam = cam

    def ctrl_transfer(self, handle, rtype, req, value, index, data, timeout):
        key = (index >> 8, value >> 8)
        assert index & 0xFF == INTF
        if not self.cam.plugged:
            raise usb_core.USBError("No such device", errno=19)
        n, signed = LENGTHS[key], key in SIGNED
        if rtype == 0x21:  # SET_CUR
            assert req == 0x01 and len(data) == n
            self.cam.answers[key][0x81] = int.from_bytes(bytes(data), "little", signed=signed)
            self.cam.sets.append((key, self.cam.answers[key][0x81]))
            return n
        if req not in self.cam.answers.get(key, {}):
            raise usb_core.USBError("Pipe error", errno=32)
        v = self.cam.answers[key][req]
        raw = bytes([v]) if req == 0x86 else v.to_bytes(n, "little", signed=signed)
        data[: len(raw)] = type(data)("B", raw)
        return len(raw)


class FakeCtx:
    def __init__(self, cam):
        self.backend, self.handle = FakeBackend(cam), object()

    def managed_open(self):
        pass


class FakeCamera:
    idVendor, idProduct = 0x0C45, 0x6366  # noqa: N815 (pyusb's names)

    def __init__(self):
        self.answers = {k: dict(v) for k, v in ANSWERS.items()}
        self.sets, self.plugged = [], True
        self._ctx = FakeCtx(self)

    def __iter__(self):  # configurations, each an iterable of interfaces
        return iter([[FakeIntf()]])


def find_only(*cams):
    return lambda find_all: list(cams)


@pytest.fixture
def cam_and_controls(tmp_path):
    cam = FakeCamera()
    uvc = UvcUsb.for_cameras(["wrist"], find=find_only(cam))
    return cam, CameraControls(uvc.devices(), store=tmp_path / "cc.json", backend=uvc)


def test_the_unit_ids_come_from_the_control_interfaces_descriptors():
    assert units(EXTRA) == {"ct": CT, "pu": PU}


def test_the_controls_read_as_v4l2_ctl_lists_them_for_the_same_camera(cam_and_controls):
    _, cc = cam_and_controls
    assert cc.read("wrist") == parse_ctrls(LISTING)


def test_manual_exposure_then_a_time_is_sent_as_uvcs_mode_bit(cam_and_controls):
    cam, cc = cam_and_controls
    now = cc.set("wrist", {"auto_exposure": 1, "exposure_time_absolute": 100})
    assert cam.answers[(CT, 0x02)][0x81] == 1  # UVC's manual bit
    assert now["auto_exposure"]["value"] == 1
    assert now["exposure_time_absolute"] == {**now["exposure_time_absolute"], "value": 100, "inactive": False}
    assert [k for k, _ in cam.sets] == [(CT, 0x02), (CT, 0x04)]  # the mode first: the time only takes in manual


def test_a_negative_brightness_goes_out_and_back_signed(cam_and_controls):
    cam, cc = cam_and_controls
    assert cc.set("wrist", {"brightness": -10})["brightness"]["value"] == -10
    assert cam.answers[(PU, 0x02)][0x81] == -10


def test_a_control_the_camera_stalls_on_is_left_out(cam_and_controls):
    cam, cc = cam_and_controls
    del cam.answers[(PU, 0x04)][0x81]
    assert "gain" not in cc.read("wrist")


def test_two_usb_cameras_for_one_camera_name_offer_no_controls():
    assert UvcUsb.for_cameras(["wrist"], find=find_only(FakeCamera(), FakeCamera())) is None


def test_a_replugged_camera_is_found_again_and_given_its_kept_controls(tmp_path):
    cam = FakeCamera()
    devices = [cam]
    uvc = UvcUsb.for_cameras(["wrist"], find=lambda find_all: list(devices))
    cc = CameraControls(uvc.devices(), store=tmp_path / "cc.json", backend=uvc)
    cc.set("wrist", {"brightness": 20})
    cam.plugged = False
    assert cc.check() == {}  # unreadable: skipped, noted
    devices[:] = [FakeCamera()]  # back, on its defaults, a new USB device
    assert cc.check() == {"wrist": {"brightness": 20}}
    assert devices[0].answers[(PU, 0x02)][0x81] == 20
