"""The real PiPER's bring-up check, before any motion: read the arm without enabling or commanding
it, and open the Pika's D405 for its own intrinsics. On the computer the arm and camera are
plugged into (Linux: the CAN interface up first, e.g. dual-piper-teleop scripts/can_up.sh):

    uv run piper-check --can can0                                  the arm and the camera
    uv run piper-check --can can0 --write-calib configs/piper/calib.json
                                                                   and the camera's K into the config
    uv run piper-check --no-arm  |  --no-camera                    one of them only

The arm: piper_sdk's ConnectPort (its start-up queries: firmware, limits), then feedback only,
never EnablePiper or a motion command. Printed: firmware, control mode and status, the joints
(deg) over a second (still, or moving?), the gripper, and the feedback's rate. The camera:
colour and depth at the executor's 848x480/30 (d405.D405Source) for a few seconds; its colour
intrinsics, the frame rate, the centre depth; one colour and one depth image saved.

configs/piper_sim/calib.json's K is the D405 datasheet's field of view, marked PROVISIONAL;
--write-calib puts the camera's own in its place (T_tcp_cam, the board calibration, kept).
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from gemma_bot.piper import io as pio

ARM_WATCH_S = 1.0  # convention: long enough for ~200 feedback frames, short for a check
CAMERA_WATCH_S = 5.0  # convention: dual-piper-teleop's rate runs were 20-30 s; 5 s shows a dead or slow stream
STILL_DEG = 0.05  # convention: a joint that moved less than this over the watch is still (hold drift 0.02, bench)


def check_arm(can: str) -> bool:
    from piper_sdk import C_PiperInterface_V2

    p = C_PiperInterface_V2(can)
    p.ConnectPort()
    deadline = time.monotonic() + 1.0
    fw = None
    while time.monotonic() < deadline and not (isinstance(fw, str) and fw.startswith("S-V")):
        fw = p.GetPiperFirmwareVersion()
        time.sleep(0.05)
    print(f"arm on {can}: firmware {fw if isinstance(fw, str) else 'not read'}")
    samples, stamps = [], set()
    t_end = time.monotonic() + ARM_WATCH_S
    while time.monotonic() < t_end:
        j = p.GetArmJointMsgs()
        if j.time_stamp > 0:
            js = j.joint_state
            samples.append([js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6])
            stamps.add(j.time_stamp)
        time.sleep(0.002)
    if not samples:
        print("  NO joint feedback: is the arm powered, the CAN interface up at 1 Mbit/s, the cable on the arm's CAN?")
        return False
    s = p.GetArmStatus().arm_status
    print(f"  ctrl_mode 0x{int(s.ctrl_mode):02X}  arm_status 0x{int(s.arm_status):02X}"
          + ("  (leader/teaching mode: no follower feedback)" if int(s.ctrl_mode) == pio.LEADER_MODE else ""))
    q = np.array(samples) / pio.MDEG
    spread = q.max(axis=0) - q.min(axis=0)
    print("  joints (deg):", " ".join(f"{n} {v:+8.3f}" for n, v in zip(pio.JOINTS, q[-1], strict=True)))
    print("  moved over", f"{ARM_WATCH_S:.0f} s (deg):", " ".join(f"{v:.3f}" for v in spread),
          "-> still" if spread.max() < STILL_DEG else "-> MOVING")
    print(f"  joint feedback: {len(stamps) / ARM_WATCH_S:.0f} Hz")
    g = p.GetArmGripperMsgs().gripper_state
    print(f"  gripper: {g.grippers_angle / pio.UM:.1f} mm on the CAN's scale "
          f"(the Pika's {g.grippers_angle / pio.UM / pio.CAN_PER_PIKA_MM:.1f}), effort {g.grippers_effort / 1000:.3f} N m")
    return int(s.arm_status) == 0


def check_camera(serial: str | None, out: Path) -> dict | None:
    from gemma_bot.piper.d405 import D405Source

    cam = D405Source(serial)
    try:
        intr = cam.intrinsics
        k = intr["K"]
        print(f"D405: {intr['size'][0]}x{intr['size'][1]}  fx {k[0][0]:.2f} fy {k[1][1]:.2f} cx {k[0][2]:.2f} cy {k[1][2]:.2f}"
              f"  dist {[round(c, 5) for c in intr['dist']]}")
        seen, last, t_end = [], None, time.monotonic() + CAMERA_WATCH_S
        while time.monotonic() < t_end:
            f = cam.latest()
            if f is not None and (last is None or f.t != last.t):
                seen.append(f.t)
                last = f
            time.sleep(0.002)
        if last is None:
            print("  NO frames (the Pika's camera needs a working USB 3 link)")
            return None
        gaps = np.diff(seen) if len(seen) > 1 else np.array([0.0])
        print(f"  {len(seen) / CAMERA_WATCH_S:.1f} fps over {CAMERA_WATCH_S:.0f} s, longest gap {gaps.max() * 1000:.0f} ms")
        d = last.depth_mm
        h, w = d.shape
        centre = d[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
        good = centre[centre > 0]
        print(f"  centre depth {statistics.median(good.tolist()) if good.size else float('nan'):.0f} mm;"
              f" pixels with depth {np.count_nonzero(d) / d.size:.0%}")
        import cv2

        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "d405_colour.jpg"), cv2.cvtColor(last.rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "d405_depth.png"), d)
        print(f"  saved {out / 'd405_colour.jpg'} and {out / 'd405_depth.png'} (16-bit, mm)")
        return intr
    finally:
        cam.close()


def write_calib(path: Path, intr: dict, serial: str | None) -> None:
    """The camera's own intrinsics into the calib file's wrist camera (its other values kept)."""
    calib = json.loads(path.read_text())
    entry = calib["cameras"]
    wrist = entry["value"]["wrist"]
    wrist["K"], wrist["dist"], wrist["size"] = intr["K"], intr["dist"], intr["size"]
    today = datetime.date.today().isoformat()
    note = (f"K, dist: the D405's own colour intrinsics (pyrealsense2, at {intr['size'][0]}x{intr['size'][1]},"
            f" serial {serial or 'the first D405'}), piper-check {today}")
    method = entry.get("method", "")
    method = method.split(" K PROVISIONAL:")[0]  # the datasheet guess it replaces
    entry["method"] = f"{method.rstrip('. ')}. {note}"
    entry["date"] = today
    path.write_text(json.dumps(calib, indent=2) + "\n")
    print(f"wrote the D405's K into {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can", default="can0", help="The arm's SocketCAN interface.")
    ap.add_argument("--d405-serial", default=None)
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs") / (time.strftime("%Y%m%dT%H%M%S") + "-piper-check"))
    ap.add_argument("--write-calib", type=Path, default=None, help="A calib.json whose wrist K to replace.")
    args = ap.parse_args(argv)
    ok = True
    if not args.no_arm:
        ok = check_arm(args.can) and ok
    if not args.no_camera:
        intr = check_camera(args.d405_serial, args.out)
        ok = intr is not None and ok
        if intr is not None and args.write_calib:
            write_calib(args.write_calib, intr, args.d405_serial)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
