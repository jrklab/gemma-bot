"""A serial arm's forward and inverse kinematics from its joint table: each revolute joint's fixed
origin transform from the previous frame (it then turns about its own +Z), the TCP's fixed
transform from the last joint's frame, and the joints' limits. Plain numpy (no placo: it has no
aarch64 wheels, so101_kinematics' note), the same code for every arm model (arm_models.py).

The TCP frame is the same on every arm: +Z the approach (out of the jaws), +Y across the jaws (the
direction they close along), +X completing it. tool_orientation() is written in it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def urdf_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """URDF's origin: rpy applied as extrinsic (fixed-axis) rotations, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    t = np.eye(4)
    t[:3, :3] = rotz(yaw) @ roty(pitch) @ rotx(roll)
    t[:3, 3] = xyz
    return t


def mjcf_transform(pos: Sequence[float], quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """MJCF's body placement: pos and a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(quat_wxyz, float) / np.linalg.norm(quat_wxyz)
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix(np.array([x, y, z, w]))
    t[:3, 3] = pos
    return t


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: 3x3 rotation matrix for a rotation vector (axis * angle, radians)."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-9:
        return np.eye(3)
    axis = rotvec / angle
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def quat_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix from a quaternion in (x, y, z, w) order (WebXR's order)."""
    x, y, z, w = quat_xyzw
    n = np.linalg.norm(quat_xyzw)
    if n < 1e-9:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_rotvec(r: np.ndarray) -> np.ndarray:
    """Inverse of rotvec_to_matrix: axis*angle (radians) for a rotation matrix."""
    angle = np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-8:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


def _rotation_error(r_current: np.ndarray, r_target: np.ndarray) -> np.ndarray:
    """Small-angle axis-angle error rotating r_current onto r_target."""
    return matrix_to_rotvec(r_target @ r_current.T)


# The TCP at pitch 0 (horizontal, facing +X of the base): approach (local Z) along +X, across the
# jaws (local Y) along +Y, local X along -Z.
_HORIZONTAL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


class Chain:
    """One arm's kinematic chain. The attribute and method names are so101_kinematics' module API,
    so a Chain stands in wherever that module was used as `kin`."""

    def __init__(self, joint_names: list[str], origins: list[np.ndarray], tcp: np.ndarray,
                 limits: dict[str, tuple[float, float]], free_yaw: bool = False):
        """free_yaw: the arm can turn its tool about the vertical at any tilt (6 joints): a roll
        is then that turn (tool_orientation)."""
        if len(joint_names) != len(origins):
            raise ValueError("one origin per joint")
        self.JOINT_NAMES = list(joint_names)
        self.JOINT_LIMITS = dict(limits)  # radians: IK output is clamped to these
        self._ORIGIN_TRANSFORMS = [np.asarray(o, float) for o in origins]
        self._TCP_TRANSFORM = np.asarray(tcp, float)
        self.free_yaw = free_yaw

    _rotz = staticmethod(rotz)
    rotvec_to_matrix = staticmethod(rotvec_to_matrix)
    quat_to_matrix = staticmethod(quat_to_matrix)
    matrix_to_rotvec = staticmethod(matrix_to_rotvec)

    def tool_orientation(self, x: float, y: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        """TCP orientation for a target at (x, y): the tool faces the target's azimuth (the only
        yaw a 5-joint arm can reach for a given (x, y)), tilted pitch_deg down from horizontal
        (90 = straight down), spun roll_deg about its approach axis. With free_yaw (6 joints) the
        roll is a turn of the tilted tool about the vertical instead: the jaws' closing line
        stays level and a point under the TCP stays where the wrist camera sees it (a roll about
        a 15 deg tilted axis swung the object out of the image, PiPER sim Nov 19). The two are
        the same rotation straight down (pitch 90)."""
        yaw = math.atan2(y, x)
        if self.free_yaw:
            return rotz(yaw - math.radians(roll_deg)) @ roty(math.radians(pitch_deg)) @ _HORIZONTAL
        return rotz(yaw) @ roty(math.radians(pitch_deg)) @ _HORIZONTAL @ rotz(math.radians(roll_deg))

    def tool_pitch_roll(self, r: np.ndarray, x: float, y: float) -> tuple[float, float]:
        """Inverse of tool_orientation() for a TCP rotation r at (x, y)."""
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 2]))))
        if self.free_yaw:
            turn = r @ (roty(math.radians(pitch)) @ _HORIZONTAL).T  # rotz(yaw - roll)
            roll = math.degrees(math.atan2(y, x) - math.atan2(turn[1, 0], turn[0, 0]))
            return pitch, (roll + 180.0) % 360.0 - 180.0
        rel = self.tool_orientation(x, y, pitch, 0.0).T @ r
        return pitch, math.degrees(math.atan2(rel[1, 0], rel[0, 0]))

    def frames(self, joint_rad: np.ndarray) -> list[np.ndarray]:
        """Each joint's frame (after its rotation), base to tip, then the TCP's."""
        t = np.eye(4)
        out = []
        for origin_t, q in zip(self._ORIGIN_TRANSFORMS, joint_rad, strict=False):
            rz = np.eye(4)
            rz[:3, :3] = rotz(q)
            t = t @ origin_t @ rz
            out.append(t)
        out.append(t @ self._TCP_TRANSFORM)
        return out

    def forward_kinematics(self, joint_rad: np.ndarray) -> np.ndarray:
        """4x4 pose of the TCP in the arm's base frame."""
        return self.frames(joint_rad)[-1]

    def _numeric_jacobian(self, joint_rad: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6xN Jacobian (3 position rows + 3 orientation rows) via forward differences."""
        n = len(joint_rad)
        jac = np.zeros((6, n))
        t0 = self.forward_kinematics(joint_rad)
        for i in range(n):
            perturbed = joint_rad.copy()
            perturbed[i] += eps
            t1 = self.forward_kinematics(perturbed)
            jac[:3, i] = (t1[:3, 3] - t0[:3, 3]) / eps
            jac[3:, i] = _rotation_error(t0[:3, :3], t1[:3, :3]) / eps
        return jac

    def inverse_kinematics(
        self,
        current_joint_rad: np.ndarray,
        target_pose: np.ndarray,
        position_weight: float = 1.0,
        orientation_weight: float = 0.05,
        max_iters: int = 50,
        tol: float = 1e-5,
        damping: float = 0.05,
        max_step_rad: float = 0.2,
    ) -> np.ndarray:
        """Damped-least-squares numeric IK, seeded at `current_joint_rad`.

        5 joints can't hit an arbitrary 6D pose exactly (rank-deficient by one), hence the low
        default `orientation_weight`: position tracks closely, orientation settles wherever the
        remaining degree of freedom lands. `max_step_rad` caps how far a single solve can move
        a joint, so a target near a singularity produces a bounded (if imperfect) step rather
        than a wild swing on real hardware.
        """
        q = np.array(current_joint_rad, dtype=float).copy()
        weights = np.array([position_weight] * 3 + [orientation_weight] * 3)

        for _ in range(max_iters):
            t_current = self.forward_kinematics(q)
            pos_err = target_pose[:3, 3] - t_current[:3, 3]
            rot_err = _rotation_error(t_current[:3, :3], target_pose[:3, :3])
            err = np.concatenate([pos_err, rot_err])
            if np.linalg.norm(err) < tol:
                break

            jac = self._numeric_jacobian(q) * weights[:, None]
            weighted_err = err * weights
            jjt = jac @ jac.T + (damping**2) * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, weighted_err)
            dq = np.clip(dq, -max_step_rad, max_step_rad)
            q = q + dq

        for i, name in enumerate(self.JOINT_NAMES):
            lo, hi = self.JOINT_LIMITS[name]
            q[i] = np.clip(q[i], lo, hi)
        return q
