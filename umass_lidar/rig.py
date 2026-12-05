"""Robot / sensor rig maths shared by every simulator backend (Isaac Gym today, Isaac Sim next).

numpy only: no isaacgym / isaacsim / torch import, and it must run on Python 3.8 + numpy 1.23 (umasstwin) as well as
Python 3.11 + numpy 2.x (the Isaac Sim env). tests/test_core_imports.py checks both.

    quaternions (xyzw)      quat_mul, quat_rot, quat_rpy, quat_yaw, quat_to_R
    cameras                 D455, pinhole_K, TopDownView (look-down framing + world -> pixel), chase_eye,
                            smooth_yaw, optical_pose (camera link pose -> OpenCV camera-to-world)
    wheeled robots          SkidSteer ((v, w) -> wheel speeds with yaw-rate feedback), ugv_spawn_z
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- quaternions, x y z w


def quat_mul(q, r):
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = r
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def quat_rot(q, v):
    """v rotated by the unit quaternion q."""
    qv = np.r_[v, 0.0]
    qc = np.array([-q[0], -q[1], -q[2], q[3]])
    return quat_mul(quat_mul(q, qv), qc)[:3]


def quat_rpy(roll, pitch, yaw):
    """xyzw of R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])


def quat_yaw(q):
    """Heading (rotation about world z) of an xyzw quaternion."""
    return float(np.arctan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------- cameras

# RealSense D455-like RGB-D (ideal depth: no stereo noise / holes; saved as uint16 mm, 0 = out of range)
D455 = dict(width=1280, height=720, fps=30, hfov=87.0, depth_min=0.52, depth_max=20.0)


def focal_px(width, hfov_deg):
    return width / (2 * np.tan(np.radians(hfov_deg) / 2))


def pinhole_K(spec):
    """3x3 intrinsics (list of lists) of a square-pixel pinhole camera with the principal point at the centre."""
    fx = focal_px(spec["width"], spec["hfov"])
    return [[fx, 0, spec["width"] / 2], [0, fx, spec["height"] / 2], [0, 0, 1]]


class TopDownView:
    """Straight-down perspective camera framing a ground area, north up / east right, optionally turned by theta
    (rad, CCW) so a rotated square is upright in the image. Holds the framing (camera height) and the world -> pixel
    projection used to draw overlays; a backend creates the actual camera at (cx, cy, z) looking down."""

    def __init__(self, center_xy, span_xy, ground_z, width=1080, height=1080, hfov=40.0, theta=0.0):
        self.w, self.h, self.hfov = width, height, hfov
        self.f = focal_px(width, hfov)
        need = max(span_xy[0] / width, span_xy[1] / height)          # metres per pixel
        self.cx, self.cy = map(float, center_xy)
        self.theta, self.ground_z = float(theta), ground_z
        self.z = ground_z + need * self.f

    def project(self, xyz):
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        z = xyz[:, 2] if xyz.shape[1] > 2 else np.full(len(xyz), self.ground_z)
        d = self.z - z
        dx, dy = xyz[:, 0] - self.cx, xyz[:, 1] - self.cy
        if self.theta:
            c, s = np.cos(self.theta), np.sin(self.theta)
            dx, dy = c * dx + s * dy, -s * dx + c * dy                 # world -> turned frame
        return np.stack([self.w / 2 + self.f * dx / d, self.h / 2 - self.f * dy / d], 1).astype(np.int32)


def smooth_yaw(prev, yaw, k):
    """prev moved a fraction k towards yaw along the shorter way round (prev None -> yaw)."""
    return yaw if prev is None else prev + k * ((yaw - prev + np.pi) % (2 * np.pi) - np.pi)


def chase_eye(pos, yaw, dist):
    """(eye, target) of the third-person camera dist behind (pos, heading yaw), looking slightly down at the robot."""
    eye = np.array([pos[0] - dist * np.cos(yaw), pos[1] - dist * np.sin(yaw), pos[2] + 0.45 * dist])
    return eye, np.array([pos[0], pos[1], pos[2] + 0.1 * dist])


def look_at_optical(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 OpenCV optical camera-to-world (x right, y down, z forward) of a camera at eye looking at target with no
    roll (image up as close to world up as possible)."""
    f = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(f, x), f], 1)
    T[:3, 3] = eye
    return T


def optical_pose(body_p, body_q, link_p, link_q, cam_to_cv):
    """4x4 camera-to-world of the OpenCV optical frame (x right, y down, z forward), in which K and the depth image
    hold: X_world = T @ [z * K^-1 (u, v, 1), 1]. body_*: pose of the link the camera is attached to (xyzw);
    link_*: camera offset in that link; cam_to_cv: 3x3 from the backend's camera axes to the optical axes."""
    unit = lambda q: np.asarray(q, dtype=np.float64) / np.linalg.norm(q)   # noqa: E731 (simulator quats are float32)
    Rb = quat_to_R(unit(body_q))
    T = np.eye(4)
    T[:3, :3] = Rb @ quat_to_R(unit(link_q)) @ cam_to_cv
    T[:3, 3] = np.asarray(body_p, dtype=np.float64) + Rb @ np.asarray(link_p, dtype=np.float64)
    return T


# ---------------------------------------------------------------- wheeled robots


class SkidSteer:
    """(v, w) body command -> left / right wheel angular speeds [rad/s] for a robot config of
    assets/robots/robots.json (wheel_radius, track, yaw_feedback)."""

    def __init__(self, cfg, dt):
        self.r, self.track = cfg["wheel_radius"], cfg["track"]
        self.feedback, self.dt, self._wi = bool(cfg.get("yaw_feedback")), dt, 0.0

    def wheel_speeds(self, v, w, measured_w=None):
        """measured_w: body yaw rate now (only used with yaw_feedback)."""
        if self.feedback and self.dt and measured_w is not None:
            # skid-steer scrub: the body yaws far slower than the wheel differential implies, so
            # close the loop on the measured yaw rate (PI, anti-windup clamp on the differential)
            self._wi = float(np.clip(self._wi + 6.0 * (w - measured_w) * self.dt, -12.0, 12.0))
            if abs(w) < 1e-3 and abs(v) < 1e-3:
                self._wi = 0.0
            w = w + 2.0 * (w - measured_w) + self._wi
        return (v - w * self.track / 2) / self.r, (v + w * self.track / 2) / self.r


def ugv_spawn_z(h, res, xy, cfg):
    """Spawn height of a UGV base: ground under xy + two wheel radii + 0.15 m, so it drops onto its wheels."""
    return float(h[int(xy[1] / res), int(xy[0] / res)]) + cfg["wheel_radius"] * 2 + 0.15
