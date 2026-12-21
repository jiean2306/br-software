"""Monte-Carlo localisation against the field model (known map, 2-D lidar, wheel odometry, IMU yaw rate).

State of each particle: pose (x, y, theta) in the map frame.
  predict  body-frame motion from odometry (translation) and the IMU gyro (rotation, more trustworthy than the wheels
           on a mecanum robot, which slip when turning) + noise that grows with the distance moved
  update   likelihood-field model: the end point of every (sub-sampled) beam should lie on an obstacle surface
  resample systematic, when the effective sample size drops below half

Supports multi-level arenas (Ground, Level 1, Level 2) via `set_scan_height(z_abs)`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from br_nav_sandbox.geometry import wrap  # noqa: F401


class ParticleFilter:
    def __init__(
        self,
        field,
        cfg: Optional[Dict] = None,
        rng=None,
        particles: int = 400,
        beam_stride: int = 10,
        sigma_hit: float = 0.08,
        z_hit: float = 0.8,
        z_rand: float = 0.2,
        range_min: float = 0.08,
        range_max: float = 8.0,
        mount: Tuple[float, float] = (0.0, 0.0),
        height: float = 0.18,
    ) -> None:
        nav = (cfg or {}).get('nav', {})
        P = nav.get('localizer', {})
        L = nav.get('lidar', {})

        self.field = field
        self.rng = rng or np.random.default_rng(1)
        self.n = int(P.get('particles', particles))
        self.stride = max(1, int(P.get('beam_stride', beam_stride)))
        self.sig = float(P.get('sigma_hit', sigma_hit))
        self.z_hit = float(P.get('z_hit', z_hit))
        self.z_rand = float(P.get('z_rand', z_rand))
        self.rmax = float(L.get('range_max', range_max))
        self.rmin = float(L.get('range_min', range_min))
        self.mount = (float(L.get('x', mount[0])), float(L.get('y', mount[1])))
        self.height = float(L.get('z', height))

        self.p = np.zeros((self.n, 3))
        self.w = np.full(self.n, 1.0 / self.n)
        self.scan_z = self.height
        self.rects = field.obstacles(self.scan_z)

    def set_scan_height(self, z_abs: float) -> None:
        """Update obstacle cross-sections when BR changes floor elevation (Ground / L1 / L2)."""
        if abs(float(z_abs) - self.scan_z) > 0.03:
            self.scan_z = float(z_abs)
            self.rects = self.field.obstacles(self.scan_z)

    # ------------------------------------------------------------------
    def init(self, pose, sigma):
        self.p[:, 0] = pose[0] + self.rng.normal(0, sigma[0], self.n)
        self.p[:, 1] = pose[1] + self.rng.normal(0, sigma[1], self.n)
        self.p[:, 2] = pose[2] + self.rng.normal(0, sigma[2], self.n)
        self.w[:] = 1.0 / self.n

    def predict(self, dx, dy, dth, noise_xy=0.06, noise_th=0.04):
        """(dx, dy, dth): motion in the robot's own frame since the last call."""
        c, s = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
        dist = math.hypot(dx, dy)
        n = self.n
        sx = noise_xy * dist + 0.002
        sth = noise_th * abs(dth) + 0.002 + 0.01 * dist
        ex = dx + self.rng.normal(0, sx, n)
        ey = dy + self.rng.normal(0, sx, n)
        self.p[:, 0] += c * ex - s * ey
        self.p[:, 1] += s * ex + c * ey
        self.p[:, 2] = wrap_arr(self.p[:, 2] + dth + self.rng.normal(0, sth, n))

    def update(self, ranges: np.ndarray, angles: np.ndarray):
        """ranges / angles: the full scan in the sensor frame (sensor = robot pose + mount, same heading)."""
        if not self.rects:
            return
        idx = np.arange(0, len(ranges), self.stride)
        r, a = np.asarray(ranges)[idx], np.asarray(angles)[idx]
        ok = np.isfinite(r) & (r > self.rmin) & (r < self.rmax)
        if ok.sum() < 5:
            return                                           # nothing to learn from this scan
        r, a = r[ok], a[ok]
        th = self.p[:, 2:3]
        sx = self.p[:, 0:1] + np.cos(th) * self.mount[0] - np.sin(th) * self.mount[1]
        sy = self.p[:, 1:2] + np.sin(th) * self.mount[0] + np.cos(th) * self.mount[1]
        bx = sx + r[None, :] * np.cos(th + a[None, :])
        by = sy + r[None, :] * np.sin(th + a[None, :])
        d = self.field.distance(np.stack([bx, by], axis=-1), self.rects)
        like = self.z_hit * np.exp(-0.5 * (d / self.sig) ** 2) + self.z_rand / self.rmax
        logw = np.log(like).sum(axis=1)
        logw -= logw.max()
        w = self.w * np.exp(logw)
        s_ = w.sum()
        self.w = w / s_ if s_ > 0 else np.full(self.n, 1.0 / self.n)
        if 1.0 / np.sum(self.w ** 2) < self.n / 2:
            self._resample()

    def _resample(self):
        pos = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.searchsorted(np.cumsum(self.w), pos)
        idx = np.minimum(idx, self.n - 1)
        self.p = self.p[idx].copy()
        self.w[:] = 1.0 / self.n

    # ------------------------------------------------------------------
    def estimate(self):
        """(pose, (sx, sy, sth)): weighted mean and spread."""
        w = self.w
        x = float(np.sum(w * self.p[:, 0]))
        y = float(np.sum(w * self.p[:, 1]))
        th = math.atan2(
            float(np.sum(w * np.sin(self.p[:, 2]))),
            float(np.sum(w * np.cos(self.p[:, 2]))),
        )
        sx = math.sqrt(float(np.sum(w * (self.p[:, 0] - x) ** 2)))
        sy = math.sqrt(float(np.sum(w * (self.p[:, 1] - y) ** 2)))
        sth = math.sqrt(float(np.sum(w * wrap_arr(self.p[:, 2] - th) ** 2)))
        return (x, y, th), (sx, sy, sth)


def wrap_arr(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
