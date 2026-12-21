"""The field as the robot's 2-D sensors and planner see it, built from the team's EXACT arena (1:1 scale).

Source: packages/br_nav_sandbox/worlds/robocon_2027_l1_sandbox.sdf.
Frame: map (x east, red side is x < 0, y north, z up, z = 0 on the ground).

Every collision of the arena model is read: boxes (also the ramps, which are boxes rolled about x), cylinders
(central pillar) and spheres (Mustika), the last two as their bounding square. A horizontal lidar scan at
absolute height h then sees every obstacle as axis-aligned rectangles: the cross-section of each solid at
that height. For a rolled box (the ramp wedge) that cross-section is the part whose surface is higher than h,
which is again a rectangle.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

Rect = Tuple[float, float, float, float]          # xmin, ymin, xmax, ymax


def default_arena_sdf_path() -> str:
    """Resolve worlds/robocon_2027_l1_sandbox.sdf via ROS 2 ament_index or package-relative fallback."""
    try:
        from ament_index_python.packages import get_package_share_directory

        candidate = os.path.join(
            get_package_share_directory('br_nav_sandbox'),
            'worlds',
            'robocon_2027_l1_sandbox.sdf',
        )
        if os.path.isfile(candidate):
            return candidate
    except Exception:
        pass

    local = Path(__file__).resolve().parents[1] / 'worlds' / 'robocon_2027_l1_sandbox.sdf'
    if local.is_file():
        return str(local)
    raise FileNotFoundError(
        f'Could not locate robocon_2027_l1_sandbox.sdf (checked ament share and {local})'
    )


def _floats(text, n=6):
    v = [float(x) for x in (text or '').split()]
    return v + [0.0] * (n - len(v))


class Solid:
    """One collision shape: x/y footprint, z range, and for a rolled box its tilted (y, z) outline."""
    __slots__ = ('name', 'x0', 'x1', 'y0', 'y1', 'z0', 'z1', 'yz')

    def __init__(self, name, x0, x1, y0, y1, z0, z1, yz=None):
        self.name, self.x0, self.x1, self.y0, self.y1, self.z0, self.z1, self.yz = (
            name, x0, x1, y0, y1, z0, z1, yz
        )

    def rect(self, h: float) -> Optional[Rect]:
        """Cross-section at absolute height h (None if the plane misses the solid)."""
        if self.yz is None:
            if self.z0 <= h < self.z1:
                return (self.x0, self.y0, self.x1, self.y1)
            return None
        ys = []
        pts = self.yz
        for i in range(4):
            (ya, za), (yb, zb) = pts[i], pts[(i + 1) % 4]
            if (za - h) * (zb - h) < 0 or za == h:
                t = 0.0 if zb == za else (h - za) / (zb - za)
                ys.append(ya + t * (yb - ya))
        if len(ys) < 2:
            return None
        return (self.x0, min(ys), self.x1, max(ys))

    def footprint(self) -> Rect:
        return (self.x0, self.y0, self.x1, self.y1)


def parse_arena(path: str) -> List[Solid]:
    root = ET.parse(path).getroot()
    arena = [m for m in root.findall('world/model') if 'arena' in m.get('name', '')][0]
    mp = _floats(arena.findtext('pose'))
    assert all(abs(v) < 1e-9 for v in mp), 'the arena model is expected at the world origin'
    out: List[Solid] = []
    for link in arena.findall('link'):
        px, py, pz, roll, pitch, yaw = _floats(link.findtext('pose'))
        for col in link.findall('collision'):
            g = col.find('geometry')[0]
            if g.tag == 'box':
                sx, sy, sz = _floats(g.findtext('size'), 3)[:3]
            elif g.tag == 'cylinder':
                r, ln = float(g.findtext('radius')), float(g.findtext('length'))
                sx, sy, sz = 2 * r, 2 * r, ln
            elif g.tag == 'sphere':
                r = float(g.findtext('radius'))
                sx = sy = sz = 2 * r
            else:
                continue
            assert abs(pitch) < 1e-9 and abs(yaw) < 1e-9, (
                'only boxes rolled about x are supported (%s)' % link.get('name')
            )
            if abs(roll) < 1e-9:
                out.append(
                    Solid(
                        link.get('name'),
                        px - sx / 2, px + sx / 2,
                        py - sy / 2, py + sy / 2,
                        pz - sz / 2, pz + sz / 2,
                    )
                )
                continue
            c, s = math.cos(roll), math.sin(roll)
            yz = [
                (py + c * a - s * b, pz + s * a + c * b)
                for a, b in ((-sy / 2, -sz / 2), (sy / 2, -sz / 2), (sy / 2, sz / 2), (-sy / 2, sz / 2))
            ]
            ys, zs = [p[0] for p in yz], [p[1] for p in yz]
            out.append(
                Solid(link.get('name'), px - sx / 2, px + sx / 2, min(ys), max(ys), min(zs), max(zs), yz)
            )
    return out


class FieldModel:
    GROUND_TOP = 0.001            # solids not above this are the floor itself

    def __init__(
        self,
        cfg: Optional[Dict] = None,
        sdf_path: Optional[str] = None,
        ramp: Optional[str] = None,
        bounds: Tuple[float, float, float, float] = (-5.5, -5.5, 5.5, 5.5),
    ) -> None:
        self.cfg = cfg or {}
        nav = self.cfg.get('nav', {})
        resolved_sdf = sdf_path if sdf_path else default_arena_sdf_path()
        self.sdf_path = resolved_sdf
        self.solids = [s for s in parse_arena(resolved_sdf) if s.z1 > self.GROUND_TOP]
        by = {s.name: s for s in self.solids}

        s = by['l1_side_wall_base']
        self.l1: Rect = s.footprint()
        self.l1_top = s.z1
        s = by['level_2_area']
        self.l2: Rect = s.footprint()
        self.l2_top = s.z1

        # the ramp of the team: its TOP surface is what the robot drives on.
        name = ramp or nav.get('ramp', 'ramp_red')
        r = by[name]
        yz = r.yz
        low = sorted([yz[2], yz[3]], key=lambda p: p[1])
        (ya, za), (yb, zb) = low
        self.ramp_x = (r.x0, r.x1)
        self.ramp_foot = (ya, za)
        self.ramp_top = (yb, zb)
        self.ramp_slope = (zb - za) / (yb - ya)
        self.ramp_dir = 1.0 if yb > ya else -1.0
        self.ramp_name = name

        raw_bounds = nav.get('bounds', bounds)
        self.bounds: Rect = tuple(float(v) for v in raw_bounds)  # type: ignore[assignment]
        self.edge = float(nav.get('edge_margin', 0.30))
        self.plan_min_h = float(nav.get('plan_min_height', 0.12))
        self.plan_max_z0 = float(nav.get('plan_max_base', 0.30))

    # ------------------------------------------------------------------ what a scan at height h sees
    def ramp_rect(self, h: float) -> Optional[Rect]:
        """The part of the ramp that is higher than the scan plane."""
        s = [s for s in self.solids if s.name == self.ramp_name][0]
        return s.rect(h)

    def obstacles(self, h: float) -> List[Rect]:
        """Rectangles a horizontal scan at absolute height h hits."""
        out: List[Rect] = []
        for s in self.solids:
            r = s.rect(h)
            if r is not None:
                out.append(r)
        return out

    # ------------------------------------------------------------------ geometry on a set of rectangles
    @staticmethod
    def distance(pts: np.ndarray, rects: List[Rect]) -> np.ndarray:
        """Distance from each point (..., 2) to the nearest rectangle; 0 inside."""
        d = np.full(pts.shape[:-1], np.inf)
        x, y = pts[..., 0], pts[..., 1]
        for x0, y0, x1, y1 in rects:
            dx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
            d = np.minimum(d, np.hypot(dx, dy))
        return d

    @staticmethod
    def raycast(origin, angles: np.ndarray, rects: List[Rect], max_range: float) -> np.ndarray:
        """First hit distance along each ray (inf if none within max_range). origin = (x, y) or (N, 2) per ray."""
        o = np.asarray(origin, dtype=float)
        ox = np.broadcast_to(o[..., 0], angles.shape)
        oy = np.broadcast_to(o[..., 1], angles.shape)
        dx, dy = np.cos(angles), np.sin(angles)
        best = np.full(angles.shape, np.inf)
        with np.errstate(divide='ignore', invalid='ignore'):
            for x0, y0, x1, y1 in rects:
                tx0, tx1 = (x0 - ox) / dx, (x1 - ox) / dx
                ty0, ty1 = (y0 - oy) / dy, (y1 - oy) / dy
                tn = np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1))
                tf = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
                tn = np.where(np.isnan(tn), -np.inf, tn)
                hit = (tn <= tf) & (tf > 0) & (tn > 0)
                best = np.where(hit, np.minimum(best, tn), best)
        return np.where(best <= max_range, best, np.inf)

    # ------------------------------------------------------------------ planning grid
    def ground_blockers(self) -> List[Rect]:
        """Footprints of everything a robot standing on the floor cannot drive over."""
        return [s.footprint() for s in self.solids if s.z1 > self.plan_min_h and s.z0 < self.plan_max_z0]

    def planning_grid(self, res: float, inflate: float):
        """(origin_xy, blocked[ny, nx]) over the field."""
        x0, y0, x1, y1 = self.bounds
        nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
        xs = x0 + (np.arange(nx) + 0.5) * res
        ys = y0 + (np.arange(ny) + 0.5) * res
        pts = np.stack(np.meshgrid(xs, ys), axis=-1)
        blocked = self.distance(pts, self.ground_blockers()) < inflate
        e = self.edge
        outside = (
            (pts[..., 0] < x0 + e)
            | (pts[..., 0] > x1 - e)
            | (pts[..., 1] < y0 + e)
            | (pts[..., 1] > y1 - e)
        )
        return (x0, y0), blocked | outside

    def ramp_staging(self, standoff: float = 0.5):
        """Pose in front of the ramp foot, facing up it: (x, y, yaw)."""
        d = self.ramp_dir
        return ((self.ramp_x[0] + self.ramp_x[1]) / 2.0, self.ramp_foot[0] - d * standoff, math.pi / 2 * d)
