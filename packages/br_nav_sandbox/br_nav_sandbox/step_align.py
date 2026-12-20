"""Locate the robot against a flat face in front of it from ONE 2-D lidar scan (pure numpy, no ROS).

Two faces are used, both seen head-on as a straight line of returns across the front of the robot:

  * the Level 2 face, standing on Level 1 facing east: the scan plane is below the L2 top, so the 300 mm face is a line;
  * the RAMP, standing on the ground in front of it: the scan plane cuts the ramp where the ramp is higher than the plane,
    and the near edge of that cut is a 1 m wide line across the ramp, with BOTH side edges of the ramp as its ends.

From the line: distance -> position along the robot's heading, slope -> yaw, ends of the line -> sideways position.
This is a localisation against the field itself, independent of wheel odometry and of the particle filter, so it removes
the few-centimetre errors that the navigation leaves (and a few centimetres decide whether the wheels stay on a 1 m ramp).
"""
import math

import numpy as np


def fit_face(ranges, angle_min, angle_inc, mount=(0.30, 0.0, 0.0), max_half_angle=math.radians(88.0), band=0.05,
             min_points=40, max_resid=0.03):
    """Fit the nearest straight face in front of the robot.

    Returns {"dist", "psi", "right", "left", "n", "resid"} or None.
      dist   perpendicular distance from the robot origin to the face (m)
      psi    robot yaw relative to facing the face square-on (rad, + = robot turned left / counter-clockwise)
      right  position of the face's right-hand end along the face, measured from the robot, + = to the robot's left
             (so a negative number: the end is on the right); None if that end is not inside the field of view
      left   same for the left-hand end (normally positive); None if not in view
    """
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_inc * np.arange(r.size)
    a = (a + math.pi) % (2.0 * math.pi) - math.pi
    ok = np.isfinite(r) & (np.abs(a) < max_half_angle)
    if ok.sum() < min_points:
        return None
    r, a = r[ok], a[ok]
    ar = a + mount[2]
    X = r * np.cos(ar) + mount[0]                       # robot frame: x forward, y left
    Y = r * np.sin(ar) + mount[1]
    fwd = X > 0.0
    X, Y, r, a = X[fwd], Y[fwd], r[fwd], a[fwd]
    if X.size < min_points:
        return None
    # seed on the beams that point straight ahead (the face is in front; a wall beside the robot can be NEARER than the face,
    # e.g. the L1 west wall right next to the ramp), then refine a line x = d + k*y on its inliers
    ahead = np.abs(a) < math.radians(12.0)
    seed = X[ahead] if ahead.sum() >= 5 else np.sort(X)[: max(min_points, X.size // 3)]
    k, d = 0.0, float(np.median(seed))
    inl = np.abs(X - (d + k * Y)) < band
    for _ in range(4):
        if inl.sum() < min_points:
            return None
        k, d = np.polyfit(Y[inl], X[inl], 1)
        inl = np.abs(X - (d + k * Y)) < band
    if inl.sum() < min_points:
        return None
    resid = float(np.sqrt(np.mean((X[inl] - (d + k * Y[inl])) ** 2)))
    if resid > max_resid:
        return None
    psi = math.atan(k)                                  # the face looks rotated by -psi when the robot is rotated by +psi
    idx = np.where(inl)[0]
    guard = max_half_angle - math.radians(2.0)          # an end at the edge of the field of view we use is not a real end

    def along(i, outward):
        if abs(a[i]) >= guard:
            return None
        ye = float(Y[i]) + outward * 0.5 * float(r[i]) * angle_inc    # the true end is half a beam beyond the last hit
        xe = d + k * ye
        return xe * math.sin(psi) + ye * math.cos(psi)

    return {"dist": float(d * math.cos(psi)), "psi": float(psi),
            "right": along(idx[np.argmin(Y[idx])], -1.0), "left": along(idx[np.argmax(Y[idx])], +1.0),
            "n": int(inl.sum()), "resid": resid}


def l2_face_pose(ranges, angle_min, angle_inc, mount=(0.30, 0.0, 0.0), face_x=-1.5, south_y=-1.5, **kw):
    """Robot on Level 1 facing east (+x) at the L2 west face (field x = face_x, south end at field y = south_y).
    Returns {"x", "y", "yaw", "n", "resid"} (yaw relative to east; "y" None if the south end is not in view), or None."""
    f = fit_face(ranges, angle_min, angle_inc, mount, **kw)
    if f is None:
        return None
    y = None if f["right"] is None else south_y - f["right"]      # facing east, the robot's right is south
    return {"x": face_x - f["dist"], "y": y, "yaw": f["psi"], "n": f["n"], "resid": f["resid"]}


def ramp_face_pose(ranges, angle_min, angle_inc, mount, cut, ramp_x, ramp_dir, min_points=20, **kw):
    """Robot on the ground in front of the ramp foot, facing up the ramp.

    cut: the part of the ramp above the scan plane, (xmin, ymin, xmax, ymax) (FieldModel.ramp_rect(scan height));
    ramp_x: (west, east) side edges of the ramp; ramp_dir: +1 if the ramp climbs towards +y, -1 towards -y.
    Returns {"x", "y", "yaw", "n", "resid"} in the field frame (yaw absolute), or None. "x" averages both ends when both are
    in view (the ramp's centre line is what matters: each wheel edge must stay on it)."""
    f = fit_face(ranges, angle_min, angle_inc, mount, min_points=min_points, **kw)
    if f is None or (f["right"] is None and f["left"] is None):
        return None
    face_y = cut[3] if ramp_dir < 0 else cut[1]                   # the near edge of the cut, facing the robot
    y = face_y - ramp_dir * f["dist"]
    # facing up the ramp (+ramp_dir y), the robot's left is -ramp_dir x: an end at field x is at "left coordinate" -ramp_dir*x
    west, east = ramp_x
    right_x, left_x = (west, east) if ramp_dir < 0 else (east, west)
    xs = []
    if f["right"] is not None:
        xs.append(-ramp_dir * (-ramp_dir * right_x - f["right"]))
    if f["left"] is not None:
        xs.append(-ramp_dir * (-ramp_dir * left_x - f["left"]))
    yaw = math.pi / 2 * ramp_dir + f["psi"]
    return {"x": float(np.mean(xs)), "y": float(y), "yaw": float(yaw), "n": f["n"], "resid": f["resid"], "ends": len(xs)}
