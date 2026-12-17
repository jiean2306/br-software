#!/usr/bin/env python3
"""
ToF Floor-Hazard, Step & Rear-Obstacle Monitor for ABU Robocon 2027 BR v7.

Subscribes to:
  - /tof/front/range      (downward VL53L1X, CH0)
  - /tof/mid/range        (downward VL53L1X, CH1)
  - /tof/rear/range       (downward VL53L1X, CH2)
  - /tof/rear_left/range  (rear horizontal VL53L1X, CH3)
  - /tof/rear_right/range (rear horizontal VL53L1X, CH4)
  - /odom                 (active floor elevation & velocity)

Publishes:
  - /br_tof_hazards       (visualization_msgs/MarkerArray: drops, steps, rear dynamic obstacles)
  - /br_tof_cliff_stop    (std_msgs/Bool: True if confirmed drop-off detected)
  - /br_tof_rear_stop     (std_msgs/Bool: True if rear obstacle < rear_brake_dist_m)
  - /br_tof_status        (std_msgs/String: live human-readable status of all 5 ToFs)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from br_nav_sandbox.l1_sim_bridge import (
    Segment2D,
    build_ground_arena_wall_segments,
    build_l1_arena_wall_segments,
    build_l2_arena_wall_segments,
    point_to_segment_distance,
)
from br_nav_sandbox.traversability_costmap import level_from_z, z_from_level


def transform_local_point(
    px: float, py: float, pz: float, tf_msg: TransformStamped
) -> Tuple[float, float, float]:
    """Transform a point (px, py, pz) from child_frame into header.frame_id using tf_msg."""
    q = tf_msg.transform.rotation
    qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)

    # Hamilton quaternion rotation: v' = v + qw * t + (q_xyz x t), where t = 2 * (q_xyz x v)
    tx = 2.0 * (qy * pz - qz * py)
    ty = 2.0 * (qz * px - qx * pz)
    tz = 2.0 * (qx * py - qy * px)

    rx = px + qw * tx + (qy * tz - qz * ty)
    ry = py + qw * ty + (qz * tx - qx * tz)
    rz = pz + qw * tz + (qx * ty - qy * tx)

    tr = tf_msg.transform.translation
    return (rx + float(tr.x), ry + float(tr.y), rz + float(tr.z))


class TofHazardMonitorNode(Node):
    def __init__(self) -> None:
        super().__init__('tof_hazard_monitor')

        # Tunable ROS parameters (all float params use .0!)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('drop_threshold_m', 0.08)       # floor >8 cm lower -> POSSIBLE_DROP
        self.declare_parameter('step_threshold_m', 0.08)       # surface >8 cm higher -> POSSIBLE_STEP
        self.declare_parameter('surface_tolerance_m', 0.06)    # within +-6 cm -> VALID_SURFACE
        self.declare_parameter('confirm_count', 3)             # consecutive readings to confirm hazard
        self.declare_parameter('rear_brake_dist_m', 0.35)      # immediate rear brake threshold (m)
        self.declare_parameter('rear_confirm_count', 2)        # consecutive readings for rear brake
        self.declare_parameter('static_wall_margin_m', 0.15)   # >15 cm from static wall -> dynamic obstacle
        self.declare_parameter('hazard_ttl_s', 1.0)            # expire stale markers after 1.0 s

        self._active_level: str = 'ground'
        self._vx: float = 0.0

        # Pre-load static arena walls per floor (to separate static walls vs enemy robots behind BR)
        self._static_walls: Dict[str, List[Segment2D]] = {
            'ground': build_ground_arena_wall_segments(),
            'level_1': build_l1_arena_wall_segments(),
            'level_2': build_l2_arena_wall_segments(),
        }

        # Per-sensor live state tracking
        self._down_names = ('front', 'mid', 'rear')
        self._rear_names = ('rear_left', 'rear_right')

        self._states: Dict[str, str] = {n: 'UNKNOWN' for n in self._down_names + self._rear_names}
        self._last_ranges: Dict[str, float] = {n: float('nan') for n in self._down_names + self._rear_names}
        self._drop_streak: Dict[str, int] = {n: 0 for n in self._down_names}
        self._step_streak: Dict[str, int] = {n: 0 for n in self._down_names}
        self._rear_close_streak: Dict[str, int] = {n: 0 for n in self._rear_names}

        # Active hazard points keyed by (kind, sensor_name) -> (wx, wy, wz, timestamp_sec)
        self._active_hazards: Dict[Tuple[str, str], Tuple[float, float, float, float]] = {}

        # TF2 listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Subscriptions
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.tof_subs = [
            self.create_subscription(Range, '/tof/front/range',      lambda m: self._down_cb('front', m), 10),
            self.create_subscription(Range, '/tof/mid/range',        lambda m: self._down_cb('mid', m), 10),
            self.create_subscription(Range, '/tof/rear/range',       lambda m: self._down_cb('rear', m), 10),
            self.create_subscription(Range, '/tof/rear_left/range',  lambda m: self._rear_cb('rear_left', m), 10),
            self.create_subscription(Range, '/tof/rear_right/range', lambda m: self._rear_cb('rear_right', m), 10),
        ]

        # Publishers
        self.hazards_pub = self.create_publisher(MarkerArray, '/br_tof_hazards', 10)
        self.cliff_stop_pub = self.create_publisher(Bool, '/br_tof_cliff_stop', 10)
        self.rear_stop_pub = self.create_publisher(Bool, '/br_tof_rear_stop', 10)
        self.status_pub = self.create_publisher(String, '/br_tof_status', 10)

        # 10 Hz output & TTL cleanup timer
        self.timer = self.create_timer(0.10, self._publish_outputs)
        self.get_logger().info('TofHazardMonitorNode ready (3 downward + 2 rear horizontal ToFs).')

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        self._active_level = level_from_z(float(msg.pose.pose.position.z))
        self._vx = float(msg.twist.twist.linear.x)

    def _lookup_map_to_sensor(self, frame_id: str) -> Optional[TransformStamped]:
        if not frame_id:
            return None
        map_frame = str(self.get_parameter('map_frame').value)
        try:
            return self.tf_buffer.lookup_transform(map_frame, frame_id, rclpy.time.Time())
        except Exception:
            return None

    def _down_cb(self, name: str, msg: Range) -> None:
        r = float(msg.range)
        self._last_ranges[name] = r
        r_min = float(msg.min_range)
        r_max = float(msg.max_range)

        # Conservative handling: never treat a single invalid/inf reading as a confirmed hole
        if math.isnan(r) or math.isinf(r) or r < r_min or r > r_max:
            self._states[name] = 'UNKNOWN'
            self._drop_streak[name] = 0
            self._step_streak[name] = 0
            return

        tf_msg = self._lookup_map_to_sensor(msg.header.frame_id)
        if tf_msg is None:
            return

        # Optical axis of every tof_*_link is local +X -> hit point is (r, 0, 0)
        hit_x, hit_y, hit_z = transform_local_point(r, 0.0, 0.0, tf_msg)
        expected_floor_z = z_from_level(self._active_level)
        delta_z = hit_z - expected_floor_z

        drop_thresh = float(self.get_parameter('drop_threshold_m').value)
        step_thresh = float(self.get_parameter('step_threshold_m').value)
        surf_tol = float(self.get_parameter('surface_tolerance_m').value)
        confirm_n = int(self.get_parameter('confirm_count').value)
        now_s = self._now_sec()

        if delta_z < -drop_thresh:
            self._drop_streak[name] += 1
            self._step_streak[name] = 0
            if self._drop_streak[name] >= confirm_n:
                self._states[name] = 'POSSIBLE_DROP'
                self._active_hazards[('drop', name)] = (hit_x, hit_y, expected_floor_z, now_s)
        elif delta_z > step_thresh:
            self._step_streak[name] += 1
            self._drop_streak[name] = 0
            if self._step_streak[name] >= confirm_n:
                self._states[name] = 'POSSIBLE_STEP'
                self._active_hazards[('step', name)] = (hit_x, hit_y, hit_z, now_s)
        elif abs(delta_z) <= surf_tol:
            self._drop_streak[name] = 0
            self._step_streak[name] = 0
            self._states[name] = 'VALID_SURFACE'
            self._active_hazards.pop(('drop', name), None)
            self._active_hazards.pop(('step', name), None)
        else:
            # In the deadband between surf_tol and drop/step threshold
            self._drop_streak[name] = 0
            self._step_streak[name] = 0

    def _rear_cb(self, name: str, msg: Range) -> None:
        r = float(msg.range)
        self._last_ranges[name] = r
        r_min = float(msg.min_range)
        r_max = float(msg.max_range)

        # Out-of-range (inf) on horizontal ToF means clear path behind robot
        if math.isinf(r) or r > r_max:
            self._rear_close_streak[name] = 0
            self._states[name] = 'CLEAR'
            self._active_hazards.pop(('rear_dyn', name), None)
            return

        if math.isnan(r) or r < r_min:
            self._states[name] = 'UNKNOWN'
            return

        brake_dist = float(self.get_parameter('rear_brake_dist_m').value)
        if r < brake_dist:
            self._rear_close_streak[name] += 1
        else:
            self._rear_close_streak[name] = 0

        tf_msg = self._lookup_map_to_sensor(msg.header.frame_id)
        if tf_msg is None:
            return

        # Rear horizontal ToF also measures along local +X (joint yaw = pi)
        hit_x, hit_y, hit_z = transform_local_point(r, 0.0, 0.0, tf_msg)
        walls = self._static_walls.get(self._active_level, [])
        wall_margin = float(self.get_parameter('static_wall_margin_m').value)
        min_wall_dist = min((point_to_segment_distance(hit_x, hit_y, s) for s in walls), default=10.0)

        if min_wall_dist > wall_margin:
            self._states[name] = 'REAR_DYNAMIC_OBSTACLE'
            self._active_hazards[('rear_dyn', name)] = (hit_x, hit_y, hit_z, self._now_sec())
        else:
            self._states[name] = 'REAR_STATIC_WALL'
            self._active_hazards.pop(('rear_dyn', name), None)

    def _publish_outputs(self) -> None:
        now = self.get_clock().now().to_msg()
        now_s = self._now_sec()
        ttl = float(self.get_parameter('hazard_ttl_s').value)
        map_frame = str(self.get_parameter('map_frame').value)
        rear_confirm = int(self.get_parameter('rear_confirm_count').value)

        # Expire stale hazards
        stale = [k for k, v in self._active_hazards.items() if (now_s - v[3]) > ttl]
        for k in stale:
            del self._active_hazards[k]

        # 1. Cliff stop flag (any confirmed downward drop-off)
        cliff_stop = Bool()
        cliff_stop.data = any(self._states[n] == 'POSSIBLE_DROP' for n in self._down_names)
        self.cliff_stop_pub.publish(cliff_stop)

        # 2. Rear obstacle stop flag (either rear horizontal ToF < rear_brake_dist_m)
        rear_stop = Bool()
        rear_stop.data = any(self._rear_close_streak[n] >= rear_confirm for n in self._rear_names)
        self.rear_stop_pub.publish(rear_stop)

        # 3. RViz2 hazard markers (3 CUBE_LIST/SPHERE_LIST buckets: drop, step, rear_dyn)
        buckets: Dict[str, List[Point]] = {'drop': [], 'step': [], 'rear_dyn': []}
        for (kind, _), (hx, hy, hz, _) in self._active_hazards.items():
            buckets[kind].append(Point(x=float(hx), y=float(hy), z=float(hz + 0.04)))

        styles = (
            (0, 'drop',     Marker.SPHERE_LIST, (1.00, 0.10, 0.10, 0.95), 0.12),  # Red = Drop-off
            (1, 'step',     Marker.CUBE_LIST,   (1.00, 0.65, 0.00, 0.90), 0.10),  # Amber = Step/Ledge
            (2, 'rear_dyn', Marker.CUBE_LIST,   (0.95, 0.15, 0.95, 0.95), 0.14),  # Magenta = Rear Enemy/Obstacle
        )
        m_array = MarkerArray()
        for mid, key, mtype, (cr, cg, cb, ca), scale_m in styles:
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = map_frame
            m.ns = 'tof_hazards'
            m.id = mid
            m.type = mtype
            pts = buckets[key]
            if not pts:
                m.action = Marker.DELETE
            else:
                m.action = Marker.ADD
                m.pose.orientation.w = 1.0
                m.scale.x = scale_m
                m.scale.y = scale_m
                m.scale.z = scale_m
                m.color.r, m.color.g, m.color.b, m.color.a = cr, cg, cb, ca
                m.points = pts
            m_array.markers.append(m)
        self.hazards_pub.publish(m_array)

        # 4. Human-readable status string
        parts = []
        for n in self._down_names + self._rear_names:
            val = self._last_ranges[n]
            val_str = 'inf' if math.isinf(val) else ('nan' if math.isnan(val) else f'{val:.2f}m')
            parts.append(f'{n}:{val_str}({self._states[n]})')
        status = String()
        status.data = (
            f'Lvl={self._active_level.upper()} | '
            f'CliffStop={cliff_stop.data} | RearStop={rear_stop.data} | '
            + ' | '.join(parts)
        )
        self.status_pub.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TofHazardMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
