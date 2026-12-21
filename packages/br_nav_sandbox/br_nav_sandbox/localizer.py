#!/usr/bin/env python3
"""Particle-filter localiser: where is the robot in the MAP frame?

  sub  /odom                 nav_msgs/Odometry      wheel odometry (odom frame)
  sub  /imu/data             sensor_msgs/Imu        yaw-rate gyro
  sub  /scan                 sensor_msgs/LaserScan  2-D lidar
  sub  /br/nav/origin        geometry_msgs/PoseStamped   re-initialise: "the robot is exactly here now"
  pub  /br/pose              geometry_msgs/PoseWithCovarianceStamped   estimated pose in the map frame
  pub  TF map -> odom        (disable l1_sim_bridge's static map -> odom when running this node!)
  pub  /br/pose_quality      std_msgs/Float32MultiArray  [sigma_x, sigma_y, sigma_yaw, effective particles / N]

Ported from br-ros2-drive-stairs/br_nav/localizer.py to br_nav_sandbox with:
  * ROS 2 parameter integration (reads from br_nav_sandbox_params.yaml)
  * `map` frame convention (replaces `field`)
  * Multi-level scan height updates (Ground / Level 1 / Level 2) from `/odom` z.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32MultiArray
from tf2_ros import TransformBroadcaster

from br_nav_sandbox.field_model import FieldModel
from br_nav_sandbox.geometry import compose, inverse, relative, yaw_from_quat
from br_nav_sandbox.particle_filter import ParticleFilter


class Localizer(Node):
    def __init__(self) -> None:
        super().__init__('localizer')

        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('team_side', 'red')
        self.declare_parameter('sdf_path', '')

        # Initial start pose in map frame (Red Ground Start/Retry Zone facing North)
        self.declare_parameter('initial_x', -4.35)
        self.declare_parameter('initial_y', -5.15)
        self.declare_parameter('initial_z', 0.00)
        self.declare_parameter('initial_yaw', 1.5707963)
        self.declare_parameter('start_sigma_x', 0.15)
        self.declare_parameter('start_sigma_y', 0.15)
        self.declare_parameter('start_sigma_yaw', 0.05)

        # LiDAR mount & particle filter parameters
        self.declare_parameter('lidar_offset_x', 0.0)
        self.declare_parameter('lidar_offset_y', 0.0)
        self.declare_parameter('lidar_offset_z', 0.18)
        self.declare_parameter('range_min', 0.08)
        self.declare_parameter('range_max', 8.0)
        self.declare_parameter('particles', 400)
        self.declare_parameter('beam_stride', 10)
        self.declare_parameter('sigma_hit', 0.08)
        self.declare_parameter('z_hit', 0.8)
        self.declare_parameter('z_rand', 0.2)

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        side = str(self.get_parameter('team_side').value).strip().lower()
        ramp_name = 'ramp_blue' if side == 'blue' else 'ramp_red'
        sdf_override = str(self.get_parameter('sdf_path').value).strip() or None

        self.field = FieldModel(sdf_path=sdf_override, ramp=ramp_name)
        self.lidar_z = float(self.get_parameter('lidar_offset_z').value)
        self.floor_z = float(self.get_parameter('initial_z').value)

        self.pf = ParticleFilter(
            self.field,
            particles=int(self.get_parameter('particles').value),
            beam_stride=int(self.get_parameter('beam_stride').value),
            sigma_hit=float(self.get_parameter('sigma_hit').value),
            z_hit=float(self.get_parameter('z_hit').value),
            z_rand=float(self.get_parameter('z_rand').value),
            range_min=float(self.get_parameter('range_min').value),
            range_max=float(self.get_parameter('range_max').value),
            mount=(
                float(self.get_parameter('lidar_offset_x').value),
                float(self.get_parameter('lidar_offset_y').value),
            ),
            height=self.floor_z + self.lidar_z,
        )

        self.sigma0 = (
            float(self.get_parameter('start_sigma_x').value),
            float(self.get_parameter('start_sigma_y').value),
            float(self.get_parameter('start_sigma_yaw').value),
        )
        self.start = (
            float(self.get_parameter('initial_x').value),
            float(self.get_parameter('initial_y').value),
            float(self.get_parameter('initial_yaw').value),
        )
        self.pf.init(self.start, self.sigma0)

        self.odom = None            # latest odom pose (x, y, yaw)
        self.odom_ref = None        # odom pose at the last filter step
        self.gyro_int = 0.0         # integrated gyro since the last step
        self.gyro_t = None
        self.pose = self.start
        self.tf = TransformBroadcaster(self)

        self.create_subscription(Odometry, '/odom', self._on_odom, 20)
        self.create_subscription(Imu, '/imu/data', self._on_imu, 50)
        self.create_subscription(LaserScan, '/scan', self._on_scan, 5)
        self.create_subscription(PoseStamped, '/br/nav/origin', self._on_origin, 5)

        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, '/br/pose', 10)
        self.pub_q = self.create_publisher(Float32MultiArray, '/br/pose_quality', 5)
        self.create_timer(0.05, self._publish)
        self.get_logger().info(
            f'Localizer ready: {self.pf.n} particles, map_frame={self.map_frame}, '
            f'start={[round(v, 2) for v in self.start]} +- {list(self.sigma0)}, '
            f'sdf={self.field.sdf_path}'
        )

    # ------------------------------------------------------------------ inputs
    def _on_odom(self, m: Odometry) -> None:
        self.odom = (
            float(m.pose.pose.position.x),
            float(m.pose.pose.position.y),
            yaw_from_quat(m.pose.pose.orientation),
        )
        new_z = float(m.pose.pose.position.z)
        if abs(new_z - self.floor_z) > 0.05:
            self.floor_z = new_z
            self.pf.set_scan_height(self.floor_z + self.lidar_z)
        if self.odom_ref is None:
            self.odom_ref = self.odom

    def _on_imu(self, m: Imu) -> None:
        t = float(m.header.stamp.sec) + float(m.header.stamp.nanosec) * 1e-9
        if self.gyro_t is not None and 0.0 < (t - self.gyro_t) < 0.2:
            self.gyro_int += float(m.angular_velocity.z) * (t - self.gyro_t)
        self.gyro_t = t

    def _on_origin(self, m: PoseStamped) -> None:
        pose = (
            float(m.pose.position.x),
            float(m.pose.position.y),
            yaw_from_quat(m.pose.orientation),
        )
        self.pf.init(pose, (0.03, 0.03, 0.02))
        self.odom_ref, self.odom, self.gyro_int, self.pose = None, None, 0.0, pose
        self.get_logger().info(f'Re-initialised at {self.map_frame} pose {[round(v, 3) for v in pose]}')

    def _on_scan(self, m: LaserScan) -> None:
        if self.odom is None or self.odom_ref is None:
            return
        # motion since the last step: translation from wheels (body frame), rotation from gyro
        d = relative(self.odom_ref, self.odom)
        dth = self.gyro_int if (abs(self.gyro_int) > 0.0 or self.gyro_t is not None) else d[2]
        self.pf.predict(d[0], d[1], dth)
        self.odom_ref, self.gyro_int = self.odom, 0.0
        n = len(m.ranges)
        angles = m.angle_min + m.angle_increment * np.arange(n)
        self.pf.update(np.asarray(m.ranges, dtype=float), angles)
        self.pose, _ = self.pf.estimate()

    # ------------------------------------------------------------------ outputs
    def _publish(self) -> None:
        pose, (sx, sy, sth) = self.pf.estimate()
        self.pose = pose
        stamp = self.get_clock().now().to_msg()

        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = self.map_frame
        m.pose.pose.position.x = float(pose[0])
        m.pose.pose.position.y = float(pose[1])
        m.pose.pose.position.z = float(self.floor_z)
        m.pose.pose.orientation.z = math.sin(pose[2] / 2.0)
        m.pose.pose.orientation.w = math.cos(pose[2] / 2.0)
        m.pose.covariance[0] = sx * sx
        m.pose.covariance[7] = sy * sy
        m.pose.covariance[35] = sth * sth
        self.pub_pose.publish(m)

        ess_ratio = float(1.0 / np.sum(self.pf.w ** 2) / self.pf.n)
        self.pub_q.publish(
            Float32MultiArray(data=[float(sx), float(sy), float(sth), ess_ratio])
        )

        if self.odom is not None:
            # map -> odom = pose_in_map * inverse(pose_in_odom)
            t_mo = compose(pose, inverse(self.odom))
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.map_frame
            t.child_frame_id = self.odom_frame
            t.transform.translation.x = float(t_mo[0])
            t.transform.translation.y = float(t_mo[1])
            t.transform.rotation.z = math.sin(t_mo[2] / 2.0)
            t.transform.rotation.w = math.cos(t_mo[2] / 2.0)
            self.tf.sendTransform(t)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Localizer()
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
