"""Particle-filter localiser: where is the robot in the FIELD frame?

  sub  /odom                 nav_msgs/Odometry      wheel odometry (odom frame, starts at 0,0,0)
  sub  /imu/data             sensor_msgs/Imu        yaw-rate gyro
  sub  /scan                 sensor_msgs/LaserScan  2-D lidar
  sub  /br/nav/origin        geometry_msgs/PoseStamped   re-initialise: "the robot is exactly here now"
  pub  /br/pose              geometry_msgs/PoseWithCovarianceStamped   estimated pose in the field frame
  pub  TF field -> odom
  pub  /br/pose_quality      std_msgs/Float32MultiArray  [sigma_x, sigma_y, sigma_yaw, effective particles / N]

Works on the robot unchanged: it only needs the topics above and the field map.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32MultiArray
from tf2_ros import TransformBroadcaster

from br_common.params import load_robot
from br_nav.field_model import FieldModel
from br_nav.geometry import inverse, compose, relative, wrap, yaw_from_quat
from br_nav.particle_filter import ParticleFilter


class Localizer(Node):
    def __init__(self):
        super().__init__("localizer")
        cfg = load_robot()
        self.cfg = cfg
        self.field = FieldModel(cfg)
        self.pf = ParticleFilter(self.field, cfg)
        self.sigma0 = tuple(cfg["nav"]["start_sigma"])
        self.start = tuple(float(v) for v in cfg["nav"]["start_pose"])
        self.pf.init(self.start, self.sigma0)
        self.odom = None            # latest odom pose
        self.odom_ref = None        # odom pose at the last filter step
        self.gyro_int = 0.0         # integrated gyro since the last step
        self.gyro_t = None
        self.pose = self.start
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_subscription(Imu, "/imu/data", self._on_imu, 50)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 5)
        self.create_subscription(PoseStamped, "/br/nav/origin", self._on_origin, 5)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "/br/pose", 10)
        self.pub_q = self.create_publisher(Float32MultiArray, "/br/pose_quality", 5)
        self.create_timer(0.05, self._publish)
        self.get_logger().info("localizer up: %d particles, start pose %s +- %s"
                               % (self.pf.n, [round(v, 2) for v in self.start], list(self.sigma0)))

    # ------------------------------------------------------------------ inputs
    def _on_odom(self, m):
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_from_quat(m.pose.pose.orientation))
        if self.odom_ref is None:
            self.odom_ref = self.odom

    def _on_imu(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.gyro_t is not None and 0 < t - self.gyro_t < 0.2:
            self.gyro_int += m.angular_velocity.z * (t - self.gyro_t)
        self.gyro_t = t

    def _on_origin(self, m):
        pose = (m.pose.position.x, m.pose.position.y, yaw_from_quat(m.pose.orientation))
        self.pf.init(pose, (0.03, 0.03, 0.02))
        self.odom_ref, self.odom, self.gyro_int, self.pose = None, None, 0.0, pose
        self.get_logger().info("re-initialised at field pose %s" % [round(v, 3) for v in pose])

    def _on_scan(self, m):
        if self.odom is None or self.odom_ref is None:
            return
        # motion since the last step: translation from the wheels (in the robot frame), rotation from the gyro
        d = relative(self.odom_ref, self.odom)
        dth = self.gyro_int if abs(self.gyro_int) > 0 or self.gyro_t is not None else d[2]
        self.pf.predict(d[0], d[1], dth)
        self.odom_ref, self.gyro_int = self.odom, 0.0
        n = len(m.ranges)
        angles = m.angle_min + m.angle_increment * np.arange(n)
        self.pf.update(np.asarray(m.ranges, dtype=float), angles)
        self.pose, _ = self.pf.estimate()

    # ------------------------------------------------------------------ outputs
    def _publish(self):
        pose, (sx, sy, sth) = self.pf.estimate()
        self.pose = pose
        stamp = self.get_clock().now().to_msg()
        m = PoseWithCovarianceStamped()
        m.header.stamp, m.header.frame_id = stamp, "field"
        m.pose.pose.position.x, m.pose.pose.position.y = float(pose[0]), float(pose[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        m.pose.covariance[0], m.pose.covariance[7], m.pose.covariance[35] = sx * sx, sy * sy, sth * sth
        self.pub_pose.publish(m)
        self.pub_q.publish(Float32MultiArray(data=[float(sx), float(sy), float(sth),
                                                   float(1.0 / np.sum(self.pf.w ** 2) / self.pf.n)]))
        if self.odom is not None:                       # field -> odom  =  pose_in_field * inverse(pose_in_odom)
            t_fo = compose(pose, inverse(self.odom))
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, "field", "odom"
            t.transform.translation.x, t.transform.translation.y = float(t_fo[0]), float(t_fo[1])
            t.transform.rotation.z, t.transform.rotation.w = math.sin(t_fo[2] / 2), math.cos(t_fo[2] / 2)
            self.tf.sendTransform(t)


def main(args=None):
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


if __name__ == "__main__":
    main()
