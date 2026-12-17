
"""
ROS 2 hardware driver for 5x VL53L1X ToF sensors behind a TCA9548A I2C multiplexer.
Publishes standard sensor_msgs/Range on:
  - /tof/front/range  (frame_id: tof_front_link, TCA9548A CH0)
  - /tof/mid/range    (frame_id: tof_mid_link,   TCA9548A CH1)
  - /tof/rear/range   (frame_id: tof_rear_link,  TCA9548A CH2)
  - /tof/rear_left/range (frame_id: tof_rear_left_link, TCA9648A CH3)
  - /tof/rear_right/range (frame_id: tof_rear_right_link, TCA9648A CH4)
"""

from __future__ import annotations

from adafruit_extended_bus import ExtendedI2C as I2C
import adafruit_tca9548a
import adafruit_vl53l1x

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range


class TofMuxDriverNode(Node):
    def __init__(self) -> None:
        super().__init__('tof_mux_driver')

        # ROS parameters (can be overridden from br_nav_sandbox_params.yaml)
        self.declare_parameter('i2c_bus', 3)          # /dev/i2c-3 (change to 1 if using default Pi I2C)
        self.declare_parameter('mux_address', 0x70)   # TCA9548A default address
        self.declare_parameter('downward_distance_mode', 1)    # 1 = Short (<=1.36m, best ambient immunity), 2 = Long (<=4.0m)
        self.declare_parameter('rear_distance_mode', 2)
        self.declare_parameter('timing_budget_ms', 33)  # Measurement time in ms (20, 33, 50, 100...)
        self.declare_parameter('poll_rate_hz', 30.0)
        self.declare_parameter('front_channel', 0)
        self.declare_parameter('mid_channel', 1)
        self.declare_parameter('rear_channel', 2)
        self.declare_parameter('rear_left_channel',3)
        self.declare_parameter('rear_right_channel', 4)

        bus_num = int(self.get_parameter('i2c_bus').value)
        mux_addr = int(self.get_parameter('mux_address').value)
        down_mode = int(self.get_parameter('downward_distance_mode').value)
        rear_mode= int(self.get_parameter('rear_distance_mode').value)
        timing_ms = int(self.get_parameter('timing_budget_ms').value)
        poll_hz = float(self.get_parameter('poll_rate_hz').value)

        #self._max_range_m = 1.36 if dist_mode == 1 else 4.0
        down_max= 1.36 if down_mode==1 else 4.0
        rear_max= 1.46 if rear_mode==1 else 4.0

        # 1. Open I2C bus and TCA9548A multiplexer
        i2c = I2C(bus_num)
        self.tca = adafruit_tca9548a.TCA9548A(i2c, address=mux_addr)

        # 2. Define (mux_channel, urdf_frame_id, ros_topic) for all 3 sensors
        sensor_specs = [
            (int(self.get_parameter('front_channel').value), 'tof_front_link', '/tof/front/range', down_mode, down_max),
            (int(self.get_parameter('mid_channel').value),   'tof_mid_link',   '/tof/mid/range', down_mode, down_max),
            (int(self.get_parameter('rear_channel').value),  'tof_rear_link',  '/tof/rear/range', down_mode, down_max),
            (int(self.get_parameter('rear_left_channel').value),  'tof_rear_left_link',  '/tof/rear_left/range', rear_mode, rear_max),
            (int(self.get_parameter('rear_right_channel').value),  'tof_rear_right_link',  '/tof/rear_right/range', rear_mode, rear_max),
            
        ]

        # 3. Initialize each VL53L1X in continuous ranging mode & create its ROS publisher
        #    self.sensors stores tuples of: (channel, frame_id, vl53_sensor_obj, ros_publisher)
        self.sensors = []
        for ch, frame_id, topic, mode, max_range_m in sensor_specs:
            try:
                # Passing self.tca[ch] automatically selects channel `ch` on 0x70 before every I2C call
                vl53 = adafruit_vl53l1x.VL53L1X(self.tca[ch])
                vl53.distance_mode = mode
                vl53.timing_budget = timing_ms
                vl53.start_ranging()  # <-- starts continuous ranging mode!

                pub = self.create_publisher(Range, topic, 10)
                self.sensors.append((ch, frame_id, vl53, pub))
                self.get_logger().info(
                    f'Initialized VL53L1X on TCA9548A CH{ch} -> {topic} (frame: {frame_id}), mode:{mode}'
                )
            except Exception as exc:
                self.get_logger().error(
                    f'Failed to init VL53L1X on TCA9548A CH{ch} ({frame_id}): {exc}'
                )

        # 4. Non-blocking timer loop to poll all 3 sensors
        self.timer = self.create_timer(1.0 / max(1.0, poll_hz), self._poll_sensors)

    def _poll_sensors(self) -> None:
        now = self.get_clock().now().to_msg()
        for ch, frame_id, vl53, pub, max_range_m in self.sensors:
            try:
                if not vl53.data_ready:
                    continue

                # IMPORTANT: adafruit_vl53l1x returns distance in CENTIMETERS (or None if out of range)
                dist_cm = vl53.distance
                vl53.clear_interrupt()  # Must call this so the sensor starts the next reading!

                msg = Range()
                msg.header.stamp = now
                msg.header.frame_id = frame_id
                msg.radiation_type = Range.INFRARED
                msg.field_of_view = 0.47   # ~27 deg VL53L1X FoV
                msg.min_range = 0.04
                msg.max_range = self.max_range_m
                msg.range = float('inf') if dist_cm is None else float(dist_cm) * 0.01  # cm -> meters

                pub.publish(msg)
            except Exception as exc:
                self.get_logger().warning(f'Read error on CH{ch} ({frame_id}): {exc}')

    def destroy_node(self) -> None:
        for _, _, vl53, _, _ in self.sensors:
            try:
                vl53.stop_ranging()
            except Exception:
                pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TofMuxDriverNode()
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
