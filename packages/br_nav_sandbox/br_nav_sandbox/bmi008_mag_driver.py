#!/usr/bin/env python3
"""
ROS 2 Hardware Driver for Bosch BMI088 (6-DOF IMU) + MEMSIC MMC5983MA (Magnetometer)
for ABU Robocon 2027 Builder Robot (BR).

Publishes:
  - /imu/data (sensor_msgs/Imu, frame_id: imu_link)
      * Bias-calibrated 3-axis angular velocity (rad/s) & linear acceleration (m/s^2)
      * Complementary-filtered roll, pitch, and yaw orientation quaternion
      * Magnetometer yaw fusion is gated behind `use_mag` (default: False) so indoor
        competition arena steel/rebar never corrupts heading unless calibrated & enabled.
  - /imu/mag  (sensor_msgs/MagneticField, frame_id: mag_link)
      * 3-axis magnetic flux density in Tesla (when MMC5983MA is present on I2C).
"""

from __future__ import annotations

import math
import struct
import time
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, MagneticField

try:
    from smbus2 import SMBus  # type: ignore[import-not-found]
except ImportError:
    try:
        from smbus import SMBus  # type: ignore[import-not-found]
    except ImportError:
        SMBus = None


STANDARD_GRAVITY = 9.80665
DEG_TO_RAD = math.pi / 180.0

# Bosch BMI088 Accelerometer registers (I2C addr: 0x18 if SDO1=GND, 0x19 if SDO1=VDD)
BMI088_ACC_REG_CHIP_ID = 0x00     # Expected: 0x1E
BMI088_ACC_REG_X_LSB = 0x12       # 6 bytes little-endian: ax, ay, az
BMI088_ACC_REG_CONF = 0x40        # 0xA8 -> normal OSR2, 100 Hz ODR
BMI088_ACC_REG_RANGE = 0x41       # 0=+-3g, 1=+-6g, 2=+-12g, 3=+-24g
BMI088_ACC_REG_PWR_CONF = 0x7C    # 0x00 -> Active mode
BMI088_ACC_REG_PWR_CTRL = 0x7D    # 0x04 -> Accelerometer ON

# Bosch BMI088 Gyroscope registers (I2C addr: 0x68 if SDO2=GND, 0x69 if SDO2=VDD)
BMI088_GYRO_REG_CHIP_ID = 0x00    # Expected: 0x0F
BMI088_GYRO_REG_X_LSB = 0x02      # 6 bytes little-endian: gx, gy, gz
BMI088_GYRO_REG_RANGE = 0x0F      # 0=2000, 1=1000, 2=500, 3=250, 4=125 deg/s
BMI088_GYRO_REG_BW = 0x10         # 0x07 -> 100 Hz ODR / 32 Hz BW
BMI088_GYRO_REG_LPM1 = 0x11       # 0x00 -> Normal mode

BMI088_GYRO_RANGE_DPS = {
    0: 2000.0,
    1: 1000.0,
    2: 500.0,
    3: 250.0,
    4: 125.0,
}

# MEMSIC MMC5983MA Magnetometer registers (fixed I2C addr: 0x30)
MMC5983_REG_XOUT0 = 0x00          # 7 bytes: X0, X1, Y0, Y1, Z0, Z1, XYZ2 (18-bit unsigned)
MMC5983_REG_CTRL0 = 0x09          # 0x01=TM_M, 0x08=SET, 0x10=RESET
MMC5983_REG_CTRL1 = 0x0A          # 0x00=100 Hz (8 ms), 0x01=200 Hz, 0x02=400 Hz
MMC5983_REG_CTRL2 = 0x0B          # 0x0C -> Continuous mode enabled (100 Hz)
MMC5983_REG_PRODUCT_ID = 0x2F     # Expected: 0x30
MMC5983_MIDPOINT = 131072.0       # 2^17
MMC5983_COUNTS_PER_GAUSS = 16384.0


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class Bmi088MagDriverNode(Node):
    """Hardware I2C driver for Bosch BMI088 IMU + MEMSIC MMC5983MA Magnetometer."""

    def __init__(self) -> None:
        super().__init__('bmi088_mag_driver')

        self.declare_parameter('i2c_bus', 1)
        self.declare_parameter('bmi088_accel_addr', 0x18)   # 24 (0x18) or 25 (0x19)
        self.declare_parameter('bmi088_gyro_addr', 0x68)    # 104 (0x68) or 105 (0x69)
        self.declare_parameter('mmc5983_addr', 0x30)        # 48 (0x30)
        self.declare_parameter('accel_range_code', 1)       # 1 -> +-6g
        self.declare_parameter('gyro_range_code', 2)        # 2 -> +-500 deg/s
        self.declare_parameter('sample_rate_hz', 100.0)
        self.declare_parameter('imu_frame', 'imu_link')
        self.declare_parameter('mag_frame', 'mag_link')
        self.declare_parameter('imu_topic', '/imu/data')
        self.declare_parameter('mag_topic', '/imu/mag')

        # Calibration & fusion controls
        self.declare_parameter('calibrate_on_startup', True)
        self.declare_parameter('calibration_samples', 100)
        self.declare_parameter('complementary_alpha', 0.98)
        self.declare_parameter('use_mag', False)            # Keep False near arena steel unless calibrated!
        self.declare_parameter('mag_alpha', 0.02)
        self.declare_parameter('mag_hard_iron_offset_t', [0.0, 0.0, 0.0])

        if SMBus is None:
            raise RuntimeError('Install smbus2 (`pip install smbus2`) to run bmi088_mag_driver.')

        self._bus_num = int(self.get_parameter('i2c_bus').value)
        self._acc_addr = int(self.get_parameter('bmi088_accel_addr').value)
        self._gyr_addr = int(self.get_parameter('bmi088_gyro_addr').value)
        self._mag_addr = int(self.get_parameter('mmc5983_addr').value)
        self._acc_range_code = int(self.get_parameter('accel_range_code').value)
        self._gyr_range_code = int(self.get_parameter('gyro_range_code').value)

        self._acc_scale_mps2 = (
            (1.5 * float(1 << (self._acc_range_code + 1))) / 32768.0
        ) * STANDARD_GRAVITY
        gyr_dps = BMI088_GYRO_RANGE_DPS.get(self._gyr_range_code, 500.0)
        self._gyr_scale_rads = (gyr_dps / 32767.0) * DEG_TO_RAD

        self._bus = SMBus(self._bus_num)
        self._mag_available = False
        self._init_bmi088()
        self._init_mmc5983()

        # Startup gyro bias calibration state
        cal_on = bool(self.get_parameter('calibrate_on_startup').value)
        self._cal_target = int(self.get_parameter('calibration_samples').value) if cal_on else 0
        self._cal_buf: List[Tuple[float, float, float]] = []
        self._gyro_bias = (0.0, 0.0, 0.0)
        self._calibrated = (self._cal_target == 0)

        # Attitude state
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._last_t: Optional[float] = None

        self.imu_pub = self.create_publisher(Imu, str(self.get_parameter('imu_topic').value), 50)
        self.mag_pub = self.create_publisher(
            MagneticField, str(self.get_parameter('mag_topic').value), 20
        )

        rate_hz = max(10.0, float(self.get_parameter('sample_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate_hz, self._poll_sensors)
        self.get_logger().info(
            f'Bmi088MagDriverNode running on /dev/i2c-{self._bus_num} @ {rate_hz:.1f} Hz '
            f'(mag_available={self._mag_available}, use_mag={self.get_parameter("use_mag").value}).'
        )

    def _init_bmi088(self) -> None:
        acc_id = self._bus.read_byte_data(self._acc_addr, BMI088_ACC_REG_CHIP_ID)
        gyr_id = self._bus.read_byte_data(self._gyr_addr, BMI088_GYRO_REG_CHIP_ID)

        # Wake accelerometer (must write PWR_CONF=0x00 then PWR_CTRL=0x04 and wait >= 50 ms)
        self._bus.write_byte_data(self._acc_addr, BMI088_ACC_REG_PWR_CONF, 0x00)
        time.sleep(0.005)
        self._bus.write_byte_data(self._acc_addr, BMI088_ACC_REG_PWR_CTRL, 0x04)
        time.sleep(0.055)
        self._bus.write_byte_data(self._acc_addr, BMI088_ACC_REG_CONF, 0xA8)
        self._bus.write_byte_data(self._acc_addr, BMI088_ACC_REG_RANGE, self._acc_range_code & 0x03)

        # Configure gyroscope
        self._bus.write_byte_data(self._gyr_addr, BMI088_GYRO_REG_LPM1, 0x00)
        self._bus.write_byte_data(self._gyr_addr, BMI088_GYRO_REG_RANGE, self._gyr_range_code & 0x07)
        self._bus.write_byte_data(self._gyr_addr, BMI088_GYRO_REG_BW, 0x07)

        self.get_logger().info(
            f'BMI088 initialized (acc_id=0x{acc_id:02X}, gyro_id=0x{gyr_id:02X}).'
        )

    def _init_mmc5983(self) -> None:
        try:
            prod_id = self._bus.read_byte_data(self._mag_addr, MMC5983_REG_PRODUCT_ID)
            # Degauss SET pulse, then enable 100 Hz continuous measurement mode
            self._bus.write_byte_data(self._mag_addr, MMC5983_REG_CTRL0, 0x08)
            time.sleep(0.005)
            self._bus.write_byte_data(self._mag_addr, MMC5983_REG_CTRL1, 0x00)
            self._bus.write_byte_data(self._mag_addr, MMC5983_REG_CTRL2, 0x0C)
            self._mag_available = True
            self.get_logger().info(f'MMC5983MA initialized (product_id=0x{prod_id:02X}).')
        except OSError as exc:
            self._mag_available = False
            self.get_logger().warning(
                f'MMC5983MA not detected at 0x{self._mag_addr:02X} ({exc}); continuing with BMI088 only.'
            )

    def _read_bmi088(self) -> Tuple[float, float, float, float, float, float]:
        acc_raw = bytes(self._bus.read_i2c_block_data(self._acc_addr, BMI088_ACC_REG_X_LSB, 6))
        gyr_raw = bytes(self._bus.read_i2c_block_data(self._gyr_addr, BMI088_GYRO_REG_X_LSB, 6))
        rax, ray, raz = struct.unpack('<hhh', acc_raw)
        rgx, rgy, rgz = struct.unpack('<hhh', gyr_raw)
        return (
            rax * self._acc_scale_mps2,
            ray * self._acc_scale_mps2,
            raz * self._acc_scale_mps2,
            rgx * self._gyr_scale_rads,
            rgy * self._gyr_scale_rads,
            rgz * self._gyr_scale_rads,
        )

    def _read_mmc5983_tesla(self) -> Optional[Tuple[float, float, float]]:
        if not self._mag_available:
            return None
        try:
            b = self._bus.read_i2c_block_data(self._mag_addr, MMC5983_REG_XOUT0, 7)
            xr = (b[0] << 10) | (b[1] << 2) | ((b[6] >> 6) & 0x03)
            yr = (b[2] << 10) | (b[3] << 2) | ((b[6] >> 4) & 0x03)
            zr = (b[4] << 10) | (b[5] << 2) | ((b[6] >> 2) & 0x03)
            scale = 1e-4 / MMC5983_COUNTS_PER_GAUSS  # counts -> Gauss -> Tesla
            off = [float(v) for v in self.get_parameter('mag_hard_iron_offset_t').value]
            return (
                (xr - MMC5983_MIDPOINT) * scale - off[0],
                (yr - MMC5983_MIDPOINT) * scale - off[1],
                (zr - MMC5983_MIDPOINT) * scale - off[2],
            )
        except OSError:
            return None

    def _poll_sensors(self) -> None:
        try:
            ax, ay, az, gx, gy, gz = self._read_bmi088()
        except OSError as exc:
            self.get_logger().warning(f'BMI088 I2C read failed: {exc}')
            return

        now_msg = self.get_clock().now().to_msg()
        now_s = float(now_msg.sec) + float(now_msg.nanosec) * 1e-9

        if not self._calibrated:
            self._cal_buf.append((gx, gy, gz))
            if len(self._cal_buf) >= self._cal_target:
                n = float(len(self._cal_buf))
                self._gyro_bias = (
                    sum(s[0] for s in self._cal_buf) / n,
                    sum(s[1] for s in self._cal_buf) / n,
                    sum(s[2] for s in self._cal_buf) / n,
                )
                self._calibrated = True
                self._cal_buf.clear()
                self.get_logger().info(
                    f'BMI088 gyro bias calibrated: '
                    f'({self._gyro_bias[0]:.5f}, {self._gyro_bias[1]:.5f}, {self._gyro_bias[2]:.5f}) rad/s'
                )
            return

        gx -= self._gyro_bias[0]
        gy -= self._gyro_bias[1]
        gz -= self._gyro_bias[2]

        mag_t = self._read_mmc5983_tesla()
        if mag_t is not None:
            mag_msg = MagneticField()
            mag_msg.header.stamp = now_msg
            mag_msg.header.frame_id = str(self.get_parameter('mag_frame').value)
            mag_msg.magnetic_field.x = mag_t[0]
            mag_msg.magnetic_field.y = mag_t[1]
            mag_msg.magnetic_field.z = mag_t[2]
            self.mag_pub.publish(mag_msg)

        if self._last_t is not None:
            dt = now_s - self._last_t
            if 0.0 < dt < 0.25:
                alpha = float(self.get_parameter('complementary_alpha').value)
                r_gyro = self._roll + gx * dt
                p_gyro = self._pitch + gy * dt
                self._yaw = wrap_angle(self._yaw + gz * dt)

                amag = math.sqrt(ax * ax + ay * ay + az * az)
                if 0.75 * STANDARD_GRAVITY <= amag <= 1.25 * STANDARD_GRAVITY:
                    r_acc = math.atan2(ay, az)
                    p_acc = math.atan2(-ax, math.sqrt(ay * ay + az * az))
                    self._roll = wrap_angle(alpha * r_gyro + (1.0 - alpha) * r_acc)
                    self._pitch = wrap_angle(alpha * p_gyro + (1.0 - alpha) * p_acc)
                else:
                    self._roll = wrap_angle(r_gyro)
                    self._pitch = wrap_angle(p_gyro)

                # Optional tilt-compensated magnetometer yaw fusion (OFF by default!)
                if bool(self.get_parameter('use_mag').value) and mag_t is not None:
                    mx, my, mz = mag_t
                    cr, sr = math.cos(self._roll), math.sin(self._roll)
                    cp, sp = math.cos(self._pitch), math.sin(self._pitch)
                    xh = mx * cp + my * sr * sp + mz * cr * sp
                    yh = my * cr - mz * sr
                    if math.hypot(xh, yh) > 1e-7:
                        mag_yaw = math.atan2(-yh, xh)
                        err = wrap_angle(mag_yaw - self._yaw)
                        self._yaw = wrap_angle(
                            self._yaw + float(self.get_parameter('mag_alpha').value) * err
                        )
        self._last_t = now_s

        qx, qy, qz, qw = euler_to_quaternion(self._roll, self._pitch, self._yaw)
        imu_msg = Imu()
        imu_msg.header.stamp = now_msg
        imu_msg.header.frame_id = str(self.get_parameter('imu_frame').value)
        imu_msg.orientation.x = qx
        imu_msg.orientation.y = qy
        imu_msg.orientation.z = qz
        imu_msg.orientation.w = qw
        imu_msg.angular_velocity.x = gx
        imu_msg.angular_velocity.y = gy
        imu_msg.angular_velocity.z = gz
        imu_msg.linear_acceleration.x = ax
        imu_msg.linear_acceleration.y = ay
        imu_msg.linear_acceleration.z = az
        self.imu_pub.publish(imu_msg)

    def destroy_node(self) -> bool:
        try:
            if self._bus is not None:
                self._bus.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Bmi088MagDriverNode()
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
