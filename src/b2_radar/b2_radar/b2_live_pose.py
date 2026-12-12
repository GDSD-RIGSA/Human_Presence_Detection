"""Real B2 pose tap + TF relay: one-way pose pipe between two separately sourced ROS 2 domains.

  python3 -m b2_radar.b2_live_pose tap [--ros-args -p state_topic:=/sportmodestate ...] \
      | python3 -m b2_radar.b2_live_pose relay [--ros-args ...]

Run each side in its own shell environment, so the stock robot DDS domain and the field
telemetry domain never meet in one process:
  tap    (robot environment: unitree_ros2 setup.sh, robot DDS) subscribes ONLY to the Unitree
         sport state (unitree_go/SportModeState, default /sportmodestate, i.e. DDS
         rt/sportmodestate), takes position and the IMU quaternion from that same message, and
         writes one JSON line per accepted sample to stdout (logs go to stderr).
  relay  (field environment: Humble + this workspace, field domain) reads those lines from
         stdin and broadcasts the dynamic TF map -> base_link on /tf, stamped with the receive
         time recorded by the tap. It publishes only when a fresh, newer sample arrives; it never
         re-publishes an old pose. It has no control publisher, service client or motion API.

"map" is the local Unitree odometry frame (origin where the robot's odometry started), not a
surveyed map. The sample is the sport-state `position` (metres) with the IMU quaternion
(w, x, y, z); base_link is the B2 body, so no IMU offset is applied (the simulator's IMU offset
is not evidenced for the real robot).

Tap parameters: state_topic (/sportmodestate), max_rate_hz (50; 0 = every message),
  max_abs_position_m (1000).
Relay parameters: max_age_s (1.0; sample older than this on arrival is dropped; 0 disables),
  max_future_s (0.5).
"""
import json
import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args

FORMAT = 'b2_live_pose/1'
FRAME, CHILD = 'map', 'base_link'
QUAT_NORM_TOL = 0.02          # float32 quaternion from the robot; renormalised before use


def validate(pos, quat, max_abs_position_m):
    """Return (position, unit quaternion w, x, y, z) as float lists, or raise ValueError."""
    pos = [float(v) for v in pos]
    quat = [float(v) for v in quat]
    if len(pos) != 3 or len(quat) != 4:
        raise ValueError('bad position/quaternion length')
    if not all(math.isfinite(v) for v in pos + quat):
        raise ValueError('non-finite position or quaternion')
    if max(abs(v) for v in pos) > max_abs_position_m:
        raise ValueError('position %s exceeds %g m (not metres?)' % (pos, max_abs_position_m))
    norm = math.sqrt(sum(v * v for v in quat))
    if abs(norm - 1.0) > QUAT_NORM_TOL:
        raise ValueError('quaternion norm %.4f is not 1 (unset or not wxyz)' % norm)
    return pos, [v / norm for v in quat]


class Tap(Node):
    def __init__(self):
        super().__init__('b2_pose_tap')
        try:
            # B2 ROS 2 sport state is unitree_go/msg/SportModeState (unitree_ros2); unitree_api
            # only carries Request/Response for the sport client, which this tool never uses
            from unitree_go.msg import SportModeState
        except ImportError:
            raise SystemExit('unitree_go messages not found. Source unitree_ros2 setup.sh for '
                             'the robot network in this shell first.')
        self.declare_parameter('state_topic', '/sportmodestate')
        self.declare_parameter('max_rate_hz', 50.0)
        self.declare_parameter('max_abs_position_m', 1000.0)
        topic = self.get_parameter('state_topic').value
        rate = float(self.get_parameter('max_rate_hz').value)
        self.min_dt_ns = int(1e9 / rate) if rate > 0 else 0
        self.max_pos = float(self.get_parameter('max_abs_position_m').value)
        self.last_ns = 0
        self.seq = 0
        self.rejected = 0
        self.create_subscription(SportModeState, topic, self.on_state, qos_profile_sensor_data)
        self.create_timer(5.0, self.check)
        self.get_logger().info('Tapping %s (SportModeState) -> stdout' % topic)

    def on_state(self, msg):
        recv_ns = time.time_ns()                      # receive time, before any other work
        if recv_ns - self.last_ns < self.min_dt_ns:
            return
        try:
            pos, quat = validate(msg.position, msg.imu_state.quaternion, self.max_pos)
        except ValueError as e:
            self.rejected += 1
            self.get_logger().warn('Rejected sample: %s' % e, throttle_duration_sec=2.0)
            return
        self.last_ns = recv_ns
        self.seq += 1
        line = json.dumps(dict(
            fmt=FORMAT, seq=self.seq, recv_ns=recv_ns,
            robot_stamp=[int(msg.stamp.sec), int(msg.stamp.nanosec)],
            frame=FRAME, child=CHILD, pos_m=pos, quat_wxyz=quat), separators=(',', ':'))
        try:
            sys.stdout.write(line + '\n')
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):
            self.get_logger().error('Relay pipe closed; stopping')
            rclpy.try_shutdown()

    def check(self):
        if self.seq == 0:
            self.get_logger().warn('No valid sport state yet (rejected %d). Is the robot DDS '
                                   'network/interface configured in this shell?' % self.rejected,
                                   throttle_duration_sec=30.0)


class Relay(Node):
    def __init__(self):
        super().__init__('b2_pose_relay')
        from tf2_ros import TransformBroadcaster
        self.declare_parameter('max_age_s', 1.0)
        self.declare_parameter('max_future_s', 0.5)
        # true: publish base_link at z = 0 (flat floor). The B2's odometry z drifts (+0.02 m to
        # -0.31 m seen in one session while standing the same way), which moved every radar point
        # out of the detector's and the obstacle map's height bands.
        self.declare_parameter('zero_z', False)
        self.zero_z = bool(self.get_parameter('zero_z').value)
        self.max_age_ns = int(float(self.get_parameter('max_age_s').value) * 1e9)
        self.max_future_ns = int(float(self.get_parameter('max_future_s').value) * 1e9)
        self.tf = TransformBroadcaster(self)
        self.last_ns = 0
        self.sent = 0

    def relay_line(self, line):
        from b2_radar.common import make_tf
        from builtin_interfaces.msg import Time
        try:
            d = json.loads(line)
            if d['fmt'] != FORMAT or d['frame'] != FRAME or d['child'] != CHILD:
                raise ValueError('unexpected format/frame')
            recv_ns = int(d['recv_ns'])
            pos, (w, x, y, z) = validate(d['pos_m'], d['quat_wxyz'], 1e6)
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn('Dropped bad line: %s' % e, throttle_duration_sec=2.0)
            return
        now = time.time_ns()
        if recv_ns <= self.last_ns:
            return                                   # duplicate or out-of-order: never go back
        if self.max_age_ns and now - recv_ns > self.max_age_ns:
            self.get_logger().warn('Dropped stale pose (%.2f s old)' % ((now - recv_ns) / 1e9),
                                   throttle_duration_sec=2.0)
            return
        if recv_ns - now > self.max_future_ns:
            self.get_logger().warn('Dropped pose stamped in the future (clock mismatch?)',
                                   throttle_duration_sec=2.0)
            return
        self.last_ns = recv_ns
        stamp = Time(sec=recv_ns // 10**9, nanosec=recv_ns % 10**9)
        if self.zero_z:
            pos = [pos[0], pos[1], 0.0]
        self.tf.sendTransform(make_tf(stamp, FRAME, CHILD, pos, (x, y, z, w)))
        self.sent += 1
        if self.sent == 1:
            self.get_logger().info('Relaying map -> base_link')


def main():
    args = remove_ros_args(sys.argv)
    mode = args[1] if len(args) > 1 else ''
    if mode not in ('tap', 'relay') or len(args) != 2:
        raise SystemExit('usage: python3 -m b2_radar.b2_live_pose {tap|relay} '
                         '[--ros-args -p name:=value ...]')
    rclpy.init(args=sys.argv)
    node = Tap() if mode == 'tap' else Relay()
    try:
        if mode == 'tap':
            rclpy.spin(node)
        else:
            for line in sys.stdin:                   # blocks; ends on tap exit (EOF)
                if line.strip() and rclpy.ok():
                    node.relay_line(line)
            node.get_logger().warn('Pose pipe closed; no more TF will be published')
    except KeyboardInterrupt:
        pass
    except Exception:
        # rclpy's own SIGINT/SIGTERM handler shuts the context down; spin() can then fail with
        # "context is not valid". That is a normal stop (e.g. a launcher's kill), not an error.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
