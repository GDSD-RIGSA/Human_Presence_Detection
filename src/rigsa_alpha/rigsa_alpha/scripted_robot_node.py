"""
Scripted B2 for machines without unitree_mujoco.

Patrols the hallway with a played-back trot gait. With the parameter patrol:=false it stands still
at the sentry post (scenario.SENTRY_POST) instead, e.g. to film the B2 from all sides.
With stop_scan enabled, pauses the gait at each waypoint and shares the patrol
clock with radar_sim.

Publishes the same topics as b2_bridge (so everything downstream is identical):
  /tf  map -> base_footprint -> base_link,  /joint_states,  /operator/status
"""
import json
import math

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Int64MultiArray, String
from tf2_ros import TransformBroadcaster

from rigsa_alpha import scenario
from rigsa_alpha.common import make_tf, spin, yaw_quat
from rigsa_alpha.mujoco_world import JOINTS

RATE_HZ = 30.0
GAIT_HZ = 1.8
BODY_Z = 0.58
STAND_Z = 0.592   # base height that puts the standing B2's feet on the floor
STAND_THIGH, STAND_CALF = 0.67, -1.3


class ScriptedRobot(Node):
    def __init__(self):
        super().__init__('rigsa_scripted_robot')
        self.declare_parameter('patrol', True)
        self.patrol = self.get_parameter('patrol').value
        self.stop_scan = self.declare_parameter('stop_scan', False).value and self.patrol
        self.waypoint_demo = (self.declare_parameter('waypoint_demo', False).value
                              and self.stop_scan)
        self.free_drive = self.declare_parameter('free_drive', False).value and self.stop_scan
        self.tf = TransformBroadcaster(self)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.status_pub = self.create_publisher(String, '/operator/status', 10)
        self.t0 = self.get_clock().now()
        manual = self.declare_parameter('manual_scan', False).value
        if self.free_drive:
            self.manual_route = scenario.FreeDrive(self.t0.nanoseconds)
            self.create_subscription(TwistStamped, '/sim/route/drive', self.drive, 10)
        elif self.waypoint_demo and manual:
            self.manual_route = scenario.ManualWaypointRoute(self.t0.nanoseconds)
        else:
            self.manual_route = None
        if self.manual_route:
            self.scan_window_pub = self.create_publisher(Int64MultiArray,
                                                         '/sim/route/scan_window', 10)
            self.scan_window = None
            self.create_subscription(Time, '/sim/route/request_scan', self.request_scan, 10)
            self.create_subscription(Time, '/sim/route/request_parked_scan',
                                     self.request_parked_scan, 10)
            self.create_subscription(Time, '/sim/route/stop_parked_scan',
                                     self.stop_scan_request, 10)
        self.phase = None
        if self.stop_scan:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.epoch_pub = self.create_publisher(Time, '/sim/patrol_epoch', qos)
            self.epoch_pub.publish(self.t0.to_msg())
            if self.waypoint_demo or self.free_drive:
                topic = '/sim/route/origin' if self.free_drive else '/sim/route/plan'
                self.route_pub = self.create_publisher(Path, topic, qos)
                path = Path()
                path.header.frame_id = 'map'
                path.header.stamp = self.t0.to_msg()
                poses = ((0.0, 0.0, 0.0),) if self.free_drive else scenario.ROUTE_WAYPOINTS
                for x, y, yaw in poses:
                    pose = PoseStamped(header=path.header)
                    pose.pose.position.x, pose.pose.position.y = x, y
                    pose.pose.orientation.z, pose.pose.orientation.w = yaw_quat(yaw)[2:]
                    path.poses.append(pose)
                self.route_pub.publish(path)
        self.create_timer(1.0 / RATE_HZ, self.step)
        mode = ('waypoint route' if self.waypoint_demo
                else ('patrol' if self.patrol else 'standing'))
        if self.free_drive:
            mode = 'free drive'
        self.robot_name = 'scripted B2 (%s)' % mode
        self.create_timer(1.0, self.publish_status)
        self.get_logger().info('Scripted B2: %s' % mode)

    def drive(self, msg):
        stamp = msg.header.stamp
        self.manual_route.drive(stamp.sec * 1_000_000_000 + stamp.nanosec,
                                self.get_clock().now().nanoseconds,
                                msg.twist.linear.x, msg.twist.angular.z)

    def request_scan(self, msg):
        self.start_scan(msg, parked=False)

    def request_parked_scan(self, msg):
        self.start_scan(msg, parked=True)

    def start_scan(self, msg, parked):
        requested_ns = msg.sec * 1_000_000_000 + msg.nanosec
        self.manual_route.request(requested_ns, self.get_clock().now().nanoseconds, parked)

    def stop_scan_request(self, msg):
        requested_ns = msg.sec * 1_000_000_000 + msg.nanosec
        self.manual_route.stop(requested_ns, self.get_clock().now().nanoseconds)

    def publish_scan_window(self):
        route = self.manual_route
        window = (route.scan_ns, route.scan_end_ns)
        if route.scan_ns is not None and window != self.scan_window:
            self.scan_window_pub.publish(Int64MultiArray(data=list(window)))
            self.scan_window = window

    def publish_status(self):
        status = {'robot': self.robot_name}
        if self.manual_route:
            status['manual_scan_phase'] = self.phase
        self.status_pub.publish(String(data=json.dumps(status)))

    def step(self):
        now = self.get_clock().now()
        t = max(0.0, (now - self.t0).nanoseconds * 1e-9)
        if self.stop_scan:
            if self.manual_route:
                (x, y, yaw), phase = self.manual_route.pose(now.nanoseconds)
                self.publish_scan_window()
            else:
                schedule = (scenario.waypoint_pose if self.waypoint_demo
                            else scenario.stop_scan_pose)
                (x, y, yaw), phase = schedule(t)
            if phase != self.phase:
                self.get_logger().info('Stop-and-scan patrol: %s' % phase)
                self.phase = phase
                if self.manual_route:
                    self.publish_status()
        elif self.patrol:
            x, y, yaw = scenario.robot_pose(t)
            phase = 'moving'
        else:
            x, y, yaw = scenario.SENTRY_POST
            phase = 'standing'
        if phase in ('moving', 'turning'):
            gait_phase = 2 * math.pi * GAIT_HZ * t
            z = BODY_Z + 0.012 * math.sin(2 * gait_phase)
            q = []
            for leg in ('FR', 'FL', 'RR', 'RL'):
                # trot: diagonal pairs together
                ph = gait_phase + (0.0 if leg in ('FL', 'RR') else math.pi)
                lift = max(0.0, math.cos(ph))
                q += [0.0, STAND_THIGH + 0.25 * math.sin(ph) - 0.15 * lift,
                      STAND_CALF - 0.35 * lift]
        else:
            z = STAND_Z
            q = [0.0, STAND_THIGH, STAND_CALF] * 4
        now = now.to_msg()
        self.tf.sendTransform([
            make_tf(now, 'map', 'base_footprint', (x, y, 0.0), yaw_quat(yaw)),
            make_tf(now, 'base_footprint', 'base_link', (0.0, 0.0, z)),
        ])
        js = JointState()
        js.header.stamp = now
        js.name, js.position = JOINTS, q
        self.joint_pub.publish(js)


def main():
    rclpy.init()
    spin(ScriptedRobot())


if __name__ == '__main__':
    main()
