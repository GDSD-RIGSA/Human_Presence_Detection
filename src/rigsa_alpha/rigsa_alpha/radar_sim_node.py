"""Radar simulator: the mmWave radar on the B2, plus the people walking in the building.

Neither unitree_mujoco nor Gazebo can simulate an mmWave radar or move people around, so this
node keeps its own MuJoCo world (building, people, and a copy of the B2 that follows the real
simulation) and casts the radar's rays in it. It works with any robot source that publishes TF
and /joint_states (b2_bridge, scripted_robot).

Subscribes: /tf (map -> radar_link, map -> base_link), /joint_states
Publishes:  /radar/points        sensor_msgs/PointCloud2 in radar_link: x, y, z,
                                 intensity (SNR dB), velocity
            /sim/people          std_msgs/String (JSON): true positions + visible flag
                                 (for the evaluator only)
            /sim/people_markers  visualization_msgs/MarkerArray: true positions, drawn faintly in
                                 RViz
Parameters: gui (own MuJoCo window with building, people and B2, default false), b2_xml
            (Unitree's b2.xml for the full B2 meshes in that window), seed.
"""
import contextlib
import json
import math
import time

import mujoco
import numpy as np
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import ColorRGBA, Int64MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rigsa_alpha import scenario
from rigsa_alpha.common import DEFAULT_RADAR_MOUNT, RADAR_FRAME, make_cloud, spin, transform_matrix
from rigsa_alpha.floor import FURNITURE, WALLS
from rigsa_alpha.mujoco_world import RADAR_HALF_AZ, RADAR_HZ, RADAR_RANGE, World


class RadarSim(Node):
    def __init__(self):
        super().__init__('rigsa_radar_sim')
        self.declare_parameter('gui', False)
        self.declare_parameter('b2_xml', '')
        self.declare_parameter('seed', -1)
        mount = tuple(self.declare_parameter('radar_mount', list(DEFAULT_RADAR_MOUNT)).value)
        self.stop_scan = self.declare_parameter('stop_scan', False).value
        self.waypoint_demo = (self.declare_parameter('waypoint_demo', False).value
                              and self.stop_scan)
        self.free_drive = self.declare_parameter('free_drive', False).value and self.stop_scan
        manual = self.declare_parameter('manual_scan', False).value
        self.manual_scan = self.free_drive or (manual and self.waypoint_demo)
        self.manual_window = None
        if self.manual_scan:
            self.create_subscription(Int64MultiArray, '/sim/route/scan_window',
                                     self.on_manual_scan_window, 10)
        self.patrol_epoch = None
        if self.stop_scan:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(TimeMsg, '/sim/patrol_epoch', self.on_patrol_epoch, qos)
            if self.waypoint_demo or self.free_drive:
                self.scans_pub = self.create_publisher(Path, '/sim/route/scans', qos)
                self.scan_stops = Path()
                self.scan_stops.header.frame_id = 'map'
                self.last_recorded_window = None
        seed = self.get_parameter('seed').value
        b2_xml = self.get_parameter('b2_xml').value or None
        walls, furniture = ((), ()) if self.waypoint_demo else (WALLS, FURNITURE)
        n_people = len(scenario.ROUTE_PEOPLE if self.waypoint_demo else scenario.PEOPLE)
        if self.free_drive:
            walls, furniture = scenario.ARENA_WALLS, ()
            n_people = len(scenario.ARENA_PEOPLE)
        self.world = World(walls, furniture, n_people, b2_xml=b2_xml,
                           seed=None if seed < 0 else seed, radar_mount=mount)
        if b2_xml and not self.world.full_b2:
            self.get_logger().warn('b2_xml %s not found; showing a simplified B2' % b2_xml)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.joints = {}
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.points_pub = self.create_publisher(PointCloud2, '/radar/points', 10)
        self.truth_pub = self.create_publisher(String, '/sim/people', 10)
        self.truth_markers = self.create_publisher(MarkerArray, '/sim/people_markers', 10)
        self.viewer = None
        if self.get_parameter('gui').value:
            self.open_viewer()
        self.t0 = time.monotonic()
        self.prev = None
        self.last_origin = None
        self.warned = False
        self.create_timer(1.0 / RADAR_HZ, self.step)
        self.get_logger().info('Radar simulator running: %d people, radar %.0f Hz, %.0f m, '
                               '+-%.0f deg'
                               % (n_people, RADAR_HZ, RADAR_RANGE, RADAR_HALF_AZ))

    def open_viewer(self):
        try:
            import mujoco
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.world.model, self.world.data,
                                                       show_left_ui=False, show_right_ui=False)
            # camera follows the B2 from behind and above; drag with the mouse to change
            with self.viewer.lock():
                cam = self.viewer.cam
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = self.world.b2_body
                cam.distance, cam.elevation, cam.azimuth = 11.0, -50.0, 20.0
        except Exception as e:   # no display, missing GLFW, ...
            self.get_logger().warn('MuJoCo viewer not available (%s)' % e)
            self.viewer = None

    def on_joints(self, msg):
        self.joints = dict(zip(msg.name, msg.position))

    def on_patrol_epoch(self, msg):
        self.patrol_epoch = Time.from_msg(msg).nanoseconds

    def on_manual_scan_window(self, msg):
        if len(msg.data) == 2:
            self.manual_window = msg.data

    def scan_allowed(self, pose_stamp, now):
        if not self.stop_scan:
            return True
        pose_ns = Time.from_msg(pose_stamp).nanoseconds
        if self.patrol_epoch is None or pose_ns < self.patrol_epoch:
            return False
        # The scripted pose and scan schedule share a clock. Also reject delayed TF so a
        # scan cannot use the previous pause's pose after the patrol has resumed.
        if not 0 <= now.nanoseconds - pose_ns <= 250_000_000:
            return False
        if self.manual_scan:
            if self.manual_window is None:
                return False
            start, end = self.manual_window
            return self.patrol_epoch <= start <= pose_ns <= now.nanoseconds < end
        schedule = scenario.waypoint_pose if self.waypoint_demo else scenario.stop_scan_pose
        return all(schedule((stamp - self.patrol_epoch) * 1e-9)[1] == 'scanning'
                   for stamp in (pose_ns, now.nanoseconds))

    def lookup(self, frame, stamp=False):
        try:
            tf = self.tf_buffer.lookup_transform('map', frame, Time(),
                                                 timeout=Duration(seconds=0.0))
            T = transform_matrix(tf.transform)
            return (T, tf.header.stamp) if stamp else T
        except TransformException as e:
            if not self.warned:
                self.get_logger().warn(
                    'Waiting for the robot pose (TF map -> %s): %s' % (frame, e))
                self.warned = True
            return (None, None) if stamp else None

    def people(self, t, dt):
        people = scenario.ROUTE_PEOPLE if self.waypoint_demo else scenario.people_poses(t)
        if self.free_drive:
            people = scenario.ARENA_PEOPLE
        vel = np.zeros((len(people), 3))
        if self.prev is not None:
            for i, (a, b) in enumerate(zip(people, self.prev)):
                if a is not None and b is not None:
                    vel[i, :2] = [(a[0] - b[0]) / dt, (a[1] - b[1]) / dt]
        self.prev = people
        return people, vel

    def step(self):
        T_base = self.lookup('base_link')
        T_radar, pose_stamp = self.lookup(RADAR_FRAME, stamp=True)
        if T_base is None or T_radar is None:
            return
        t = time.monotonic() - self.t0
        people, vel = self.people(t, 1.0 / RADAR_HZ)
        origin, rot = T_radar[:3, 3], T_radar[:3, :3]
        sensor_vel = np.zeros(3)
        if self.last_origin is not None:
            sensor_vel = (origin - self.last_origin) * RADAR_HZ
        self.last_origin = origin.copy()
        now = self.get_clock().now()
        scanning = self.scan_allowed(pose_stamp, now)
        with self.world_lock():   # the viewer draws from another thread
            self.world.set_people(people, vel)
            self.set_robot(T_base)
            self.world.forward()
            if scanning or self.free_drive:
                points = self.world.radar_scan(origin, rot, sensor_vel)
        # stamped with the time of the robot pose used for the scan, so the detector places the
        # points with exactly that pose (with `now` it would interpolate TF to a slightly
        # different one, which matters when turning)
        if scanning or self.free_drive:
            self.points_pub.publish(make_cloud(points, pose_stamp))
        if scanning and (self.waypoint_demo or self.free_drive):
            self.record_scan_stop(pose_stamp)
        self.publish_truth(people, origin, rot, now, scanning=scanning or self.free_drive)
        self.draw()

    def record_scan_stop(self, stamp):
        """Announce each stationary acquisition site, including scans with no detections."""
        window = self.manual_window[0] if self.manual_scan else None
        if window is not None and window == self.last_recorded_window:
            return
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_link', Time.from_msg(stamp))
        except TransformException:
            return
        p = tf.transform.translation
        stops = self.scan_stops
        if stops.poses and not self.manual_scan:
            prev = stops.poses[-1].pose.position
            if math.hypot(p.x - prev.x, p.y - prev.y) < 0.1:
                return
        pose = PoseStamped(header=tf.header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = p.x, p.y, p.z
        pose.pose.orientation = tf.transform.rotation
        stops.poses.append(pose)
        self.last_recorded_window = window
        stops.header.stamp = stamp
        self.scans_pub.publish(stops)

    def world_lock(self):
        return self.viewer.lock() if self.viewer is not None else contextlib.nullcontext()

    def set_robot(self, T):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3]).reshape(9))
        self.world.set_robot(T[:3, 3], quat, self.joints)

    def draw(self):
        """
        Shows the world just scanned in the viewer window.

        10 Hz; drawing more often slowed the radar on CPU-only machines, because the viewer holds
        the lock while it renders.
        """
        if self.viewer is None:
            return
        if not self.viewer.is_running():
            self.viewer = None
            return
        self.viewer.sync()

    def publish_truth(self, people, origin, rot, now, scanning=True):
        out, arr = [], MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for i, p in enumerate(people):
            if p is None:
                continue
            local = rot.T @ (np.array([p[0], p[1], 1.0]) - origin)
            rng, az = math.hypot(local[0], local[1]), math.degrees(math.atan2(local[1], local[0]))
            visible = (scanning and rng < RADAR_RANGE and abs(az) < RADAR_HALF_AZ
                       and self.world.line_of_sight(origin, (p[0], p[1], 1.0)))
            out.append(dict(person=i, x=round(p[0], 2), y=round(p[1], 2), visible=bool(visible)))
            m = Marker()
            m.header.frame_id = 'map'
            m.ns, m.id, m.type, m.action = 'sim_people', i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = p[0], p[1], 0.85
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.45
            m.scale.z = 1.7
            m.color = ColorRGBA(r=0.3, g=0.5, b=1.0, a=0.25)
            arr.markers.append(m)
        self.truth_pub.publish(String(data=json.dumps(
            dict(stamp=now.nanoseconds * 1e-9, people=out))))
        self.truth_markers.publish(arr)


def main():
    rclpy.init()
    node = RadarSim()

    def close_viewer():
        if node.viewer is not None:
            node.viewer.close()
            time.sleep(0.3)   # let the viewer thread finish before MuJoCo data is freed

    spin(node, close_viewer)
    if node.viewer is not None:
        import os
        os._exit(0)           # skip interpreter teardown: the viewer's GL thread can crash it


if __name__ == '__main__':
    main()
