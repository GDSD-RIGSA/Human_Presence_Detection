"""Detection & Alerts container: finds people in the radar point cloud and raises alerts.

Uses only radar data, the map and the robot pose (TF). It works the same on simulated points,
a rosbag recording or the real TI driver (remap its topic to /radar/points).

Subscribes: /radar/points (PointCloud2, any frame with TF to map), /map (OccupancyGrid; not needed
            with wall_mask:=false), /alerts/ack (JSON)
Publishes:  /alerts (JSON, one per newly confirmed person), /tracks (JSON, confirmed tracks at
            radar rate), /tracks/markers (MarkerArray for RViz), /radar/foreground (PointCloud2,
            points left after filtering), /operator/status (JSON, radar degradation and recovery)
"""
import gc
import json
import math
from bisect import bisect_right
from collections import deque
from datetime import datetime, timezone
from struct import unpack_from
from time import monotonic_ns

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TwistStamped
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from b2_radar.b2_live_pose import BASE_VELOCITY_TOPIC
from rigsa_alpha.common import make_cloud, quat_to_yaw, read_cloud_full, spin, transform_matrix
from rigsa_alpha.detection import (
    EPS, GATE, LOST_AFTER, REACQUIRE_M, REACQUIRE_S, BackgroundMask, Detector)

RED = ColorRGBA(r=0.90, g=0.22, b=0.21, a=0.9)
GREY = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.9)
# one colour per person (by alert number), so several people are easy to tell apart in RViz
PERSON_COLOURS = [ColorRGBA(r=r, g=g, b=b, a=0.9) for r, g, b in (
    (0.12, 0.47, 0.90), (0.18, 0.70, 0.30), (0.98, 0.60, 0.00), (0.58, 0.25, 0.80),
    # no red: red = new alert ring
    (0.00, 0.70, 0.75), (0.95, 0.80, 0.10), (0.95, 0.35, 0.65), (0.55, 0.40, 0.25))]
STATE_TEXT = {'new': '', 'ack': ' (ack)', 'false_alarm': ' (false alarm)'}
MAX_TILT_DEG = 30   # frames from a tilted radar (fallen robot) see floor and ceiling, not people
# Declared Detector tuning and baseline for the startup log.
DEFAULT_TUNING = {'gate': GATE, 'lost_after': LOST_AFTER, 'reacquire_s': REACQUIRE_S,
                  'reacquire_m': REACQUIRE_M, 'eps': EPS, 'max_range': 0.0, 'snr_db': 0.0,
                  'snr_db_per_m': 0.0, 'min_points_per_m': 0.0, 'min_points_r0': 2.0,
                  'doppler_k': 0.0, 'tracker': 'greedy', 'kf_accel': 1.5, 'kf_meas': 0.3,
                  'gate_chi2': 9.21, 'absorb_m': 0.0, 'static_hold_s': 0.0, 'static_speed': 0.6,
                  'static_radius': 1.5, 'new_track_min_points': 0, 'static_doppler': 0.0,
                  'ego_doppler_fit': False, 'b2_velocity': False, 'adaptive_static_doppler': False,
                  'wrap_static_doppler': False, 'track_refresh_doppler': 0.0,
                  'track_refresh_doppler_weak': 0.0,
                  'height_band': True, 'ghost_filter': False, 'ghost_ratio': 1.0,
                  'reacquire_predict_s': 0.0, 'doppler_check_m': 0.0, 'fresh_confirm': False,
                  'doppler_period': 0.0,
                  'frame_doppler_comp': False, 'doppler_assoc_weight': 0.0,
                  'kf_doppler_update': 0.0, 'report_doppler_sigma': 0.0,
                  'clutter_map_hits': 0.0, 'kf_meas_angle_deg': 0.0, 'ghost_doppler_match': 0.0,
                  'id_merge_m': 0.0, 'id_merge_hits': 3, 'id_merge_strength': 0.0,
                  'ghost_behind_doppler': 0.0, 'id_merge_angle_doppler': 0.0,
                  'kf_max_jump_m': 0.0, 'kf_tentative_jump_m': 0.0, 'clutter_confirm_m': 0.0,
                  'parked_echo_filter': False, 'radial_reacquire': False,
                  'parked_slow_mover': False}
MAX_WAIT_NS = 3_000_000_000  # 3 s to receive the stamped pose before using the latest
TF_RETRY_S = 0.05            # retry even if TF arrives after the last cloud of a scan
MAX_PROCESS_LAG_NS = 1_000_000_000
DRAIN_BUDGET_NS = 100_000_000  # yield to TF and the other callbacks once a radar period is spent
RADAR_QOS_DEPTH = 16         # keep one second of 10 Hz arrivals visible before DDS evicts any
MAX_PENDING_CLOUDS = 32      # retain the full TF wait window at 10 Hz even if TF stops
PROCESSING_DEGRADED = 'Radar degraded: detector processing backlog'
VEL_DT = 0.2                 # s, radar velocity for static_doppler: TF change over this interval
VEL_LOOKBACK = Duration(seconds=VEL_DT)
BASE_VELOCITY_MAX_AGE_NS = 150_000_000  # 3 samples at the field pose relay's default 20 Hz
POSE_OFFSET_DESCRIPTION = 'Pose lookup time shift in seconds (applied live).'


class DetectorNode(Node):
    def __init__(self):
        super().__init__('rigsa_detector')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.tuning = {k: self.declare_parameter(k, v).value for k, v in DEFAULT_TUNING.items()}
        # true (robot:=none): no robot on the stand, so distances and bearings are measured from
        # the radar itself
        self.room = self.declare_parameter('room', False).value
        # false: no point is dropped as a wall of the map (real radar data from another room)
        self.wall_mask = self.declare_parameter('wall_mask', True).value
        # The operator-PC relay stamps live clouds on this machine's clock. Do not
        # measure delivery age from sensor stamps in bag playback or other detector modes.
        self.live_cloud_stamps = self.declare_parameter('live_cloud_stamps', False).value
        self.declare_parameter(
            'pose_offset_s', 0.0, ParameterDescriptor(description=POSE_OFFSET_DESCRIPTION))
        self.add_on_set_parameters_callback(self._validate_pose_offset)
        changed = {k: v for k, v in self.tuning.items() if v != DEFAULT_TUNING.get(k, v)}
        changed = ', '.join('%s=%s' % kv for kv in sorted(changed.items())) or 'defaults'
        self.get_logger().info('Detector parameters: %s' % changed)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.base_velocities = deque(maxlen=256)
        if self.tuning['b2_velocity']:
            self.create_subscription(TwistStamped, BASE_VELOCITY_TOPIC, self.on_base_velocity,
                                     qos_profile_sensor_data)
        self.detector = None
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(PointCloud2, '/radar/points', self._on_radar_cloud,
                                 QoSProfile(depth=RADAR_QOS_DEPTH,
                                            reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(String, '/alerts/ack', self.on_ack, 10)
        self.alert_pub = self.create_publisher(String, '/alerts', 10)
        self.tracks_pub = self.create_publisher(String, '/tracks', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/tracks/markers', 10)
        self.fg_pub = self.create_publisher(PointCloud2, '/radar/foreground', 10)
        self.status_pub = self.create_publisher(String, '/operator/status', 10)
        self.pose_stall_since = None
        self.fallback_clouds = 0
        self.processing_stall_since = None
        self.overload_drops = 0
        self.pending = deque()   # (cloud, arrival, TF deadline), on the monotonic clock
        self.tf_retry = self.create_timer(TF_RETRY_S, self.drain_pending,
                                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.tf_retry.cancel()
        if self.wall_mask:
            self.get_logger().info('Detector waiting for /map and /radar/points')
        else:
            # Nothing to mask, so no map is needed, and without one no point is dropped for
            # lying outside a map's extent. A /map that arrives later replaces this as before.
            self.detector = Detector(None, **self.tuning)
            self.get_logger().info('Detector ready without a map (wall mask off); waiting for '
                                   'radar clouds')

    @staticmethod
    def _validate_pose_offset(parameters):
        for param in parameters:
            if param.name == 'pose_offset_s' and (
                    not isinstance(param.value, float) or not math.isfinite(param.value * 1e9)):
                return SetParametersResult(successful=False,
                                           reason='pose_offset_s must be a finite double')
        return SetParametersResult(successful=True)

    def on_map(self, msg):
        grid = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        if not self.wall_mask:
            grid = np.zeros_like(grid)
        origin = (msg.info.origin.position.x, msg.info.origin.position.y)
        self.detector = Detector(BackgroundMask(grid, msg.info.resolution, origin), **self.tuning)
        self.get_logger().info(
            'Map received (%dx%d), wall mask %s; detector ready'
            % (msg.info.width, msg.info.height, 'on' if self.wall_mask else 'off'))

    def on_base_velocity(self, msg):
        sample = base_velocity_sample(msg)
        if sample is not None and (not self.base_velocities
                                   or sample[0] > self.base_velocities[-1][0]):
            self.base_velocities.append(sample)

    def _on_radar_cloud(self, msg):
        # The single-threaded executor can leave clouds in DDS while an update is running.
        # Humble callbacks do not expose DDS receipt times; the live relay stamps before DDS.
        lag = 0
        if self.live_cloud_stamps:
            stamp = msg.header.stamp
            stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            lag = max(0, self.get_clock().now().nanoseconds - stamp_ns)
        self.on_points(msg, lag)

    def on_points(self, msg, ingress_lag=0):
        """Queue a cloud until both stamped poses are available."""
        if self.detector is None:
            return
        now = monotonic_ns()
        self.pending.append((msg, now - ingress_lag, now + MAX_WAIT_NS))
        if len(self.pending) > MAX_PENDING_CLOUDS:
            self._report_processing_lag(now)
            self._drop_backlogged_cloud()
        if ingress_lag >= MAX_PROCESS_LAG_NS and len(self.pending) == 1:
            # Let the executor deliver a newer sample before the retry if one is waiting.
            # The retry still processes this cloud if it remains the newest one.
            self._report_processing_lag(now)
            self._retry_pending()
            return
        self.drain_pending()

    def _retry_pending(self):
        if self.tf_retry.is_canceled():
            self.tf_retry.reset()

    def _drop_backlogged_cloud(self):
        self.pending.popleft()
        self.overload_drops += 1
        self.get_logger().warn('Dropping old radar clouds to catch up with the live stream',
                               throttle_duration_sec=5.0)

    def _stamped_successor(self, head, offset_ns):
        """Find ready work behind the head; the most recent cloud may still be waiting for TF."""
        for msg, _, _ in reversed(self.pending):
            if msg is head:
                break
            when = cloud_pose_time(msg.header.stamp, offset_ns)
            if (when is not None
                    and self.tf_buffer.can_transform('map', msg.header.frame_id, when)
                    and self.tf_buffer.can_transform('map', 'base_link', when)):
                return msg
        return None

    def drain_pending(self):
        if not self.pending:
            self.tf_retry.cancel()
            return
        offset_ns = round(self.get_parameter('pose_offset_s').value * 1e9)
        started = monotonic_ns()
        ready_through = None
        while self.pending and monotonic_ns() - started < DRAIN_BUDGET_NS:
            msg, arrival, deadline = self.pending[0]
            if msg is ready_through:
                ready_through = None
            when = cloud_pose_time(msg.header.stamp, offset_ns)
            if when is None:
                self.pending.popleft()
                continue
            stamped = False
            try:
                tf_radar, tf_robot = cloud_pose(self.tf_buffer, msg.header.frame_id, when)
            except TransformException as exc:
                now = monotonic_ns()
                if len(self.pending) > 1 and now - arrival >= MAX_PROCESS_LAG_NS:
                    if ready_through is None:
                        ready_through = self._stamped_successor(msg, offset_ns)
                    if ready_through is not None:
                        # A cloud older than the TF history must not stall newer stamped work.
                        self._report_processing_lag(now)
                        self._drop_backlogged_cloud()
                        continue
                if now < deadline:
                    self._retry_pending()
                    return
                try:
                    tf_radar, tf_robot = cloud_pose(self.tf_buffer, msg.header.frame_id, Time())
                except TransformException:
                    self.report_pose_stall(now, paused=True)
                    self.get_logger().warn('Dropping radar cloud without TF: %s' % exc,
                                           throttle_duration_sec=5.0)
                    self.pending.popleft()
                    continue
                self.fallback_clouds += 1
                self.report_pose_stall(now, paused=self.detector.static_doppler > 0)
                self.get_logger().warn('Using latest pose for radar cloud without stamped TF: %s'
                                       % exc, throttle_duration_sec=5.0)
            else:
                stamped = True
                now = monotonic_ns()
                if now - arrival >= MAX_PROCESS_LAG_NS:
                    self._report_processing_lag(now)
                    if len(self.pending) > 1:
                        self._drop_backlogged_cloud()
                        continue
            self.pending.popleft()
            self.process(msg, when, tf_radar, tf_robot, stamped=stamped)
            now = monotonic_ns()
            if stamped:
                if now - arrival >= MAX_PROCESS_LAG_NS:
                    self._report_processing_lag(now)
                elif now - arrival <= MAX_PROCESS_LAG_NS // 2:
                    self._report_processing_recovery(now)
                self._report_pose_recovery(now)
        if self.pending:
            self._retry_pending()
        elif not self.tf_retry.is_canceled():
            self.tf_retry.cancel()

    def _report_processing_lag(self, now):
        if self.processing_stall_since is None:
            self.processing_stall_since = now
            self.get_logger().warn(PROCESSING_DEGRADED)
            if self.pose_stall_since is None:
                self.publish_radar_status(PROCESSING_DEGRADED, degraded=True)

    def _report_processing_recovery(self, now):
        if self.processing_stall_since is None:
            return
        if self.pose_stall_since is None:
            elapsed = (now - self.processing_stall_since) / 1e9
            text = (f'Radar recovered: detector caught up after {elapsed:.1f} s '
                    f'({self.overload_drops} stale clouds discarded)')
            self.publish_radar_status(text, degraded=False)
        self.processing_stall_since = None
        self.overload_drops = 0

    def _report_pose_recovery(self, now):
        if self.pose_stall_since is None:
            return
        if self.processing_stall_since is None:
            elapsed = (now - self.pose_stall_since) / 1e9
            text = (f'Radar recovered: stamped poses restored after {elapsed:.1f} s '
                    f'({self.fallback_clouds} fallback clouds)')
            self.publish_radar_status(text, degraded=False)
        else:
            self.publish_radar_status(PROCESSING_DEGRADED, degraded=True)
        self.pose_stall_since = None
        self.fallback_clouds = 0

    def report_pose_stall(self, now, paused):
        if self.pose_stall_since is not None:
            return
        self.pose_stall_since = now
        text = 'Radar degraded: no stamped B2 pose'
        if paused:
            text += ', detection paused'
        self.publish_radar_status(text, degraded=True)

    def publish_radar_status(self, text, degraded):
        status = dict(radar_status=text, radar_degraded=degraded)
        self.status_pub.publish(String(data=json.dumps(status)))

    def process(self, msg, when, tf_radar, tf_robot, *, stamped=True):
        pts, T = cloud_in_map(msg, tf_radar)
        if pts is None:
            self.get_logger().warn('Radar tilted more than %d deg (has the B2 fallen?); '
                                   'ignoring its points' % MAX_TILT_DEG,
                                   throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp
        t = (stamp.sec * 10**9 + stamp.nanosec) * 1e-9
        sensor_xy = T[:2, 3]
        sensor_vel = None
        if stamped and self.detector.needs_sensor_velocity:
            _, sensor_vel = cloud_radar_velocities(
                self.tf_buffer, msg, when, samples=self.base_velocities,
                sensor_xy=sensor_xy, robot=tf_robot.translation)
        new = self.detector.update(pts, t, sensor_xy=sensor_xy, sensor_vel=sensor_vel,
                                   clutter_removed=cloud_clutter_removal(msg) == 1.0)

        robot = (tf_robot.translation.x, tf_robot.translation.y, quat_to_yaw(tf_robot.rotation))
        if self.room:
            robot = (float(T[0, 3]), float(T[1, 3]), robot[2])
        for tr in new:
            self.raise_alert(tr, robot, msg.header.stamp)
        self.publish_tracks(robot, msg.header)
        fg = self.detector.frames[-1].points
        self.fg_pub.publish(make_cloud(fg, msg.header.stamp, frame='map'))

    def relative(self, tr, robot):
        return relative_to(tr.pos, robot)

    def raise_alert(self, tr, robot, stamp):
        dist, bearing = self.relative(tr, robot)
        side = 'left' if bearing >= 0 else 'right'
        when = datetime.fromtimestamp(Time.from_msg(stamp).nanoseconds * 1e-9,
                                      tz=timezone.utc).astimezone()
        msg = dict(event=tr.event, track=tr.id, distance=round(dist, 2),
                   bearing_deg=round(bearing, 1),
                   direction='%d° %s' % (abs(round(bearing)), side), x=round(float(tr.pos[0]), 2),
                   y=round(float(tr.pos[1]), 2), n_points=int(tr.n_points),
                   robot_x=round(robot[0], 2), robot_y=round(robot[1], 2),
                   robot_yaw=round(robot[2], 3),
                   # where the person walked before the alert, for the stored ghost trail
                   trail=[[round(float(x), 2), round(float(y), 2)] for x, y in tr.trail],
                   age_s=round(max(tr.last - tr.first, 0.0), 2),
                   time=when.strftime('%H:%M:%S'), stamp=when.isoformat(), source='radar')
        self.alert_pub.publish(String(data=json.dumps(msg)))
        self.get_logger().info('ALERT %d: person %s at %.1f m, %s (%d radar points)'
                               % (tr.event, tr.id, dist, msg['direction'], tr.n_points))

    def on_ack(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        if self.detector is not None and d.get('action') in ('ack', 'false_alarm'):
            self.detector.set_state(d.get('event'), d['action'])

    def publish_tracks(self, robot, header):
        tracks = []
        confirmed = self.detector.confirmed_tracks()
        for tr in confirmed:
            dist, bearing = self.relative(tr, robot)
            tracks.append(dict(track=tr.id, event=tr.event, x=round(float(tr.pos[0]), 2),
                               y=round(float(tr.pos[1]), 2), distance=round(dist, 2),
                               state=tr.state, bearing_deg=round(bearing, 1),
                               last_seen=tr.last_fresh, motion=tr.life))
        stamp = Time.from_msg(header.stamp).nanoseconds * 1e-9
        self.tracks_pub.publish(String(data=json.dumps(dict(stamp=stamp, tracks=tracks))))
        self.marker_pub.publish(self.markers(robot, confirmed))

    def marker(self, ns, mid, mtype):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def markers(self, robot, confirmed):
        visible = (set(confirmed) if self.detector.id_merge_m > 0
                   or self.detector.id_merge_angle_doppler > 0 else None)
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        k = 0
        for tr in self.detector.tracks:
            if tr.confirmed and visible is not None and tr not in visible:
                continue
            x, y = float(tr.pos[0]), float(tr.pos[1])
            if not tr.confirmed:   # candidate: small grey dot
                dot = self.marker('candidates', k, Marker.SPHERE)
                dot.scale.x = dot.scale.y = dot.scale.z = 0.3
                dot.pose.position.x, dot.pose.position.y, dot.pose.position.z = x, y, 0.15
                dot.color = ColorRGBA(r=0.8, g=0.8, b=0.8, a=0.5)
                arr.markers.append(dot)
                k += 1
                continue
            if tr.state == 'false_alarm':
                col = GREY
            else:
                col = PERSON_COLOURS[(tr.event - 1) % len(PERSON_COLOURS)]
            body = self.marker('people', k, Marker.CYLINDER)
            body.scale.x = body.scale.y = 0.6
            body.scale.z = 1.7
            body.pose.position.x, body.pose.position.y, body.pose.position.z = x, y, 0.85
            body.color = col
            label = self.marker('people', k + 1, Marker.TEXT_VIEW_FACING)
            label.text = '%s  %.1f m%s%s' % (tr.id, math.hypot(x - robot[0], y - robot[1]),
                                             ' (still)' if tr.life == 'static' else '',
                                             STATE_TEXT.get(tr.state, ''))
            label.scale.z = 0.55
            label.color = ColorRGBA(r=col.r * 0.7, g=col.g * 0.7, b=col.b * 0.7, a=1.0)
            pos = label.pose.position
            pos.x, pos.y, pos.z = x + 1.2, y + 0.6, 2.0
            trail = self.marker('people', k + 2, Marker.LINE_STRIP)
            trail.scale.x, trail.color = 0.08, col
            trail.points = [Point(x=float(px), y=float(py), z=0.05)
                            for px, py in tr.trail + [(x, y)]]
            arr.markers += [body, label, trail]
            if tr.state == 'new':
                ring = self.marker('people', k + 3, Marker.LINE_STRIP)
                ring.scale.x, ring.color = 0.1, RED
                ring.points = [Point(x=x + 0.9 * math.cos(a / 20 * 2 * math.pi),
                                     y=y + 0.9 * math.sin(a / 20 * 2 * math.pi),
                                     z=0.05) for a in range(21)]
                alert = self.marker('people', k + 4, Marker.TEXT_VIEW_FACING)
                alert.text, alert.scale.z = 'PERSON DETECTED', 0.7
                alert.color = ColorRGBA(r=1.0, g=0.3, b=0.3, a=1.0)
                pos = alert.pose.position
                pos.x, pos.y, pos.z = x, y - 1.3, 2.0
                arr.markers += [ring, alert]
            k += 10
        return arr


def cloud_pose_time(stamp, offset_ns):
    """TF lookup time, or None if the shifted stamp cannot name a stamped pose."""
    ns = stamp.sec * 10**9 + stamp.nanosec + offset_ns
    # rclpy rejects negative times and TF reserves zero for a latest-pose request.
    return Time(nanoseconds=ns, clock_type=ClockType.ROS_TIME) if ns > 0 else None


def cloud_pose(buffer, frame, when):
    """Radar and robot transforms in map at the same time, or a TF error."""
    return (buffer.lookup_transform('map', frame, when).transform,
            buffer.lookup_transform('map', 'base_link', when).transform)


def cloud_in_map(msg, transform):
    """
    Points of a radar cloud in the map frame with intensity and, when measured, velocity, and the
    4x4 radar pose. Points are None when the radar's up axis is far from vertical (fallen B2).
    Up or down both count as level: the real B2's board is mounted upside down (roll 180 deg;
    the scene turned with the B2 instead of against it), which is just as level.
    """
    T = transform_matrix(transform)
    if abs(T[2, 2]) < math.cos(math.radians(MAX_TILT_DEG)):
        return None, T
    pts = read_cloud_full(msg)   # radial velocity does not change with the frame
    if len(pts):
        pts[:, :3] = pts[:, :3] @ T[:3, :3].T + T[:3, 3]
    return (pts if _cloud_has_velocity(msg) else pts[:, :4]), T


def cloud_clutter_removal(msg):
    """Read the hardware mode repeated on every point; None means no readable tag."""
    if msg.width * msg.height == 0:
        return None
    for field in msg.fields:
        if (field.name == 'clutter_removal' and field.datatype == PointField.FLOAT32
                and field.count == 1 and field.offset + 4 <= min(msg.point_step, len(msg.data))):
            tag, = unpack_from('>f' if msg.is_bigendian else '<f', msg.data, field.offset)
            return tag if tag in (0.0, 0.5, 1.0) else None
    return None


def _cloud_has_velocity(msg):
    return any(field.name == 'velocity' for field in msg.fields)


def base_velocity_sample(msg):
    """Validate a map-frame base TwistStamped and unpack a time-searchable sample."""
    if msg.header.frame_id != 'map':
        return None
    stamp = msg.header.stamp
    linear, angular = msg.twist.linear, msg.twist.angular
    if all(map(math.isfinite, (linear.x, linear.y, angular.z))):
        return stamp.sec * 10**9 + stamp.nanosec, linear.x, linear.y, angular.z
    return None


def cloud_radar_velocities(buffer, msg, when, *, samples=(), sensor_xy=None, robot=None,
                           need_tf=False):
    """Return (TF estimate if needed, SportModeState estimate with TF fallback).

    Motion samples use the same receive-clock stamps as the pose; select a fresh causal
    sample at the pose lookup time. World-frame base velocity needs no heading rotation.
    The antenna, unlike the base origin, also moves by yaw rate cross the mount offset.
    """
    if not _cloud_has_velocity(msg):
        return None, None
    reported = None
    if samples:
        stamp_ns = when.nanoseconds
        end = bisect_right(samples, (stamp_ns, math.inf))
        if end:
            sample_ns, vx, vy, yaw_rate = samples[end - 1]
            if stamp_ns - sample_ns <= BASE_VELOCITY_MAX_AGE_NS:
                dx, dy = sensor_xy[0] - robot.x, sensor_xy[1] - robot.y
                reported = (vx - yaw_rate * dy, vy + yaw_rate * dx)
    tf = radar_velocity(buffer, msg.header.frame_id, when) if need_tf or reported is None else None
    return tf, reported if reported is not None else tf


def radar_velocity(buffer, frame, when):
    """Radar velocity (vx, vy) in the map frame at when (rclpy Time), from TF; None if unknown."""
    if when.nanoseconds <= VEL_LOOKBACK.nanoseconds:
        return None   # both lookups must be explicit, not the TF latest-pose sentinel
    try:
        a = buffer.lookup_transform('map', frame, when - VEL_LOOKBACK)
        b = buffer.lookup_transform('map', frame, when)
    except TransformException:
        return None
    a, b = a.transform.translation, b.transform.translation
    return np.array([b.x - a.x, b.y - a.y]) / VEL_DT


def relative_to(pos, robot):
    """Distance and bearing (deg, left positive) of a map position from robot (x, y, yaw)."""
    dx, dy = pos[0] - robot[0], pos[1] - robot[1]
    bearing = math.degrees(math.atan2(dy, dx) - robot[2])
    bearing = (bearing + 180.0) % 360.0 - 180.0
    return math.hypot(dx, dy), bearing


def main():
    rclpy.init()
    node = DetectorNode()
    # Long-lived start-up objects (ROS, numpy, scipy, the map) leave the collector's scans: full
    # collections over them took 55-62 ms of a 100 ms radar frame in benchmarks.
    gc.collect()
    gc.freeze()
    spin(node)


if __name__ == '__main__':
    main()
