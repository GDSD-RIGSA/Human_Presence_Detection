import json
import math
import signal
import sys
import time
from collections import deque
from datetime import datetime

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TwistStamped
from python_qt_binding.QtCore import Qt, QTimer
from python_qt_binding.QtGui import QBrush, QColor, QFont
from nav_msgs.msg import Path
from python_qt_binding.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFrame,
                                         QHBoxLayout, QHeaderView, QLabel, QPushButton, QTabWidget,
                                         QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rigsa_alpha.common import RADAR_FRAME, quat_to_yaw, read_cloud, transform_matrix
from rigsa_alpha.event_store import DEFAULT_DSN, DEFAULT_SQLITE, EventStore
from rigsa_alpha.obstacle_grid import ObstacleGrid
from rigsa_alpha.radar_plot import STALE_S, RadarPlot, radar_xy
from rigsa_alpha.route_plot import RoutePlot
from rigsa_alpha.track_paths import TrackPaths

STYLE = {
    'new': ('#c62828', 'Person detected'),
    'ack': ('#2e7d32', 'Acknowledged'),
    'false_alarm': ('#616161', 'Marked as false alarm'),
    'none': ('#90a4ae', 'No active alerts'),
}
STATUS_TEXT = {'new': 'NEW', 'ack': 'ACK', 'false_alarm': 'FALSE ALARM'}
STATUS_COLOR = {'new': '#d32f2f', 'ack': '#2e7d32', 'false_alarm': '#757575'}
SCAN_PHASE_TEXT = {
    'moving': 'Moving — scan unavailable',
    'turning': 'Turning — scan unavailable',
    'settling': 'Settling — scan unavailable',
    'ready': 'Stopped and ready to scan',
    'requesting': 'Scan requested',
    'scanning': 'Scanning — robot held stationary',
    'parked_scan': 'Scanning while parked — press Stop scan to continue',
    'stopping_scan': 'Stopping scan — robot held stationary',
    'finished': 'Route complete',
}
LIVE_MAX_AGE_NS = 500_000_000
PARK_SETTLE_NS = 1_000_000_000
LIVE_SCAN_NS = 6_000_000_000


def _outside_park(pose, anchor):
    return (math.dist(pose[:2], anchor[:2]) > 0.05
            or abs(math.remainder(pose[2] - anchor[2], math.tau)) > math.radians(5))


class OperatorPanel(QWidget):
    def __init__(self, node, store, operator, *, real_b2=False, continuous=False, pin_ttl_s=0.0):
        super().__init__()
        # > 0: saved-alert pins older than this many seconds leave the map (the table keeps them;
        # the selected event keeps its pin)
        self.pin_ttl_s = float(pin_ttl_s)
        self.node = node
        self.store = store
        self.operator = operator
        self.real_b2 = real_b2
        # real B2: the detector reads every live cloud itself, so the scan buttons have no use
        self.continuous = real_b2 and continuous
        self.current = None
        self.last_status = 0.0
        self.status = {}
        self.last_log = 0.0
        self.log = {}
        self.tf_buffer = Buffer()
        self.track_sample = None
        self.track_paths = TrackPaths()
        self.last_radar = self.last_tracks = None
        self.ack_pub = node.create_publisher(String, '/alerts/ack', 10)
        node.create_subscription(String, '/alerts', self.on_alert, 10)
        node.create_subscription(String, '/operator/status', self.on_status, 10)
        self.radar_msgs, self.radar_hz, self.radar_t = 0, 0.0, time.monotonic()
        node.create_subscription(PointCloud2, '/radar/live_points' if real_b2 else '/radar/points',
                                 self.on_radar, qos_profile_sensor_data)
        node.create_subscription(String, '/tracks', self.on_tracks, 10)
        node.create_subscription(String, '/event_log/status', self.on_log_status, 10)
        node.create_subscription(String, '/alerts/ack', self.on_ack, 10)
        self.route_epoch = None
        self.scan_path = None
        self.obstacle_grid = ObstacleGrid()
        self.preview_clouds = deque(maxlen=32)
        if real_b2:
            self.scan_cloud_pub = node.create_publisher(PointCloud2, '/radar/points', 10)
            self.live_clouds = deque(maxlen=32)
            self.live_cloud_ns = self.live_pose_ns = 0
            self.park_anchor = self.capture_anchor = None
            self.park_since = self.capture_start = self.capture_end = 0
        else:
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(Path, '/sim/route/plan', self.on_route_plan, latched)
            node.create_subscription(Path, '/sim/route/origin', self.on_free_drive_origin, latched)
            self.drive_pub = node.create_publisher(TwistStamped, '/sim/route/drive', 10)
            self.was_driving = False
            self.last_drive = 0.0
            node.create_subscription(Path, '/sim/route/scans', self.on_route_scans, latched)
            self.scan_request_pub = node.create_publisher(TimeMsg, '/sim/route/request_scan', 10)
            self.parked_scan_pub = node.create_publisher(
                TimeMsg, '/sim/route/request_parked_scan', 10)
            self.stop_scan_pub = node.create_publisher(TimeMsg, '/sim/route/stop_parked_scan', 10)

        self.setWindowTitle('RIGSA Operator – Radar & Alerts')
        self.resize(1100, 700)
        self.setFont(QFont('Sans', 12))
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)
        self.views = QTabWidget()
        root.addWidget(self.views, 3)
        radar_page = QWidget()
        self.views.addTab(radar_page, 'Radar')
        self.route_plot = RoutePlot()
        self.route_plot.live = real_b2
        if real_b2:
            self.route_plot.observed = deque(maxlen=4000)
        scope = QVBoxLayout(radar_page)
        title = QLabel('Radar view · live track positions')
        title.setFont(QFont('Sans', 14, QFont.Bold))
        scope.addWidget(title)
        self.radar_plot = RadarPlot()
        scope.addWidget(self.radar_plot, 1)
        self.raw_returns = QCheckBox('Show raw radar returns')
        self.raw_returns.setChecked(real_b2)
        self.raw_returns.toggled.connect(self.on_raw_toggle)
        scope.addWidget(self.raw_returns)
        legend = QLabel('Gold ring: current alert · Blue: new · Green: acknowledged · '
                        'Gray: false alarm')
        legend.setWordWrap(True)
        scope.addWidget(legend)
        self.route_page = QWidget()
        route_layout = QVBoxLayout(self.route_page)
        route_layout.addWidget(self.route_plot, 1)
        route_legend = QLabel(
            'Cyan: odometry trail · White arrow: B2 · Gold: time-aligned radar returns\n'
            'Coloured dot and line: live person and the path walked · Pink: saved alert'
            if real_b2 else
            'Dashed: planned · Cyan: observed · Gold circle: scan stop\n'
            'White arrow: B2 now · Gold arrow: B2 at selected alert · Pink: estimated person\n'
            'Coloured dot and line: live person and the path walked')
        route_legend.setWordWrap(True)
        self.drive_tools = QWidget()
        drive_bar = QHBoxLayout(self.drive_tools)
        drive_bar.setContentsMargins(0, 0, 0, 0)
        overview = QPushButton('Odometry origin' if real_b2 else 'Arena overview')
        overview.clicked.connect(self.route_plot.overview)
        follow = QPushButton('Follow B2')
        follow.clicked.connect(self.route_plot.recenter)
        controls = QLabel(
            ('Move with the B2 remote only' if real_b2
             else 'Click map, hold WASD or arrows to drive') + ' · Scroll to zoom · Drag to pan')
        controls.setWordWrap(True)
        drive_bar.addWidget(overview)
        drive_bar.addWidget(follow)
        drive_bar.addWidget(controls, 1)
        self.drive_tools.setVisible(real_b2)
        route_layout.addWidget(self.drive_tools)
        route_layout.addWidget(route_legend)
        self.obstacle_status = QLabel()
        self.obstacle_status.setWordWrap(True)
        self.obstacle_status.setVisible(real_b2)
        route_layout.addWidget(self.obstacle_status)
        scan_controls = QHBoxLayout()
        self.scan_button = QPushButton('Scan once (6 s)' if real_b2 else 'Scan once')
        self.parked_button = QPushButton('Scan while parked')
        self.scan_button.setEnabled(False)
        self.scan_button.clicked.connect(self.request_scan)
        self.parked_button.clicked.connect(self.toggle_parked_scan)
        self.scan_status = QLabel()
        self.scan_status.setWordWrap(True)
        if not real_b2:
            for widget in (self.scan_button, self.parked_button, self.scan_status):
                widget.hide()
        elif self.continuous:
            self.scan_button.hide()
            self.parked_button.hide()
        scan_controls.addWidget(self.scan_button)
        scan_controls.addWidget(self.parked_button)
        scan_controls.addWidget(self.scan_status, 1)
        route_layout.addLayout(scan_controls)
        if real_b2:
            self.views.addTab(self.route_page, 'Live B2')
            self.views.setCurrentWidget(self.route_page)
        lay = QVBoxLayout()
        root.addLayout(lay, 2)
        lay.setSpacing(14)

        self.alert = QFrame()
        al = QVBoxLayout(self.alert)
        al.setContentsMargins(20, 16, 20, 16)
        self.alert_title = QLabel()
        self.alert_title.setFont(QFont('Sans', 22, QFont.Bold))
        self.alert_detail = QLabel()
        self.alert_detail.setFont(QFont('Sans', 16))
        self.alert_time = QLabel()
        for w in (self.alert_title, self.alert_detail, self.alert_time):
            w.setStyleSheet('color: white; background: transparent;')
            al.addWidget(w)
        lay.addWidget(self.alert)

        row = QHBoxLayout()
        self.ack_btn = QPushButton('✓  Acknowledge')
        self.fa_btn = QPushButton('✕  False alarm')
        self.ack_btn.setStyleSheet('QPushButton { background: #2a74b3; color: white; '
                                   'font-weight: bold; padding: 14px; '
                                   'font-size: 17px; border-radius: 4px; } '
                                   'QPushButton:disabled { background: #9fb8cf; }')
        self.fa_btn.setStyleSheet('QPushButton { padding: 14px; font-size: 17px; }')
        self.ack_btn.clicked.connect(lambda: self.handle('ack'))
        self.fa_btn.clicked.connect(lambda: self.handle('false_alarm'))
        row.addWidget(self.ack_btn)
        row.addWidget(self.fa_btn)
        lay.addLayout(row)
        self.action_target_label = QLabel()
        self.action_target_label.setWordWrap(True)
        self.action_target_label.setTextFormat(Qt.PlainText)
        lay.addWidget(self.action_target_label)
        self.pending_history_actions = {}

        head = QLabel('Recent events')
        history_header = QHBoxLayout()
        latest = QPushButton('Use latest alert')
        latest.clicked.connect(lambda: self.table.clearSelection())
        head.setFont(QFont('Sans', 14, QFont.Bold))
        history_header.addWidget(head, 1)
        history_header.addWidget(latest)
        lay.addLayout(history_header)
        self.history_rows = ()
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Time', 'Person', 'Distance', 'Status'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.show_event_location)
        lay.addWidget(self.table, 1)
        self.event_location = QLabel('No saved detection location yet')
        self.event_location.setWordWrap(True)
        self.event_location.setTextFormat(Qt.PlainText)
        lay.addWidget(self.event_location)

        self.footer = QLabel()
        self.footer.setWordWrap(True)
        lay.addWidget(self.footer)
        self.db_footer = QLabel()
        self.db_footer.setWordWrap(True)
        lay.addWidget(self.db_footer)
        self.show_alert()
        self.refresh_footer()

    def on_alert(self, msg):
        try:
            a = json.loads(msg.data)
        except ValueError:
            return
        a['status'] = 'new'
        self.current = a
        self.show_alert()
        QApplication.beep()

    def on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
        except ValueError:
            return
        self.last_status = time.monotonic()
        self.refresh_scan_control(self.last_status)

    def refresh_scan_control(self, now):
        if self.real_b2:
            self.refresh_live_controls(self.node.get_clock().now().nanoseconds)
            return
        phase = self.status.get('manual_scan_phase')
        show = phase in SCAN_PHASE_TEXT
        self.scan_button.setVisible(show)
        self.parked_button.setVisible(show)
        self.scan_status.setVisible(show)
        fresh = now - self.last_status < STALE_S
        self.scan_button.setEnabled(fresh and phase == 'ready')
        self.parked_button.setEnabled(fresh and phase in ('ready', 'parked_scan'))
        self.parked_button.setText('Stop scan' if phase == 'parked_scan' else 'Scan while parked')
        if show:
            self.scan_status.setText(SCAN_PHASE_TEXT[phase] if fresh else
                                     'Robot status stale — scan unavailable')

    def request_scan(self):
        if self.real_b2:
            self.start_capture(parked=False)
            return
        self.send_scan_action('ready', self.scan_request_pub)

    def toggle_parked_scan(self):
        if self.real_b2:
            if self.capture_start:
                self.capture_start = 0
                self.refresh_live_controls(self.node.get_clock().now().nanoseconds)
            else:
                self.start_capture(parked=True)
            return
        if self.status.get('manual_scan_phase') == 'parked_scan':
            self.send_scan_action('parked_scan', self.stop_scan_pub)
        else:
            self.send_scan_action('ready', self.parked_scan_pub)

    def send_scan_action(self, required_phase, publisher):
        now = time.monotonic()
        if (self.status.get('manual_scan_phase') != required_phase
                or now - self.last_status >= STALE_S):
            return
        self.status['manual_scan_phase'] = 'requesting'
        self.refresh_scan_control(now)
        publisher.publish(self.node.get_clock().now().to_msg())

    def on_route_plan(self, msg):
        self.open_route(msg, free_drive=False)

    def on_free_drive_origin(self, msg):
        self.open_route(msg, free_drive=True)

    def open_route(self, msg, free_drive):
        epoch = Time.from_msg(msg.header.stamp).nanoseconds
        if msg.header.frame_id != 'map' or not msg.poses or epoch == self.route_epoch:
            return
        self.route_epoch = epoch
        plot = self.route_plot
        plot.plan = self.path_points(msg)
        plot.free_drive = free_drive
        self.obstacle_status.setVisible(free_drive)
        self.obstacle_grid.clear()
        self.preview_clouds.clear()
        plot.obstacles = plot.returns = ()
        self.drive_tools.setVisible(free_drive)
        plot.observed.clear()
        plot.robot = None
        if self.views.indexOf(self.route_page) < 0:
            self.views.addTab(self.route_page, 'Arena map' if free_drive else 'Waypoint map')
            self.views.setCurrentWidget(self.route_page)
            self.layout().setStretch(0, 4)
            self.layout().setStretch(1, 2)
            self.showMaximized()
        if free_drive:
            plot.recenter()
        self.refresh_scan_stops()
        self.show_event_location()

    def drive_tick(self, now):
        plot = self.route_plot
        if not plot.free_drive or now - self.last_drive < 0.05:
            return
        self.last_drive = now
        linear, angular = (plot.drive_axes() if plot.hasFocus() and self.isActiveWindow()
                           and self.views.currentWidget() is self.route_page
                           and now - self.last_status < STALE_S else (0, 0))
        if linear or angular or self.was_driving:
            cmd = TwistStamped()
            cmd.header.stamp = self.node.get_clock().now().to_msg()
            cmd.twist.linear.x, cmd.twist.angular.z = float(linear), float(angular)
            self.drive_pub.publish(cmd)
        self.was_driving = bool(linear or angular)

    @staticmethod
    def path_points(msg):
        return tuple((pose.pose.position.x, pose.pose.position.y) for pose in msg.poses)

    def on_route_scans(self, msg):
        if msg.header.frame_id == 'map':
            self.scan_path = msg
            self.refresh_scan_stops()

    def refresh_scan_stops(self):
        epoch = self.route_epoch
        scans = self.scan_path
        self.route_plot.scans = (() if epoch is None or scans is None else
                                 tuple((p.pose.position.x, p.pose.position.y) for p in scans.poses
                                       if Time.from_msg(p.header.stamp).nanoseconds >= epoch))
        self.route_plot.update()

    def refresh_route_pose(self):
        if self.route_epoch is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_link', Time())
        except TransformException:
            return
        if Time.from_msg(tf.header.stamp).nanoseconds < self.route_epoch:
            return
        p = tf.transform.translation
        plot = self.route_plot
        pose = (p.x, p.y, quat_to_yaw(tf.transform.rotation))
        if pose == plot.robot:
            return
        plot.robot = pose
        if not plot.observed or math.dist(pose[:2], plot.observed[-1]) >= 0.05:
            plot.observed.append(pose[:2])
        plot.update()

    def on_radar(self, msg):
        self.radar_msgs += 1
        self.last_radar = time.monotonic()
        if self.real_b2 and msg.header.frame_id == RADAR_FRAME:
            self.live_clouds.append((Time.from_msg(msg.header.stamp), msg))
        elif self.route_plot.free_drive and msg.header.frame_id == RADAR_FRAME:
            self.preview_clouds.append((Time.from_msg(msg.header.stamp), msg))
        if self.raw_returns.isChecked():
            self.radar_plot.returns = (
                read_cloud(msg)[:, :2] if msg.header.frame_id == RADAR_FRAME else ())

    def on_raw_toggle(self, checked):
        if not checked:
            self.radar_plot.returns = ()
            self.radar_plot.update()

    def map_cloud(self, msg, tf, stamp):
        transform = transform_matrix(tf.transform)
        xyz = read_cloud(msg) @ transform[:3, :3].T + transform[:3, 3]
        self.obstacle_grid.add(xyz, stamp)
        self.route_plot.returns = xyz[:, :2]

    def refresh_sim_preview(self, now):
        while self.preview_clouds:
            stamp, msg = self.preview_clouds[0]
            if not self._live_fresh(stamp.nanoseconds, now):
                self.preview_clouds.popleft()
                continue
            try:
                tf = self.tf_buffer.lookup_transform('map', RADAR_FRAME, stamp)
            except TransformException:
                break
            self.preview_clouds.popleft()
            self.map_cloud(msg, tf, stamp.nanoseconds)
        if not self._live_fresh(self.obstacle_grid.last_stamp, now):
            self.route_plot.returns = ()

    def refresh_obstacles(self, now):
        grid = self.obstacle_grid
        fresh = self._live_fresh(grid.last_stamp, now)
        self.route_plot.obstacles = grid.occupied(now)
        count = len(self.route_plot.obstacles)
        status = 'live' if fresh else 'waiting for fresh radar and pose'
        detection = '' if self.real_b2 else ' · Automatic person detection'
        self.obstacle_status.setText(f'Obstacle map: {status} · {count} orange cells · '
                                     f'Unmarked space is unknown{detection}')
        self.route_plot.update()

    @staticmethod
    def _live_fresh(stamp, now):
        return stamp > 0 and -LIVE_MAX_AGE_NS <= now - stamp <= LIVE_MAX_AGE_NS

    def start_capture(self, parked):
        now = self.node.get_clock().now().nanoseconds
        if (self.capture_start or not self._live_ready(now)
                or (parked and not self._is_parked())):
            return
        self.capture_start = now
        self.capture_end = 0 if parked else now + LIVE_SCAN_NS
        self.capture_anchor = self.route_plot.robot if parked else None
        self.refresh_live_controls(now)

    def _live_ready(self, now):
        return (self._live_fresh(self.live_pose_ns, now)
                and self._live_fresh(self.live_cloud_ns, now))

    def _is_parked(self):
        return (self.park_anchor is not None
                and self.live_pose_ns - self.park_since >= PARK_SETTLE_NS)

    def _check_capture(self, now):
        if self.capture_start and (
                not self._live_ready(now)
                or (self.capture_end and now >= self.capture_end)
                or (self.capture_anchor is not None
                    and (not self._is_parked()
                         or _outside_park(self.route_plot.robot, self.capture_anchor)))):
            self.capture_start = 0

    def refresh_live_controls(self, now):
        ready = self._live_ready(now)
        active = bool(self.capture_start)
        self.scan_button.setEnabled(ready and not active and not self.continuous)
        self.parked_button.setEnabled(not self.continuous
                                      and (active or (ready and self._is_parked())))
        self.parked_button.setText('Stop scan' if active else 'Scan while parked')
        if not self._live_fresh(self.live_pose_ns, now):
            status = 'Waiting for fresh B2 odometry'
        elif not ready and not self.tf_buffer.can_transform('base_link', RADAR_FRAME, Time()):
            # without the mount no cloud can be placed, and the detector silently drops them all
            status = ('No radar mount (base_link → radar_link): restart run_remote_b2.sh with '
                      'RADAR_MOUNT')
        elif not ready:
            status = 'Waiting for time-aligned radar'
        elif self.continuous:
            status = 'Detection runs on every live radar cloud, also while the B2 moves'
        elif active:
            status = ('Capturing while parked' if self.capture_anchor is not None
                      else 'Capturing radar · up to 6 s')
        else:
            status = ('Preview only' if self._is_parked()
                      else 'Preview only · stop with the remote to enable parked scan')
        self.scan_status.setText(status)

    def refresh_live_view(self):
        now = self.node.get_clock().now().nanoseconds
        plot = self.route_plot
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_link', Time())
        except TransformException:
            stamp = 0
        else:
            stamp = Time.from_msg(tf.header.stamp).nanoseconds
        if not self._live_fresh(stamp, now):
            self.live_pose_ns = 0
            self.park_anchor = plot.robot = None
        elif stamp != self.live_pose_ns:
            p = tf.transform.translation
            pose = p.x, p.y, quat_to_yaw(tf.transform.rotation)
            if (self.park_anchor is None or not 0 < stamp - self.live_pose_ns <= LIVE_MAX_AGE_NS
                    or _outside_park(pose, self.park_anchor)):
                self.park_anchor, self.park_since = pose, stamp
            self.live_pose_ns = stamp
            plot.robot = pose
            if not plot.observed or math.dist(pose[:2], plot.observed[-1]) >= 0.05:
                plot.observed.append(pose[:2])
        self._check_capture(now)
        while self.live_clouds:
            t, msg = self.live_clouds[0]
            if t.nanoseconds <= self.live_cloud_ns or not self._live_fresh(t.nanoseconds, now):
                self.live_clouds.popleft()
                continue
            if t.nanoseconds > self.live_pose_ns:
                break
            self.live_clouds.popleft()
            try:
                tf = self.tf_buffer.lookup_transform('map', RADAR_FRAME, t)
            except TransformException:
                continue
            if self.capture_start and t.nanoseconds >= self.capture_start:
                self.scan_cloud_pub.publish(msg)
            self.live_cloud_ns = t.nanoseconds
            self.map_cloud(msg, tf, t.nanoseconds)
        if not self._live_ready(now):
            plot.returns = ()
        plot.update()
        self.refresh_live_controls(now)

    def on_tracks(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = Time(nanoseconds=round(data['stamp'] * 1e9))
            rows = tuple((float(t['x']), float(t['y']), t['track'], t['event'], t['state'],
                          None if t.get('distance') is None else float(t['distance']))
                         for t in data['tracks'])
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        self.track_sample = stamp, tuple(row[:5] for row in rows)
        self.last_tracks = time.monotonic()
        self.track_paths.update(rows, self.last_tracks)

    def refresh_plot(self, now):
        plot = self.radar_plot
        plot.tracks = ()
        if self.last_radar is None or now - self.last_radar >= STALE_S:
            plot.returns = ()
            plot.status = ('Waiting for radar data' if self.last_radar is None
                           else 'Radar data stale')
        elif self.last_tracks is None or now - self.last_tracks >= STALE_S:
            plot.status = ('Waiting for tracks' if self.last_tracks is None
                           else 'Track data stale')
        else:
            stamp, tracks = self.track_sample
            if not tracks:
                plot.status = 'No confirmed tracks'
            else:
                try:
                    tf = self.tf_buffer.lookup_transform('map', RADAR_FRAME, stamp).transform
                except TransformException:
                    plot.status = 'Track positions unavailable · waiting for radar transform'
                else:
                    plot.tracks = tuple((*radar_xy(tf, x, y), track, event, state)
                                        for x, y, track, event, state in tracks)
                    plot.status = ''
        plot.update()

    def on_ack(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        if d.get('run', self.log.get('run')) != self.log.get('run'):
            return
        if (self.current and self.current['event'] == d.get('event')
                and self.current['status'] == 'new'):
            self.current['status'] = d.get('action', 'ack')
            self.show_alert()

    def on_log_status(self, msg):
        try:
            self.log = json.loads(msg.data)
        except ValueError:
            return
        self.last_log = time.monotonic()
        self.refresh_actions()

    def handle(self, action):
        selected = self.selected_history_row()
        if selected is not None:
            row_id, run, event, _, _, _, _, state, *_ = self.history_rows[selected]
            if not self.history_action_enabled(row_id, run, state):
                return
            self.pending_history_actions[row_id] = time.monotonic() + STALE_S
            self.ack_pub.publish(String(data=json.dumps(dict(
                event=event, run=run, action=action, operator=self.operator))))
            if self.current and self.current['event'] == event:
                self.current['status'] = action
                self.show_alert()
            else:
                self.refresh_actions()
            return
        if not self.current or self.current['status'] != 'new':
            return
        self.current['status'] = action
        self.ack_pub.publish(String(data=json.dumps(dict(
            event=self.current['event'], action=action, operator=self.operator))))
        self.show_alert()

    def show_alert(self):
        state = self.current['status'] if self.current else 'none'
        self.radar_plot.active_event = self.current['event'] if self.current else None
        self.radar_plot.update()
        color, title = STYLE[state]
        self.alert.setStyleSheet('QFrame { background: %s; border-radius: 8px; }' % color)
        self.alert_title.setText(('⚠  ' if state == 'new' else '') + title)
        if self.current:
            a = self.current
            if a.get('distance') is not None and a.get('direction'):
                self.alert_detail.setText(
                    '%s · %.1f m · %s' % (a['track'], a['distance'], a['direction']))
            else:
                self.alert_detail.setText('%s · position unknown' % a['track'])
            self.alert_time.setText(a['time'])
        else:
            self.alert_detail.setText('Waiting for the radar…')
            self.alert_time.setText('')
        self.refresh_actions()

    def history_action_enabled(self, row_id, run, state):
        now = time.monotonic()
        return (state == 'new' and run == self.log.get('run')
                and now - self.last_log < STALE_S
                and now >= self.pending_history_actions.get(row_id, 0.0))

    def refresh_actions(self):
        selected = self.selected_history_row()
        if selected is None:
            current = self.current
            enabled = current is not None and current['status'] == 'new'
            target = (f'Latest alert: #{current["event"]} · {current["track"]}'
                      if current else 'No alert to act on')
        else:
            row_id, run, event, track, _, _, _, state, *_ = self.history_rows[selected]
            enabled = self.history_action_enabled(row_id, run, state)
            target = f'Selected event: #{event} · {track}'
            if run != self.log.get('run') or time.monotonic() - self.last_log >= STALE_S:
                target += ' · active event log unavailable'
            elif state != 'new':
                target += f' · {STATUS_TEXT[state]}'
            elif not enabled:
                target += ' · waiting for event log'
        self.action_target_label.setText(target)
        self.ack_btn.setEnabled(enabled)
        self.fa_btn.setEnabled(enabled)

    def selected_history_row(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def refresh_route_events(self, selected_row):
        # A simulated route pins only the events since it started. The real B2 has no route:
        # pin every event of the current patrol run (the rows the table shows).
        epoch = 0 if self.real_b2 else self.route_epoch
        if epoch is None:
            return
        pins = []
        selected_id = selected_row[0] if selected_row else None
        oldest = time.time() - self.pin_ttl_s if self.pin_ttl_s > 0 else None
        for row in self.history_rows:
            row_id, _, event, _, detected, _, _, _, rx, ry, yaw, px, py = row
            if isinstance(detected, str):
                detected = datetime.fromisoformat(detected)
            if round(detected.timestamp() * 1e9) < epoch:
                continue
            if oldest is not None and detected.timestamp() < oldest and row_id != selected_id:
                continue      # expired from the map; still in the table
            pins.append((row_id, event, rx, ry, yaw, px, py))
        self.route_plot.events = tuple(pins)
        self.route_plot.selected_event = selected_row[0] if selected_row else None
        self.route_plot.update()

    def show_event_location(self):
        self.refresh_actions()
        if not self.history_rows:
            self.refresh_route_events(None)
            self.event_location.setText('No saved detection location yet')
            return
        row = self.selected_history_row()
        selected = self.history_rows[0 if row is None else row]
        self.refresh_route_events(selected)
        _, _, event, track, _, _, _, _, rx, ry, yaw, px, py = selected
        robot = (f'x {rx:.2f} m, y {ry:.2f} m, heading {math.degrees(yaw):.0f}°'
                 if None not in (rx, ry, yaw) else 'unknown')
        person = f'x {px:.2f} m, y {py:.2f} m' if None not in (px, py) else 'unknown'
        self.event_location.setText(
            f'Event #{event} · {track} · saved at detection (map frame)\n'
            f'Robot: {robot}\nEstimated person: {person}')

    def reload_table(self):
        try:
            rows = tuple(self.store.recent_alerts(run_id=self.log.get('run'), limit=12))
        except Exception:
            return
        if rows == self.history_rows:
            return
        selected = self.selected_history_row()
        selected_id = self.history_rows[selected][0] if selected is not None else None
        self.history_rows = rows
        old = self.table.blockSignals(True)
        try:
            self.table.clearSelection()
            self.table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                self.set_history_row(r, row)
                if row[0] == selected_id:
                    self.table.selectRow(r)
        finally:
            self.table.blockSignals(old)
        self.show_event_location()

    def set_history_row(self, r, row):
        _id, _run, event_no, track, detected, dist, _bearing, status, *_ = row
        if isinstance(detected, str):
            detected = datetime.fromisoformat(detected)
        t = detected.astimezone().strftime('%H:%M:%S')
        where = '%.1f m' % dist if dist is not None else 'no position'
        texts = ('#%d  %s' % (event_no, t), track, where, STATUS_TEXT[status])
        for c, text in enumerate(texts):
            item = QTableWidgetItem(text)
            if c == 3:
                item.setForeground(QBrush(QColor('white')))
                item.setBackground(QBrush(QColor(STATUS_COLOR[status])))
                item.setTextAlignment(Qt.AlignCenter)
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            self.table.setItem(r, c, item)

    def refresh_footer(self):
        now = time.monotonic()
        expired = [row_id for row_id, until in self.pending_history_actions.items()
                   if now >= until]
        for row_id in expired:
            del self.pending_history_actions[row_id]
        self.refresh_actions()
        self.refresh_scan_control(now)
        if now - self.radar_t >= 2.0:
            self.radar_hz = self.radar_msgs / (now - self.radar_t)
            self.radar_msgs, self.radar_t = 0, now
        radar = '&nbsp;&nbsp; Radar %.0f Hz' % self.radar_hz
        if self.real_b2:
            pose = self._live_fresh(self.live_pose_ns, self.node.get_clock().now().nanoseconds)
            self.footer.setText(f'B2 odometry: {"live" if pose else "unavailable"} · '
                                f'Radar {self.radar_hz:.0f} Hz')
        elif now - self.last_status < 3.0 and self.status.get('robot') != 'no data':
            self.footer.setText('<span style="color:#2e7d32">●</span> Robot: %s %s'
                                % (self.status['robot'], radar))
        elif self.radar_hz > 0:
            self.footer.setText('<span style="color:#8d6e00">●</span> '
                                'Radar input active; no robot status %s' % radar)
        else:
            self.footer.setText(
                '<span style="color:#c62828">●</span> No data from the robot %s' % radar)
        if time.monotonic() - self.last_log < 3.0 and self.log.get('ok'):
            n = sum(self.log.get('counts', {}).values())
            name = 'PostgreSQL' if self.log['backend'] == 'postgres' else 'SQLite (fallback)'
            self.db_footer.setText('<span style="color:#2e7d32">●</span> Event log: %s %s '
                                   '&nbsp;&nbsp; patrol run %s &nbsp;&nbsp; alerts stored: %d'
                                   % (name, self.log['where'], self.log['run'], n))
        elif time.monotonic() - self.last_log < 3.0:
            self.db_footer.setText('<span style="color:#c62828">●</span> Event log: '
                                   'database unreachable (%s), %d alert(s) waiting to be saved'
                                   % (self.log.get('error'), self.log.get('pending', 0)))
        else:
            self.db_footer.setText('<span style="color:#c62828">●</span> Event log not running')

    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=0)
        now = time.monotonic()
        if not self.real_b2:
            self.drive_tick(now)
        if now - getattr(self, 'last_plot', 0.0) >= 0.1:
            self.last_plot = now
            self.refresh_plot(now)
            tracks = self.track_paths.snapshot(now, STALE_S)
            if tracks or self.route_plot.tracks:
                self.route_plot.tracks = tracks
                self.route_plot.update()
            if self.real_b2:
                self.refresh_live_view()
            else:
                self.refresh_route_pose()
            if self.real_b2 or self.route_plot.free_drive:
                stamp = self.node.get_clock().now().nanoseconds
                if not self.real_b2:
                    self.refresh_sim_preview(stamp)
                self.refresh_obstacles(stamp)
        if now - getattr(self, 'last_reload', 0.0) > 0.5:
            self.last_reload = now
            self.refresh_footer()
            self.reload_table()
        if self.pin_ttl_s > 0 and now - getattr(self, 'last_pin_expiry', 0.0) >= 1.0:
            self.last_pin_expiry = now
            row = self.selected_history_row()
            self.refresh_route_events(self.history_rows[row] if row is not None
                                      and row < len(self.history_rows) else None)


def main():
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('rigsa_operator_panel')
    node.declare_parameter('db_dsn', DEFAULT_DSN)
    node.declare_parameter('sqlite_path', DEFAULT_SQLITE)
    node.declare_parameter('operator', 'operator')
    node.declare_parameter('real_b2', False)
    node.declare_parameter('continuous_detection', False)
    node.declare_parameter('alert_pin_ttl_s', 0.0)
    p = node.get_parameter
    store = EventStore(p('db_dsn').value, p('sqlite_path').value, fallback=True, create=False)
    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    panel = OperatorPanel(node, store, p('operator').value, real_b2=p('real_b2').value,
                          continuous=p('continuous_detection').value,
                          pin_ttl_s=p('alert_pin_ttl_s').value)
    listener = TransformListener(panel.tf_buffer, node)
    panel.show()
    timer = QTimer()
    timer.timeout.connect(panel.spin)
    timer.start(10)
    code = app.exec_()
    listener.unregister()
    store.close()
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
