import json
import math
import signal
import sys
import time
from datetime import datetime

import rclpy
from python_qt_binding.QtCore import Qt, QTimer
from python_qt_binding.QtGui import QBrush, QColor, QFont
from python_qt_binding.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFrame,
                                         QHBoxLayout, QHeaderView, QLabel, QPushButton,
                                         QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rigsa_alpha.common import RADAR_FRAME, read_cloud
from rigsa_alpha.event_store import DEFAULT_DSN, DEFAULT_SQLITE, EventStore
from rigsa_alpha.radar_plot import STALE_S, RadarPlot, radar_xy

STYLE = {
    'new': ('#c62828', 'Person detected'),
    'ack': ('#2e7d32', 'Acknowledged'),
    'false_alarm': ('#616161', 'Marked as false alarm'),
    'none': ('#90a4ae', 'No active alerts'),
}
STATUS_TEXT = {'new': 'NEW', 'ack': 'ACK', 'false_alarm': 'FALSE ALARM'}
STATUS_COLOR = {'new': '#d32f2f', 'ack': '#2e7d32', 'false_alarm': '#757575'}


class OperatorPanel(QWidget):
    def __init__(self, node, store, operator):
        super().__init__()
        self.node = node
        self.store = store
        self.operator = operator
        self.current = None
        self.last_status = 0.0
        self.status = {}
        self.last_log = 0.0
        self.log = {}
        self.tf_buffer = Buffer()
        self.track_sample = None
        self.last_radar = self.last_tracks = None
        self.ack_pub = node.create_publisher(String, '/alerts/ack', 10)
        node.create_subscription(String, '/alerts', self.on_alert, 10)
        node.create_subscription(String, '/operator/status', self.on_status, 10)
        self.radar_msgs, self.radar_hz, self.radar_t = 0, 0.0, time.monotonic()
        node.create_subscription(PointCloud2, '/radar/points', self.on_radar,
                                 qos_profile_sensor_data)
        node.create_subscription(String, '/tracks', self.on_tracks, 10)
        node.create_subscription(String, '/event_log/status', self.on_log_status, 10)
        node.create_subscription(String, '/alerts/ack', self.on_ack, 10)

        self.setWindowTitle('RIGSA Operator – Radar & Alerts')
        self.resize(1100, 700)
        self.setFont(QFont('Sans', 12))
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)
        radar_page = QWidget()
        root.addWidget(radar_page, 3)
        scope = QVBoxLayout(radar_page)
        title = QLabel('Radar view · live track positions')
        title.setFont(QFont('Sans', 14, QFont.Bold))
        scope.addWidget(title)
        self.radar_plot = RadarPlot()
        scope.addWidget(self.radar_plot, 1)
        self.raw_returns = QCheckBox('Show raw radar returns')
        self.raw_returns.toggled.connect(self.on_raw_toggle)
        scope.addWidget(self.raw_returns)
        legend = QLabel('Gold ring: current alert · Blue: new · Green: acknowledged · '
                        'Gray: false alarm')
        legend.setWordWrap(True)
        scope.addWidget(legend)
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

    def on_radar(self, msg):
        self.radar_msgs += 1
        self.last_radar = time.monotonic()
        if self.raw_returns.isChecked():
            self.radar_plot.returns = (
                read_cloud(msg)[:, :2] if msg.header.frame_id == RADAR_FRAME else ())

    def on_raw_toggle(self, checked):
        if not checked:
            self.radar_plot.returns = ()
            self.radar_plot.update()

    def on_tracks(self, msg):
        try:
            data = json.loads(msg.data)
            stamp = Time(nanoseconds=round(data['stamp'] * 1e9))
            tracks = tuple((float(t['x']), float(t['y']), t['track'], t['event'], t['state'])
                           for t in data['tracks'])
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        self.track_sample = stamp, tracks
        self.last_tracks = time.monotonic()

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

    def show_event_location(self):
        self.refresh_actions()
        if not self.history_rows:
            self.event_location.setText('No saved detection location yet')
            return
        row = self.selected_history_row()
        selected = self.history_rows[0 if row is None else row]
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
        if now - self.radar_t >= 2.0:
            self.radar_hz = self.radar_msgs / (now - self.radar_t)
            self.radar_msgs, self.radar_t = 0, now
        radar = '&nbsp;&nbsp; Radar %.0f Hz' % self.radar_hz
        if now - self.last_status < 3.0 and self.status.get('robot') != 'no data':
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
        if now - getattr(self, 'last_plot', 0.0) >= 0.1:
            self.last_plot = now
            self.refresh_plot(now)
        if now - getattr(self, 'last_reload', 0.0) > 0.5:
            self.last_reload = now
            self.refresh_footer()
            self.reload_table()


def main():
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('rigsa_operator_panel')
    node.declare_parameter('db_dsn', DEFAULT_DSN)
    node.declare_parameter('sqlite_path', DEFAULT_SQLITE)
    node.declare_parameter('operator', 'operator')
    p = node.get_parameter
    store = EventStore(p('db_dsn').value, p('sqlite_path').value, fallback=True, create=False)
    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    panel = OperatorPanel(node, store, p('operator').value)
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
