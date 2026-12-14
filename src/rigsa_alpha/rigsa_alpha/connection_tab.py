"""Read-only field connection health and B2 session controls."""

import json
import os
import time
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from python_qt_binding.QtCore import Qt, QTimer, Signal
from python_qt_binding.QtGui import QBrush, QColor
from python_qt_binding.QtWidgets import (QAbstractItemView, QHeaderView, QHBoxLayout, QLabel,
                                         QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                                         QWidget)

from rigsa_alpha.detector_node import cloud_clutter_removal
from rigsa_alpha.field_recording import RADAR_TOPIC, STATE_TOPIC
from rigsa_alpha.panel_process import PanelProcess

CHECK_COLORS = {True: '#2e7d32', False: '#c62828', None: '#757575'}
CHECK_STATES = {True: 'PASS', False: 'FAIL', None: '—'}
STATUS_TIMEOUT_MS = 9_000
ACTION_TIMEOUT_MS = 180_000
POLL_MS = 5_000


def session_root():
    """Locate the checkout, including a symlink, merged or isolated colcon install."""
    if os.environ.get('RIGSA_REPO'):
        return Path(os.environ['RIGSA_REPO']).expanduser().resolve()
    source = Path(__file__).resolve().parents[3]
    roots = [source]
    try:
        share = Path(get_package_share_directory('rigsa_alpha')).resolve()
    except PackageNotFoundError:
        pass
    else:
        roots.extend((share, *share.parents[2:4]))
    for script in ('b2', 'b2_session.sh'):
        for root in roots:
            if (root / 'scripts' / script).is_file():
                return root
    return None


def check(key, label, ok, value, hint):
    return dict(id=key, label=label, ok=ok, value=value, hint=hint)


class RadarTelemetry:
    def __init__(self):
        self.clutter = self.offset = None

    def observe(self, cloud, received_ns):
        self.clutter = cloud_clutter_removal(cloud)
        stamp = cloud.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        self.offset = (received_ns - stamp_ns) * 1e-9 if stamp_ns else None

    def checks(self, recording, now, link_up):
        rows = []
        for key, label, topic, minimum, hint in (
                ('radar_fps', 'Radar /radar/live_points', RADAR_TOPIC, 5,
                 'Check the pc4 radar and RIGSA radar allow-list.'),
                ('pose_rate', 'Pose /tf (map → base_link)', '/tf', 10,
                 'Check B2 odometry; restart the link if pose has stalled.'),
                ('sportmodestate_rate', 'Unitree /sportmodestate', STATE_TOPIC, 10,
                 'Check the Unitree overlay and restart the link if the state feed stalled.')):
            rate = recording.topic_rate(topic, now)
            if topic == STATE_TOPIC and not recording.state_subscribed:
                rows.append(check(key, label, False, 'Unitree type unavailable',
                                  'Source the Unitree overlay and restart the dashboard.'))
                continue
            ok = (None if rate is None or (not link_up and rate == 0) else rate >= minimum)
            rows.append(check(key, label, ok, 'Waiting' if rate is None else f'{rate:.1f} Hz',
                              hint if ok is not True else ''))
        fresh = recording.last_seen.get(RADAR_TOPIC)
        fresh = fresh is not None and now - fresh < 1.0
        tag = self.clutter if fresh else None
        value = {0.0: 'Off', 0.5: 'Unconfirmed / switching', 1.0: 'On', None: 'Unknown'}[tag]
        rows.append(check('clutter_mode', 'Hardware clutter removal',
                          None if tag is None else tag != 0.5, value,
                          'Wait for a nonempty tagged cloud.' if tag is None else
                          'Wait for the switch to settle; check pc4 radar logs if it persists.'
                          if tag == 0.5 else ''))
        offset = self.offset if fresh else None
        ok = None if offset is None else abs(offset) <= 0.5
        rows.append(check('stamp_offset', 'Radar stamp offset (receive − header)', ok,
                          'Unknown' if offset is None else f'{offset:+.3f} s',
                          'Check the pc4 clock and RADAR_KEEP_STAMP; use operator receive stamps.'
                          if ok is False else 'Waiting for a stamped radar cloud.'
                          if ok is None else ''))
        return rows


def _one_line(text):
    return ' '.join(text.split())


def _label(text=''):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    return label


class ConnectionTab(QWidget):
    action_completed = Signal(str, bool, str)

    def __init__(self, root, recording):
        super().__init__()
        self.cli = root / 'scripts' / 'b2' if root is not None else None
        self.recording = recording
        self.telemetry = RadarTelemetry()
        self.snapshot = None
        self.cli_error = ''
        self.checks = ()
        self.status_job = PanelProcess(self)
        self.action_job = PanelProcess(self)
        self.banner = _label('Radar degraded / reconnecting')
        self.banner.setStyleSheet('background: #9c2a16; color: white; font-weight: bold; '
                                  'padding: 8px; border-radius: 4px;')
        self.banner.hide()

        layout = QVBoxLayout(self)
        self.parts_label = _label('Waiting for B2 session status…')
        layout.addWidget(self.parts_label)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['State', 'Check', 'Value', 'What to do'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        layout.addWidget(self.table, 1)

        actions = QHBoxLayout()
        self.start_button = QPushButton('Start')
        self.radar_button = QPushButton('Restart radar')
        self.link_button = QPushButton('Restart link')
        for button, action in ((self.start_button, 'up'), (self.radar_button, 'radar'),
                               (self.link_button, 'link')):
            button.clicked.connect(lambda _, action=action: self.request_action(action))
            actions.addWidget(button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.result = _label()
        layout.addWidget(self.result)

        self._refresh_buttons()
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start(POLL_MS)
        self.poll()

    def poll(self):
        if self.status_job.busy:
            return
        if self.cli is None:
            self._status_done(False, '', 'Cannot locate the repository or scripts/b2.')
        else:
            self.status_job.run('bash', (self.cli, 'status', '--json'), STATUS_TIMEOUT_MS,
                                self._status_done)

    def _status_done(self, ok, stdout, stderr):
        self.snapshot = None
        self.cli_error = ''
        if ok:
            try:
                snapshot = json.loads(stdout)
                parts, checks = snapshot['parts'], snapshot['checks']
                if (not isinstance(parts, dict) or not isinstance(checks, list)
                        or type(snapshot.get('managed', False)) is not bool
                        or not all(isinstance(part['state'], str) for part in parts.values())
                        or not all(row['ok'] is None or type(row['ok']) is bool for row in checks)
                        or not all(isinstance(row[k], str) for row in checks
                                   for k in ('id', 'label', 'value', 'hint'))):
                    raise ValueError('invalid status fields')
                self.snapshot = snapshot
            except (KeyError, TypeError, ValueError) as exc:
                self.cli_error = f'Invalid status JSON: {exc}'
        else:
            self.cli_error = stderr or stdout
        self.refresh()

    @property
    def parts(self):
        return self.snapshot['parts'] if self.snapshot is not None else {}

    def _refresh_buttons(self):
        active = any(part['state'] in ('running', 'reconnecting', 'starting')
                     for part in self.parts.values())
        self.start_button.setEnabled(self.snapshot is not None and not active
                                     and not self.action_job.busy)
        # Restart needs the supervisor's session (`b2 up`); a hand-started panel has none.
        restart = (self.snapshot is not None and self.snapshot.get('managed', False)
                   and not self.action_job.busy)
        self.radar_button.setEnabled(restart)
        self.link_button.setEnabled(restart)

    def request_action(self, action):
        if self.cli is None or self.action_job.busy:
            return False
        args = ('up', '--no-panel') if action == 'up' else ('restart', action)
        self.result.setText(f'b2 {" ".join(args)} in progress…')
        self.result.setToolTip('')
        self.action_job.run('bash', (self.cli, *args), ACTION_TIMEOUT_MS,
                            lambda ok, out, err: self._action_done(action, args, ok, out, err))
        self._refresh_buttons()
        return True

    def _action_done(self, action, args, ok, stdout, stderr):
        text = f'b2 {" ".join(args)}: {"completed" if ok else "failed"}'
        output = '\n'.join(part for part in (stderr, stdout) if part)
        summary = (stdout if ok else stderr or stdout).splitlines()
        if summary:
            text += f' · {summary[-1]}'
        self.result.setText(text)
        self.result.setToolTip(output)
        self.action_completed.emit(action, ok, text)
        self._refresh_buttons()
        self.poll()

    def refresh(self, now=None):
        now = time.monotonic() if now is None else now
        parts = self.parts
        link_up = parts.get('link', {}).get('state') == 'running'
        ros_rows = self.telemetry.checks(self.recording, now, link_up)
        if self.snapshot is not None:
            self.parts_label.setText('  ·  '.join(f'{name}: {part["state"]}' for name, part in
                                                  parts.items()))
            self.parts_label.setToolTip('\n'.join(
                f'{name}: {part.get("restarts", 0)} restart(s)'
                + (f' · {part["last_error"]}' if part.get('last_error') else '')
                for name, part in parts.items()))
            checks = self.snapshot['checks'] + ros_rows
        else:
            self.parts_label.setText('B2 session status unavailable' if self.cli_error else
                                     'Waiting for B2 session status…')
            self.parts_label.setToolTip('')
            checks = [check('b2_status', 'B2 session status', False if self.cli_error else None,
                            self.cli_error or 'Waiting',
                            'Run scripts/b2 status --json in the repo.')]
            checks += ros_rows
        if checks != self.checks:
            self.checks = checks
            self.table.setRowCount(len(checks))
            for i, row in enumerate(checks):
                state = row['ok']
                for j, text in enumerate((CHECK_STATES[state], row['label'], row['value'],
                                          row['hint'])):
                    item = QTableWidgetItem(_one_line(text))
                    item.setToolTip(text)
                    if j == 0:
                        item.setForeground(QBrush(QColor(CHECK_COLORS[state])))
                        item.setTextAlignment(Qt.AlignCenter)
                    self.table.setItem(i, j, item)
        radar_rate = self.recording.topic_rate(RADAR_TOPIC, now)
        self.banner.setVisible(any(p['state'] == 'reconnecting' for p in parts.values())
                               or (link_up and radar_rate == 0))
        self._refresh_buttons()

    def shutdown(self):
        self.poll_timer.stop()
        self.status_job.shutdown()
        self.action_job.shutdown()
