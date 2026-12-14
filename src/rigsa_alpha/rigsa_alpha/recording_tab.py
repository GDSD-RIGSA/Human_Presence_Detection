"""Qt field recording controls for the real B2 operator panel."""

import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from python_qt_binding.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from python_qt_binding.QtGui import QTextCursor
from python_qt_binding.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHBoxLayout,
                                         QHeaderView, QLabel, QLineEdit, QListWidget,
                                         QPlainTextEdit, QPushButton, QTabWidget, QTableWidget,
                                         QTableWidgetItem, QVBoxLayout, QWidget)
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from rigsa_alpha.field_recording import (MARK_TOPIC, PRESETS, RADAR_TOPIC, REC_TOPICS, STATE_TOPIC,
                                         VELOCITY_TOPIC, bag_path, bag_root, folder_bytes,
                                         mark_data, mark_label, raw_path, record_args,
                                         scan_recordings, write_truth)

CRITICAL = {RADAR_TOPIC: 'Radar /radar/live_points', '/tf': 'Pose /tf (base_link)',
            VELOCITY_TOPIC: 'Velocity /b2/base_velocity'}
STALE_SECONDS = 1.0
MARK_BUTTONS = (('people 0', 'people 0'), ('people 1', 'people 1'), ('people 2', 'people 2'),
                ('people 3+', 'people 3'), ('person entering', 'person entering'),
                ('person crossing', 'person crossing'), ('B2 walking', 'B2 walking'),
                ('B2 parked', 'B2 parked'))


def _size_text(size):
    if size < 1024:
        return f'{size} B'
    if size < 1024**2:
        return f'{size / 1024:.1f} KiB'
    if size < 1024**3:
        return f'{size / 1024**2:.1f} MiB'
    return f'{size / 1024**3:.1f} GiB'


def _plain_label(text=''):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    return label


def _tools_dir():
    source = Path(__file__).resolve().parents[1] / 'tools'
    if (source / 'check_bag.py').is_file():
        return source
    return Path(get_package_share_directory('rigsa_alpha')) / 'tools'


class RecordingTab(QWidget):
    def __init__(self, node, *, root=None, raw=None, process_factory=QProcess,
                 on_sport_state=None):
        super().__init__()
        self.root = bag_root() if root is None else root
        self.raw_enabled = os.environ.get('RECORD_RAW_STATE') == '1' if raw is None else raw
        self.process_factory = process_factory
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='recording-disk')
        self.bag = None
        self.raw_bag = None
        self.processes = {}
        self.stopping = self.closing = False
        self.failure = ''
        self.started_at = self.started_ns = None
        self.first_radar_ns = None
        self.mark_log = []
        self.suggested_people = None
        self.last_seen = {}
        self.pose_seen = None
        self.pose_count = 0
        self.counts = dict.fromkeys(REC_TOPICS, 0)
        self.sampled_rates = {}
        self.last_rate = time.monotonic()
        self.rows = []
        self.analysis = None
        self.scan_job = self.size_job = self.truth_job = None
        self.refresh_requested = False
        self.bag_size = '—'
        self.mark_pub = node.create_publisher(String, MARK_TOPIC, QoSProfile(
            depth=100, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(TFMessage, '/tf', self.on_tf, qos_profile_sensor_data)
        static = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(TFMessage, '/tf_static', lambda _: self.observe('/tf_static'),
                                 static)
        node.create_subscription(TwistStamped, VELOCITY_TOPIC,
                                 lambda _: self.observe(VELOCITY_TOPIC), qos_profile_sensor_data)
        node.create_subscription(String, MARK_TOPIC, lambda _: self.observe(MARK_TOPIC), 100)
        try:
            from unitree_go.msg import SportModeState
        except ImportError:
            self.state_subscribed = False
        else:
            def sport_state(msg):
                self.observe(STATE_TOPIC)
                if on_sport_state is not None:
                    on_sport_state(msg)

            self.state_subscribed = True
            node.create_subscription(SportModeState, STATE_TOPIC, sport_state,
                                     qos_profile_sensor_data)
        self._build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(250)
        self.escalate = QTimer(self)
        self.escalate.setSingleShot(True)
        self.escalate.timeout.connect(self._stop_timeout)
        self.refresh_history()
        self.tick()

    def _build(self):
        layout = QVBoxLayout(self)
        scene = QGridLayout()
        scene.addWidget(QLabel('Scene preset'), 0, 0)
        self.presets = QComboBox()
        self.presets.addItem('Custom scene')
        self.presets.addItems([p.title for p in PRESETS])
        scene.addWidget(self.presets, 0, 1, 1, 2)
        self.instructions = _plain_label()
        scene.addWidget(self.instructions, 1, 0, 1, 3)
        self.scene_name = QLineEdit()
        self.scene_name.setPlaceholderText('Scene name')
        self.start_button = QPushButton('Start')
        self.stop_button = QPushButton('Stop')
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        scene.addWidget(self.scene_name, 2, 0)
        scene.addWidget(self.start_button, 2, 1)
        scene.addWidget(self.stop_button, 2, 2)
        scene.setColumnStretch(0, 1)
        self.presets.currentIndexChanged.connect(self._choose_preset)
        self._choose_preset(0)
        layout.addLayout(scene)
        self.status = _plain_label(f'Recordings: {self.root}')
        self.status.setStyleSheet('font-weight: bold;')
        self.elapsed = _plain_label()
        self.warning = _plain_label()
        self.warning.setStyleSheet('color: #a63d12; font-weight: bold;')
        self.rates = _plain_label()
        self.rates.setStyleSheet('color: #455a64;')
        for label in (self.status, self.elapsed, self.warning, self.rates):
            layout.addWidget(label)
        self.details = QTabWidget()
        layout.addWidget(self.details, 1)
        self.mark_page = QWidget()
        self.details.addTab(self.mark_page, 'Scene marks')
        marks = QVBoxLayout(self.mark_page)
        buttons = QGridLayout()
        self.mark_buttons = {}
        for i, (text, label) in enumerate(MARK_BUTTONS):
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, label=label: self.add_mark(label))
            self.mark_buttons[text] = button
            buttons.addWidget(button, i // 4, i % 4)
        marks.addLayout(buttons)
        notes = QHBoxLayout()
        self.note = QLineEdit()
        self.note.setPlaceholderText('Note or waypoint (person NAME X Y, s X Y)')
        self.note_button = QPushButton('Add note')
        self.note_button.clicked.connect(self._add_note)
        self.note.returnPressed.connect(self._add_note)
        notes.addWidget(self.note, 1)
        notes.addWidget(self.note_button)
        marks.addLayout(notes)
        self.marks = QListWidget()
        self.marks.setAccessibleName('Scene marks and seconds since recording start')
        marks.addWidget(self.marks, 1)

        self.history_page = QWidget()
        self.details.addTab(self.history_page, 'Past recordings')
        history = QVBoxLayout(self.history_page)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Scene / bag', 'Date', 'Duration', 'Size', 'People'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._update_controls)
        history.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.refresh_button = QPushButton('Refresh')
        self.refresh_button.clicked.connect(self.refresh_history)
        self.check_button = QPushButton('Check bag')
        self.check_button.clicked.connect(lambda: self.run_analysis('check_bag'))
        self.score_button = QPushButton('Score')
        self.score_button.clicked.connect(lambda: self.run_analysis('score_field'))
        for button in (self.refresh_button, self.check_button, self.score_button):
            row.addWidget(button)
        row.addStretch()
        history.addLayout(row)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(2000)
        self.output.setPlaceholderText('Select a recording to see its check or score here.')
        history.addWidget(self.output, 1)
        self._update_controls()

    def _choose_preset(self, index):
        if index:
            preset = PRESETS[index - 1]
            self.scene_name.setText(preset.scene)
            self.instructions.setText(f'{preset.instructions} Suggested people: {preset.people}.')
        else:
            self.scene_name.clear()
            self.instructions.setText('Choose a preset or enter a name for a custom recording.')

    def _update_controls(self):
        idle = self.bag is None and not self.closing
        self.start_button.setEnabled(idle)
        self.scene_name.setEnabled(idle)
        self.presets.setEnabled(idle)
        self.stop_button.setEnabled(bool(self.processes) and not self.stopping)
        marking = self.started_at is not None and not self.stopping
        for control in (*self.mark_buttons.values(), self.note, self.note_button):
            control.setEnabled(marking)
        can_analyze = not self.closing and self.analysis is None and self.table.currentRow() >= 0
        self.check_button.setEnabled(can_analyze)
        self.score_button.setEnabled(can_analyze)
        self.refresh_button.setEnabled(not self.closing)

    def observe(self, topic):
        now = time.monotonic()
        self.last_seen[topic] = now
        self.counts[topic] += 1
        if topic == RADAR_TOPIC and self.started_at is not None and self.first_radar_ns is None:
            self.first_radar_ns = time.time_ns()
        return now

    def on_tf(self, msg):
        now = self.observe('/tf')
        poses = sum(tf.child_frame_id.lstrip('/') == 'base_link'
                    and tf.header.frame_id.lstrip('/') == 'map' for tf in msg.transforms)
        if poses:
            self.pose_seen = now
            self.pose_count += poses

    def topic_rate(self, topic, now):
        sample = self.sampled_rates.get(topic)
        stamp = self.pose_seen if topic == '/tf' else self.last_seen.get(topic)
        if stamp is None:
            return 0.0 if sample is not None else None
        if now - stamp >= STALE_SECONDS:
            return 0.0
        return sample if sample else self.pose_count if topic == '/tf' else self.counts[topic]

    def start(self):
        if self.bag is not None or self.closing:
            return
        scene = self.scene_name.text().strip()
        try:
            bag = bag_path(self.root, scene)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        preset = self.presets.currentIndex()
        self.suggested_people = PRESETS[preset - 1].people if preset else None
        self.bag = bag
        self.raw_bag = raw_path(bag) if self.raw_enabled else None
        self.raw_size = '—'
        self.bag_size = '—'
        self.failure = ''
        self.main_closed = False
        self.recorder_output = {}
        self.mark_log.clear()
        self.marks.clear()
        self.first_radar_ns = None
        self.stopping = False
        self.status.setText(f'Starting: {bag}')
        self.details.setCurrentWidget(self.mark_page)
        jobs = [('main', bag, REC_TOPICS)]
        if self.raw_bag is not None:
            jobs.append(('raw', self.raw_bag, (STATE_TOPIC,)))
        # Register both before starting either so an immediate failure still stops its peer.
        for kind, _, _ in jobs:
            self.processes[kind] = self.process_factory(self)
        for kind, path, topics in jobs:
            proc = self.processes[kind]
            proc.setProcessChannelMode(QProcess.MergedChannels)
            proc.readyReadStandardOutput.connect(lambda k=kind: self._recorder_output(k))
            proc.started.connect(lambda k=kind: self._recorder_started(k, scene))
            proc.finished.connect(
                lambda code, status, k=kind: self._recorder_done(k, code, status))
            proc.errorOccurred.connect(lambda error, k=kind: self._recorder_error(k, error))
            if kind == 'raw':
                env = QProcessEnvironment.systemEnvironment()
                env.insert('ROS_DOMAIN_ID', os.environ.get('BRIDGE_DOMAIN') or '42')
                proc.setProcessEnvironment(env)
            proc.start(sys.executable, ['-m', 'rigsa_alpha.field_recording', 'exec-recorder',
                                        str(os.getpid()), *record_args(path, topics)])
        self._update_controls()

    def _recorder_started(self, kind, scene):
        if self.stopping:
            self._interrupt(self.processes[kind])
        elif kind == 'main':
            self.started_at, self.started_ns = time.monotonic(), time.time_ns()
            self.status.setText(f'Recording: {self.bag}')
            self.add_mark(f'scene {scene}')
            self._update_controls()

    def _recorder_output(self, kind):
        text = bytes(self.processes[kind].readAllStandardOutput()).decode('utf-8', 'replace')
        self.recorder_output[kind] = (self.recorder_output.get(kind, '') + text)[-4000:]

    def _recorder_error(self, kind, error):
        if error == QProcess.FailedToStart:
            self.failure = f'{kind} recorder could not start: {self.processes[kind].errorString()}'
            self._recorder_done(kind, 1, QProcess.CrashExit)

    @staticmethod
    def _interrupt(proc):
        pid = proc.processId()
        if pid:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass                  # finished is already queued

    def stop(self):
        if self.stopping or not self.processes:
            return
        self.stopping = True
        self.status.setText(f'Closing recording: {self.bag}')
        for proc in self.processes.values():
            if proc.state() == QProcess.Running:
                self._interrupt(proc)
        self.escalate.start(15_000)
        self._update_controls()

    def _stop_timeout(self):
        if not self.processes:
            return
        if self.escalate.interval() == 15_000:
            self.status.setText('Recorder did not stop on SIGINT; sending SIGTERM.')
            for proc in self.processes.values():
                proc.terminate()
            self.escalate.start(5_000)
        else:
            self.failure = 'Recorder did not close cleanly; forced stop.'
            for proc in self.processes.values():
                proc.kill()

    def _recorder_done(self, kind, code, status):
        self._recorder_output(kind)
        proc = self.processes.pop(kind)
        proc.deleteLater()
        if not self.failure and (not self.stopping or code != 0 or status != QProcess.NormalExit):
            log_lines = self.recorder_output[kind].splitlines()
            detail = log_lines[-1] if log_lines else f'exit code {code}'
            self.failure = f'{kind} recorder stopped: {detail}'
        if kind == 'main':
            self.main_closed = code == 0 and status == QProcess.NormalExit
        if self.processes:
            self.stop()
            return
        self.escalate.stop()
        self.stopping = True
        if self.main_closed:
            origin = self.first_radar_ns or self.started_ns or time.time_ns()
            self.truth_job = self.executor.submit(write_truth, self.bag, tuple(self.mark_log),
                                                  self.suggested_people, origin)
            self._update_controls()
        else:
            self._finish()

    def add_mark(self, text):
        if self.started_at is None or self.stopping:
            return
        label = mark_label(text)
        if label is None:
            return
        stamp = round(time.time_ns() / 1e6) * 1_000_000
        self.mark_pub.publish(String(data=mark_data(label, stamp / 1e9)))
        self.mark_log.append((stamp, label))
        self.marks.addItem(f'{time.monotonic() - self.started_at:6.1f} s   {label}')
        self.marks.scrollToBottom()

    def _add_note(self):
        self.add_mark(self.note.text())
        self.note.clear()

    def _sample_status(self, now):
        sample = now - self.last_rate
        if self.started_at is not None and sample < 0.95:
            return
        if self.started_at is not None:
            raw = f' · {self.raw_size} raw' if self.raw_bag is not None else ''
            self.elapsed.setText(f'Elapsed {now - self.started_at:.1f} s · {self.bag_size}{raw}')
        else:
            self.elapsed.clear()
        warnings = []
        for topic, label in CRITICAL.items():
            stamp = self.pose_seen if topic == '/tf' else self.last_seen.get(topic)
            if stamp is None:
                warnings.append(f'{label} missing')
            elif now - stamp >= STALE_SECONDS:
                warnings.append(f'{label} stale')
        self.warning.setText('⚠ ' + ' · '.join(warnings) if warnings else '')
        self.warning.setVisible(bool(warnings))
        if sample >= 0.95:
            self.sampled_rates = {topic: count / sample for topic, count in self.counts.items()}
            self.sampled_rates['/tf'] = self.pose_count / sample
            rates = [f'{topic} {self.sampled_rates[topic]:.1f} Hz'
                     if topic != STATE_TOPIC or self.state_subscribed
                     else f'{STATE_TOPIC} unavailable (Unitree messages not sourced)'
                     for topic in REC_TOPICS]
            self.rates.setText('Live rates: ' + ' · '.join(rates))
            self.counts = dict.fromkeys(REC_TOPICS, 0)
            self.pose_count = 0
            self.last_rate = now

    def refresh_history(self):
        if self.scan_job is not None:
            self.refresh_requested = True
        elif not self.closing:
            self.scan_job = self.executor.submit(scan_recordings, self.root)

    def _show_history(self, rows):
        index = self.table.currentRow()
        selected = self.rows[index].path if 0 <= index < len(self.rows) else None
        self.rows = rows
        self.table.setRowCount(len(rows))
        for r, entry in enumerate(rows):
            date = datetime.fromtimestamp(entry.started_ns / 1e9).strftime('%Y-%m-%d %H:%M')
            texts = (entry.path.name, date, f'{entry.duration_s:.1f} s', _size_text(entry.size),
                     '—' if entry.people is None else str(entry.people))
            for c, text in enumerate(texts):
                item = QTableWidgetItem(text)
                if c == 0:
                    item.setToolTip(str(entry.path))
                self.table.setItem(r, c, item)
            if entry.path == selected:
                self.table.selectRow(r)
        self._update_controls()

    def _finish(self):
        self.status.setText(f'{self.bag} — {self.failure or "Recording closed; labels saved."}')
        self.truth_job = self.bag = self.started_at = None
        self.refresh_history()
        self._update_controls()

    def tick(self):
        now = time.monotonic()
        if self.truth_job is not None and self.truth_job.done():
            try:
                if not self.truth_job.result() and not self.failure:
                    self.failure = 'No radar clouds were recorded; redo this scene.'
            except Exception as exc:
                detail = f'Could not finalize truth.yaml: {exc}'
                self.failure = f'{self.failure} {detail}'.strip()
            self._finish()
        if self.scan_job is not None and self.scan_job.done():
            try:
                self._show_history(self.scan_job.result())
            except OSError as exc:
                self._append_output(f'Could not read recordings: {exc}\n')
            self.scan_job = None
            if self.refresh_requested:
                self.refresh_requested = False
                self.refresh_history()
        if self.size_job is not None and self.size_job.done():
            try:
                bag, size, raw = self.size_job.result()
                if bag == self.bag:
                    self.bag_size, self.raw_size = _size_text(size), _size_text(raw)
            except OSError:
                self.bag_size = 'unavailable'
            self.size_job = None
        if (self.bag is not None and not self.stopping and self.size_job is None
                and now - self.last_rate >= 0.95):
            bag, raw = self.bag, self.raw_bag
            self.size_job = self.executor.submit(
                lambda: (bag, folder_bytes(bag), folder_bytes(raw) if raw is not None else 0))
        self._sample_status(now)
        if self.closing and not self.busy:
            self.window().close()

    def run_analysis(self, tool):
        index = self.table.currentRow()
        if self.closing or self.analysis is not None or not 0 <= index < len(self.rows):
            return
        bag = self.rows[index].path
        args = [str(bag)] if tool == 'check_bag' else ['--bag', str(bag), '--rooms', '']
        self.output.setPlainText(f'{tool}: {bag.name}\n')
        proc = self.analysis = self.process_factory(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._analysis_output)
        proc.finished.connect(self._analysis_done)
        proc.errorOccurred.connect(self._analysis_error)
        proc.start(sys.executable, ['-u', str(_tools_dir() / f'{tool}.py'), *args])
        self._update_controls()

    def _append_output(self, text):
        self.output.moveCursor(QTextCursor.End)
        self.output.insertPlainText(text)
        self.output.ensureCursorVisible()

    def _analysis_output(self):
        data = bytes(self.analysis.readAllStandardOutput())
        self._append_output(data.decode('utf-8', 'replace'))

    def _analysis_error(self, error):
        if error == QProcess.FailedToStart:
            self._append_output(self.analysis.errorString() + '\n')
            self._analysis_done(1, QProcess.CrashExit)

    def _analysis_done(self, code, status):
        self._analysis_output()
        if code or status != QProcess.NormalExit:
            self._append_output(f'\nExited with code {code}.\n')
        self.analysis.deleteLater()
        self.analysis = None
        self._update_controls()

    @property
    def busy(self):
        return self.bag is not None or self.analysis is not None

    def request_close(self):
        self.closing = True
        self.stop()
        if self.analysis is not None:
            self.analysis.kill()
        self._update_controls()

    def shutdown(self):
        self.timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
