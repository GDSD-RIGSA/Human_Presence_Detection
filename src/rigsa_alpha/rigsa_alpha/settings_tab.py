"""The few field settings operators can change without editing a launch file."""

import fcntl
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from pathlib import Path

from python_qt_binding.QtCore import Qt, QTimer
from python_qt_binding.QtWidgets import (QComboBox, QGridLayout, QLabel, QLineEdit, QListWidget,
                                         QPushButton, QVBoxLayout, QWidget)

from rigsa_alpha.detector_node import POSE_OFFSET_DESCRIPTION
from rigsa_alpha.field_recording import PRESETS
from rigsa_alpha.panel_process import PanelProcess

DEFAULTS = {'CLUTTER_REMOVAL': 'false', 'POSE_OFFSET_S': '-0.06'}
DETECTOR_NODE = '/rigsa_detector'
PARAM_TIMEOUT_MS = 6_000
POSE_OFFSET_LIMIT_S = 5.0   # as scripts/b2_settings.py
ASSIGNMENT = re.compile(
    r"^([ \t]*(?:export[ \t]+)?)(CLUTTER_REMOVAL|POSE_OFFSET_S)="
    r"('[^']*'|\"[^\"]*\"|[^ \t\r\n]*)([ \t]*(?:\#[^\r\n]*)?)(\r?\n)?$")


def _read_env(path):
    try:
        with path.open(encoding='utf-8', newline='') as stream:
            return stream.read()
    except FileNotFoundError:
        return ''


def read_settings(path):
    settings = {key: os.environ.get(key) or value for key, value in DEFAULTS.items()}
    for line in _read_env(path).splitlines(keepends=True):
        match = ASSIGNMENT.fullmatch(line)
        if match:
            _, key, value, _, _ = match.groups()
            settings[key] = value.strip('\"\'')
    return settings


def write_setting(path, key, value):
    """Replace or append one setting, under the same `local.env.lock` flock as scripts/b2 set."""
    path = path.resolve()
    with open(f'{path}.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        contents = _read_env(path)
        lines = contents.splitlines(keepends=True)
        for i in range(len(lines) - 1, -1, -1):
            match = ASSIGNMENT.fullmatch(lines[i])
            if match and match[2] == key:
                lines[i] = f'{match[1]}{key}={value}{match[4]}{match[5] or ""}'
                break
        else:
            newline = '\r\n' if '\r\n' in contents else '\n'
            if contents and not contents.endswith('\n'):
                lines.append(newline)
            lines.append(f'{key}={value}{newline}')
        mode = S_IMODE(path.stat().st_mode) if path.exists() else None
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent,
                                delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(''.join(lines))
                stream.close()
                if mode is not None:
                    temporary.chmod(mode)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


class SettingsTab(QWidget):
    def __init__(self, root, connection):
        super().__init__()
        self.path = root / 'local.env' if root is not None else None
        self.connection = connection
        self.connection.action_completed.connect(self._action_done)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='b2-settings')
        self.pending = None
        self.param_job = PanelProcess(self)
        self.clutter_saved = False
        self.clutter_restarting = False
        self.loaded = False
        self.load_timer = QTimer(self)
        self.load_timer.timeout.connect(self._disk_done)

        layout = QVBoxLayout(self)
        form = QGridLayout()
        form.addWidget(QLabel('Hardware clutter removal'), 0, 0)
        self.clutter = QComboBox()
        self.clutter.addItem('Off', 'false')
        self.clutter.addItem('Auto', 'auto')
        self.clutter_save = QPushButton('Save mode')
        self.clutter_save.clicked.connect(self._save_clutter)
        form.addWidget(self.clutter, 0, 1)
        form.addWidget(self.clutter_save, 0, 2)
        self.clutter_result = self._result_label()
        self.restart = QPushButton('Restart radar to apply')
        self.restart.clicked.connect(self._restart_radar)
        self.restart.hide()
        form.addWidget(self.clutter_result, 1, 0, 1, 2)
        form.addWidget(self.restart, 1, 2)
        form.addWidget(QLabel('Pose offset (seconds)'), 2, 0)
        self.pose = QLineEdit(DEFAULTS['POSE_OFFSET_S'])
        self.pose_save = QPushButton('Save & apply')
        self.pose_save.clicked.connect(self._save_pose)
        form.addWidget(self.pose, 2, 1)
        form.addWidget(self.pose_save, 2, 2)
        self.pose_result = self._result_label()
        form.addWidget(self.pose_result, 3, 0, 1, 3)
        layout.addLayout(form)

        layout.addWidget(QLabel('Recording scene presets (read-only)'))
        self.presets = QListWidget()
        self.presets.addItems([f'{p.title} · {p.people} people' for p in PRESETS])
        self.preset_details = self._result_label()
        self.presets.currentRowChanged.connect(self._show_preset)
        self.presets.setCurrentRow(0)
        layout.addWidget(self.presets, 1)
        layout.addWidget(self.preset_details)
        if self.path is None:
            self.clutter_result.setText('Repository not found; local.env cannot be edited.')
        else:
            self._disk(read_settings, (self.path,), self._loaded_settings, self.clutter_result)
        self._refresh_controls()

    @staticmethod
    def _result_label():
        label = QLabel()
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        return label

    def _show_preset(self, index):
        self.preset_details.setText(PRESETS[index].instructions if index >= 0 else '')

    def _disk(self, fn, args, callback, label):
        self.pending = self.executor.submit(fn, *args), callback, label
        self.load_timer.start(25)
        self._refresh_controls()

    def _disk_done(self):
        future, callback, label = self.pending
        if not future.done():
            return
        self.pending = None
        self.load_timer.stop()
        try:
            result = future.result()
        except (OSError, UnicodeError) as exc:
            label.setText(f'Could not update local.env: {exc}')
        else:
            callback(result)
        self._refresh_controls()

    def _loaded_settings(self, settings):
        mode = settings['CLUTTER_REMOVAL']
        self.clutter.setCurrentIndex(self.clutter.findData(mode))
        if self.clutter.currentIndex() < 0:
            self.clutter_result.setText(
                f'Current value: {mode}. Choose Off or Auto to replace it.')
        self.pose.setText(settings['POSE_OFFSET_S'])
        self.loaded = True

    def _refresh_controls(self):
        ready = self.loaded and self.pending is None
        self.clutter_save.setEnabled(ready)
        self.clutter.setEnabled(ready)
        pose_ready = ready and not self.param_job.busy
        self.pose_save.setEnabled(pose_ready)
        self.pose.setEnabled(pose_ready)
        self.restart.setVisible(self.clutter_saved)
        self.restart.setEnabled(not self.clutter_restarting and self.pending is None)

    def _save_clutter(self):
        mode = self.clutter.currentData()
        if mode is None:
            self.clutter_result.setText('Choose Off or Auto.')
            return
        self._disk(write_setting, (self.path, 'CLUTTER_REMOVAL', mode), self._saved_clutter,
                   self.clutter_result)

    def _saved_clutter(self, _):
        self.clutter_saved = True
        self.clutter_result.setText('Saved to local.env. Restart radar to apply.')

    def _restart_radar(self):
        if self.connection.request_action('radar'):
            self.clutter_restarting = True
            self.clutter_result.setText('Restarting radar…')
        else:
            self.clutter_result.setText('Radar restart unavailable. Check the Connection tab.')
        self._refresh_controls()

    def _action_done(self, action, ok, text):
        if action != 'radar' or not self.clutter_restarting:
            return
        self.clutter_restarting = False
        self.clutter_saved = not ok
        self.clutter_result.setText(text)
        self._refresh_controls()

    def _save_pose(self):
        try:
            number = float(self.pose.text())
        except ValueError:
            number = math.nan
        if not math.isfinite(number * 1e9) or abs(number) > POSE_OFFSET_LIMIT_S:
            self.pose_result.setText(
                'Enter a finite pose offset between -5 and 5 seconds, for example -0.06.')
            return
        value = format(Decimal(str(number)), 'f')
        if '.' not in value:
            value += '.0'
        self._disk(write_setting, (self.path, 'POSE_OFFSET_S', value),
                   lambda _: self._apply_pose(value), self.pose_result)

    def _apply_pose(self, value):
        self.pose_result.setText('Saved to local.env. Checking live apply support…')
        self.param_job.run('ros2', ('param', 'describe', DETECTOR_NODE, 'pose_offset_s'),
                           PARAM_TIMEOUT_MS,
                           lambda ok, out, err: self._pose_capability(value, ok, out, err))

    def _pose_capability(self, value, ok, stdout, stderr):
        if not ok or POSE_OFFSET_DESCRIPTION not in stdout:
            self._pose_done(False, '', stderr or 'Live apply is not supported.')
            return
        self.param_job.run('ros2', ('param', 'set', DETECTOR_NODE, 'pose_offset_s', value),
                           PARAM_TIMEOUT_MS, self._pose_done)

    def _pose_done(self, ok, stdout, stderr):
        if ok and 'Set parameter successful' in stdout:
            self.pose_result.setText('Saved to local.env and applied to the live detector.')
        else:
            self.pose_result.setText(
                'Saved to local.env. Restart dashboard to apply (scripts/b2 restart dash).')
            self.pose_result.setToolTip(stderr or stdout)
        self._refresh_controls()

    def shutdown(self):
        self.load_timer.stop()
        self.param_job.shutdown()
        self.executor.shutdown(wait=False, cancel_futures=True)
