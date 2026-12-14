"""Run short-lived operator commands without waiting in the Qt event loop."""

import os
import signal

from python_qt_binding.QtCore import QProcess, QTimer, QObject

KILL_GRACE_MS = 10_000
SHUTDOWN_WAIT_MS = 2_000


class PanelProcess(QObject):
    """One command at a time, in a process group of its own.

    QProcess on Qt 5 has no pre-exec hook, so the command is started through `setsid`
    (which execs in place: the QProcess PID is the group ID). A timeout or shutdown then
    signals the whole group, so an ssh, sleep or helper started by the command goes too.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._timeout)
        self.grace = QTimer(self)
        self.grace.setSingleShot(True)
        self.grace.timeout.connect(lambda: self._signal_group(signal.SIGKILL))
        self.callback = None
        self.timeout_ms = 0
        self.timed_out = False
        self.group = 0

    @property
    def busy(self):
        return self.callback is not None

    def run(self, program, args, timeout_ms, callback):
        self.callback = callback
        self.timeout_ms = timeout_ms
        self.timed_out = False
        self.group = 0
        self.timer.start(timeout_ms)
        self.process.start('setsid', [str(program), *map(str, args)])
        # The PID exists as soon as start() returns; waiting for `started` (delivered by the
        # event loop) would leave a window where a timeout or shutdown finds no group.
        self.group = self.process.processId()

    def _signal_group(self, sig):
        """Signal the command's group; False when there is no such group any more."""
        if not self.group:
            return False
        try:
            os.killpg(self.group, sig)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def _finished(self, code, status):
        stdout = bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace').strip()
        stderr = bytes(self.process.readAllStandardError()).decode('utf-8', 'replace').strip()
        ok = code == 0 and status == QProcess.NormalExit
        if self.timed_out:
            self._signal_group(signal.SIGKILL)   # whatever ignored TERM
            ok, stderr = False, f'Timed out after {self.timeout_ms / 1000:g} s'
        elif not ok and not (stdout or stderr):
            stderr = f'Process exited with code {code}'
        self._complete(ok, stdout, stderr)

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self._complete(False, '', self.process.errorString())

    def _timeout(self):
        self.timed_out = True
        if self._signal_group(signal.SIGTERM):
            self.grace.start(KILL_GRACE_MS)
        else:
            self.process.kill()

    def _complete(self, ok, stdout, stderr):
        self.timer.stop()
        self.grace.stop()
        callback, self.callback = self.callback, None
        if callback is not None:
            callback(ok, stdout, stderr)

    def shutdown(self):
        """Ask the group to stop and give it a moment: QProcess kills its child when destroyed."""
        self.callback = None
        self.timer.stop()
        self.grace.stop()
        if self.process.state() == QProcess.NotRunning:
            return
        if self._signal_group(signal.SIGTERM):
            if self.process.waitForFinished(SHUTDOWN_WAIT_MS):
                return
            self._signal_group(signal.SIGKILL)
        self.process.kill()
