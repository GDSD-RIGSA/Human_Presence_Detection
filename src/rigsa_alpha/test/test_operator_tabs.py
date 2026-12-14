"""Connection, Settings and Alerts tabs of the operator panel, with a fake `b2` and fake topics.

A fake scripts/b2 (and a fake `ros2`) in a temporary repo stands in for the field CLI, so the
tabs run their real QProcess code offscreen without ssh, ROS 2 or a B2.
"""
import fcntl
import json
import os
import stat
import struct
import threading
import time

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('rclpy')
pytest.importorskip('python_qt_binding.QtWidgets')
from python_qt_binding.QtTest import QTest  # noqa: E402
from python_qt_binding.QtWidgets import QApplication  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402

from rigsa_alpha import connection_tab  # noqa: E402
from rigsa_alpha.alerts_view import AlertsView  # noqa: E402
from rigsa_alpha.connection_tab import ConnectionTab, session_root  # noqa: E402
from rigsa_alpha.detector_node import POSE_OFFSET_DESCRIPTION  # noqa: E402
from rigsa_alpha.field_recording import PRESETS, RADAR_TOPIC, STATE_TOPIC  # noqa: E402
from rigsa_alpha.settings_tab import SettingsTab, read_settings, write_setting  # noqa: E402


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def until(predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate()


def script(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/bash\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def report(parts=None, checks=None, managed=True):
    """A `b2 status --json` document; every default is healthy."""
    parts = parts or {name: 'running' for name in ('radar', 'link', 'dash')}
    checks = checks if checks is not None else [
        dict(id='ssh_pc4', label='pc4 reachable', ok=True, value='42 ms', hint=''),
        dict(id='tunnel', label='SSH tunnel', ok=False, value='closed',
             hint='Run b2 restart link.'),
        dict(id='clock_offset_pc4', label='pc4 clock', ok=None, value='unknown', hint='Skipped.')]
    return dict(time=1, managed=managed,
                parts={name: dict(state=state, since=None, restarts=0, last_error=None)
                       for name, state in parts.items()},
                checks=checks, settings={})


def process_gone(pid):
    try:
        with open(f'/proc/{pid}/stat') as stream:
            return stream.read().rsplit(')', 1)[1].split()[0] == 'Z'
    except FileNotFoundError:
        return True


@pytest.fixture
def repo(tmp_path):
    """A repository whose scripts/b2 prints status.json and logs every other call to calls.log."""
    script(tmp_path / 'scripts' / 'b2', '''
cd "$(dirname "$0")/.."
if [ "$1" = status ]; then cat status.json; exit "${STATUS_EXIT:-0}"; fi
echo "$*" >> calls.log
[ -f action_sleep ] && sleep "$(cat action_sleep)"
[ -f action_fail ] && { echo "pc4 refused" >&2; exit 1; }
echo "done $*"
''')
    (tmp_path / 'status.json').write_text(json.dumps(report()))
    return tmp_path


def calls(repo):
    path = repo / 'calls.log'
    return path.read_text().splitlines() if path.exists() else []


class FakeRecording:
    state_subscribed = True

    def __init__(self, **rates):
        self.rates = {RADAR_TOPIC: 10.0, '/tf': 20.0, STATE_TOPIC: 50.0, **rates}
        self.last_seen = {RADAR_TOPIC: time.monotonic()}

    def topic_rate(self, topic, now):
        return self.rates.get(topic)


def make_tab(repo, recording=None):
    tab = ConnectionTab(repo, recording or FakeRecording())
    tab.poll_timer.stop()   # tests poll explicitly
    return tab


def settled(tab):
    until(lambda: not tab.status_job.busy)


def by_id(tab):
    return {row['id']: row for row in tab.checks}


def cell(tab, row_id, column):
    index = [row['id'] for row in tab.checks].index(row_id)
    return tab.table.item(index, column).text()


def radar_cloud(tag, offset_s=0.02, stamp_s=1000):
    cloud = PointCloud2(width=1, height=1, point_step=4, row_step=4,
                        fields=[PointField(name='clutter_removal', offset=0,
                                           datatype=PointField.FLOAT32, count=1)],
                        data=struct.pack('<f', tag))
    cloud.header.stamp.sec = stamp_s
    return cloud, int((stamp_s + offset_s) * 1e9)


# ---------------------------------------------------------------------- connection checklist

def test_checklist_merges_cli_checks_with_the_ros_checks_and_colours_each_state(qapp, repo):
    tab = make_tab(repo, FakeRecording(**{STATE_TOPIC: 2.0, '/tf': None}))
    cloud, received = radar_cloud(1.0)
    tab.telemetry.observe(cloud, received)
    settled(tab)
    tab.refresh()

    rows = by_id(tab)
    assert list(rows)[:3] == ['ssh_pc4', 'tunnel', 'clock_offset_pc4']
    assert {'radar_fps', 'pose_rate', 'sportmodestate_rate', 'clutter_mode',
            'stamp_offset'} <= set(rows)
    ok = {key: row['ok'] for key, row in rows.items()}
    assert ok['ssh_pc4'] is True and ok['tunnel'] is False and ok['clock_offset_pc4'] is None
    assert ok['radar_fps'] is True and cell(tab, 'radar_fps', 2) == '10.0 Hz'
    assert ok['sportmodestate_rate'] is False and 'restart the link' in cell(
        tab, 'sportmodestate_rate', 3)
    assert ok['pose_rate'] is None and cell(tab, 'pose_rate', 2) == 'Waiting'
    assert ok['clutter_mode'] is True and cell(tab, 'clutter_mode', 2) == 'On'
    assert ok['stamp_offset'] is True and cell(tab, 'stamp_offset', 2) == '+0.020 s'
    assert [cell(tab, key, 0) for key in ('ssh_pc4', 'tunnel', 'clock_offset_pc4')] == [
        'PASS', 'FAIL', '—']
    assert cell(tab, 'tunnel', 3) == 'Run b2 restart link.'
    assert tab.parts_label.text() == 'radar: running  ·  link: running  ·  dash: running'
    tab.shutdown()


@pytest.mark.parametrize('tag, text, ok', [
    (0.0, 'Off', True), (0.5, 'Unconfirmed / switching', False), (None, 'Unknown', None)])
def test_clutter_mode_reads_the_tag_on_the_clouds_and_unknown_when_missing(
        qapp, repo, tag, text, ok):
    tab = make_tab(repo)
    cloud, received = radar_cloud(0.0 if tag is None else tag)
    if tag is None:
        cloud.fields = []
    tab.telemetry.observe(cloud, received)
    tab.refresh()
    row = by_id(tab)['clutter_mode']
    assert (row['value'], row['ok']) == (text, ok)
    tab.shutdown()


def test_stamp_offset_fails_when_the_clock_is_far_off(qapp, repo):
    tab = make_tab(repo)
    cloud, received = radar_cloud(1.0, offset_s=-3.2)
    tab.telemetry.observe(cloud, received)
    tab.refresh()
    row = by_id(tab)['stamp_offset']
    assert row['ok'] is False and row['value'] == '-3.200 s' and 'pc4 clock' in row['hint']
    tab.shutdown()


def test_missing_cli_is_a_red_item_and_the_ros_checks_still_show(qapp, tmp_path):
    tab = make_tab(tmp_path)   # no scripts/b2 in this directory
    until(lambda: tab.cli_error)
    row = by_id(tab)['b2_status']
    assert row['ok'] is False and row['value']
    assert 'radar_fps' in by_id(tab)
    assert tab.parts_label.text() == 'B2 session status unavailable'
    assert not tab.start_button.isEnabled() and not tab.radar_button.isEnabled()
    tab.shutdown()


def test_no_repository_is_a_red_item_without_starting_anything(qapp):
    tab = ConnectionTab(None, FakeRecording())
    assert by_id(tab)['b2_status']['ok'] is False
    assert not tab.status_job.busy
    tab.shutdown()


def test_failing_cli_shows_its_error(qapp, repo, monkeypatch):
    monkeypatch.setenv('STATUS_EXIT', '3')
    (repo / 'status.json').write_text('')
    tab = make_tab(repo)
    settled(tab)
    row = by_id(tab)['b2_status']
    assert row['ok'] is False and 'code 3' in row['value']
    tab.shutdown()


@pytest.mark.parametrize('document', ['not json', '{"parts": {}}', json.dumps(
    dict(parts={}, checks=[dict(id='x', label='X', ok='yes', value='', hint='')]))])
def test_malformed_status_is_a_red_item(qapp, repo, document):
    (repo / 'status.json').write_text(document)
    tab = make_tab(repo)
    settled(tab)
    row = by_id(tab)['b2_status']
    assert row['ok'] is False and row['value'].startswith('Invalid status JSON')
    tab.shutdown()


def test_status_that_hangs_times_out_without_blocking_the_event_loop(qapp, repo, monkeypatch):
    script(repo / 'scripts' / 'b2', 'exec sleep 10\n')
    monkeypatch.setattr(connection_tab, 'STATUS_TIMEOUT_MS', 300)
    started = time.monotonic()
    tab = make_tab(repo)
    assert time.monotonic() - started < 0.25   # construction does not wait for the CLI
    assert tab.status_job.busy
    until(lambda: tab.cli_error)
    assert 'Timed out' in by_id(tab)['b2_status']['value']
    assert time.monotonic() - started < 3
    tab.shutdown()


def test_polling_does_not_stack_status_commands(qapp, repo):
    script(repo / 'scripts' / 'b2', 'echo x >> "$(dirname "$0")/../runs.log"; sleep 0.3; '
           'cat "$(dirname "$0")/../status.json"\n')
    tab = make_tab(repo)
    for _ in range(4):
        tab.poll()
    settled(tab)
    assert (repo / 'runs.log').read_text().count('x') == 1
    tab.shutdown()


# ----------------------------------------------------------------------------- banner

@pytest.mark.parametrize('parts, radar_rate, shown', [
    (dict(radar='running', link='running'), 10.0, False),
    (dict(radar='reconnecting', link='running'), 10.0, True),
    (dict(radar='running', link='reconnecting'), 10.0, True),
    (dict(radar='running', link='running'), 0.0, True),
    (dict(radar='stopped', link='stopped'), 0.0, False),   # not started: nothing to degrade
    (dict(radar='running', link='running'), None, False)])   # no sample yet
def test_degraded_banner_shows_for_reconnecting_parts_or_silent_radar_with_the_link_up(
        qapp, repo, parts, radar_rate, shown):
    (repo / 'status.json').write_text(json.dumps(report(parts, checks=[])))
    tab = make_tab(repo, FakeRecording(**{RADAR_TOPIC: radar_rate}))
    settled(tab)
    assert tab.banner.isHidden() is not shown
    assert tab.banner.text() == 'Radar degraded / reconnecting'
    tab.shutdown()


def test_banner_clears_when_the_session_recovers(qapp, repo):
    (repo / 'status.json').write_text(json.dumps(report(dict(radar='reconnecting'), checks=[])))
    tab = make_tab(repo)
    settled(tab)
    assert not tab.banner.isHidden()
    (repo / 'status.json').write_text(json.dumps(report(checks=[])))
    tab.poll()
    settled(tab)
    assert tab.banner.isHidden()
    tab.shutdown()


# ---------------------------------------------------------------------------- buttons

def test_buttons_follow_the_session_state(qapp, repo):
    (repo / 'status.json').write_text(json.dumps(
        report(dict(radar='stopped', link='stopped', dash='stopped'), checks=[], managed=False)))
    tab = make_tab(repo)
    settled(tab)
    assert tab.start_button.isEnabled()
    assert not tab.radar_button.isEnabled() and not tab.link_button.isEnabled()   # no session yet
    (repo / 'status.json').write_text(json.dumps(report(checks=[])))
    tab.poll()
    settled(tab)
    assert not tab.start_button.isEnabled()
    assert tab.radar_button.isEnabled() and tab.link_button.isEnabled()
    tab.shutdown()


@pytest.mark.parametrize('button, command', [
    ('start_button', 'up --no-panel'), ('radar_button', 'restart radar'),
    ('link_button', 'restart link')])
def test_buttons_run_their_command_and_show_the_result(qapp, repo, button, command):
    (repo / 'status.json').write_text(json.dumps(
        report(dict(radar='stopped', link='stopped', dash='stopped'), checks=[],
               managed=button != 'start_button')))
    tab = make_tab(repo)
    settled(tab)
    finished = []
    tab.action_completed.connect(lambda *args: finished.append(args))
    getattr(tab, button).click()
    until(lambda: finished)
    assert calls(repo) == [command]
    assert tab.result.text() == f'b2 {command}: completed · done {command}'
    assert finished[0][1] is True
    tab.shutdown()


def test_a_slow_action_does_not_block_and_locks_the_other_buttons(qapp, repo):
    (repo / 'action_sleep').write_text('0.6')
    tab = make_tab(repo)
    settled(tab)
    started = time.monotonic()
    tab.radar_button.click()
    assert time.monotonic() - started < 0.3
    assert 'in progress' in tab.result.text()
    assert not tab.radar_button.isEnabled() and not tab.link_button.isEnabled()
    assert tab.request_action('link') is False   # no second command while one runs
    until(lambda: 'completed' in tab.result.text())
    assert calls(repo) == ['restart radar']
    until(lambda: tab.radar_button.isEnabled())
    tab.shutdown()


def test_the_panel_starts_the_cli_through_bash_so_a_missing_executable_bit_is_fine(qapp, repo):
    cli = repo / 'scripts' / 'b2'
    cli.chmod(0o644)
    tab = make_tab(repo)
    settled(tab)
    assert tab.snapshot is not None
    tab.radar_button.click()
    until(lambda: 'completed' in tab.result.text())
    assert calls(repo) == ['restart radar']
    tab.shutdown()


HANGING_CLI = '''
root="$(dirname "$0")/.."
if [ "$1" = status ]; then cat "$root/status.json"; exit; fi
sleep 60 &
echo $! > "$root/child.pid"
wait
'''


def hanging_action(repo, spin_events=True):
    """Click Restart radar on a CLI that leaves a child running; returns (tab, child pid).

    spin_events=False waits for the child without running the Qt event loop, like a panel closed
    right after the command started (QProcess has not delivered `started` yet).
    """
    script(repo / 'scripts' / 'b2', HANGING_CLI)
    tab = make_tab(repo)
    settled(tab)
    tab.radar_button.click()

    def child_started():
        return (repo / 'child.pid').exists() and (repo / 'child.pid').read_text().strip()
    if spin_events:
        until(child_started)
    else:
        deadline = time.monotonic() + 5
        while not child_started() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert child_started()
    return tab, int((repo / 'child.pid').read_text())


def test_a_timed_out_action_stops_what_the_command_started(qapp, repo, monkeypatch):
    monkeypatch.setattr(connection_tab, 'ACTION_TIMEOUT_MS', 300)
    tab, child = hanging_action(repo)
    try:
        until(lambda: 'Timed out' in tab.result.text(), seconds=10)
        until(lambda: process_gone(child))
    finally:
        if not process_gone(child):
            os.kill(child, 9)
        tab.shutdown()


def test_closing_the_panel_stops_what_a_running_command_started(qapp, repo):
    tab, child = hanging_action(repo, spin_events=False)
    try:
        tab.shutdown()
        until(lambda: process_gone(child))
    finally:
        if not process_gone(child):
            os.kill(child, 9)


def test_a_failed_action_shows_the_error_and_the_full_output(qapp, repo):
    (repo / 'action_fail').write_text('')
    tab = make_tab(repo)
    settled(tab)
    tab.link_button.click()
    until(lambda: 'failed' in tab.result.text())
    assert tab.result.text() == 'b2 restart link: failed · pc4 refused'
    assert 'pc4 refused' in tab.result.toolTip()
    tab.shutdown()


# ---------------------------------------------------------------------------- settings

def settings_tab_for(repo, tab=None):
    tab = tab or make_tab(repo)
    settings = SettingsTab(repo, tab)
    until(lambda: settings.loaded)
    return tab, settings


def test_write_setting_changes_only_its_own_line(tmp_path):
    env = tmp_path / 'local.env'
    env.write_bytes(b'# field notes\r\nBAG_DIR=/data bags\r\n'
                    b'export CLUTTER_REMOVAL=false  # pc4\r\n'
                    b'POSE_OFFSET_S="-0.06"\r\nDASH_ARGS="x:=1"')
    env.chmod(0o640)
    write_setting(env, 'CLUTTER_REMOVAL', 'auto')
    write_setting(env, 'POSE_OFFSET_S', '-0.08')
    assert env.read_bytes() == (b'# field notes\r\nBAG_DIR=/data bags\r\n'
                                b'export CLUTTER_REMOVAL=auto  # pc4\r\n'
                                b'POSE_OFFSET_S=-0.08\r\nDASH_ARGS="x:=1"')
    assert env.stat().st_mode & 0o777 == 0o640
    assert read_settings(env) == dict(CLUTTER_REMOVAL='auto', POSE_OFFSET_S='-0.08')


def test_write_setting_creates_or_appends(tmp_path):
    env = tmp_path / 'local.env'
    write_setting(env, 'POSE_OFFSET_S', '0.1')
    assert env.read_text() == 'POSE_OFFSET_S=0.1\n'
    env.write_text('BAG_DIR=/x')
    write_setting(env, 'CLUTTER_REMOVAL', 'false')
    assert env.read_text() == 'BAG_DIR=/x\nCLUTTER_REMOVAL=false\n'


def test_write_setting_follows_a_symlinked_local_env(tmp_path):
    target = tmp_path / 'shared' / 'local.env'
    target.parent.mkdir()
    target.write_text('BAG_DIR=/x\n')
    link = tmp_path / 'local.env'
    link.symlink_to(target)
    write_setting(link, 'CLUTTER_REMOVAL', 'auto')
    assert link.is_symlink()
    assert target.read_text() == 'BAG_DIR=/x\nCLUTTER_REMOVAL=auto\n'


def test_write_setting_waits_for_the_lock_that_scripts_b2_set_takes(tmp_path):
    target = tmp_path / 'shared' / 'local.env'
    target.parent.mkdir()
    target.write_text('BAG_DIR=/x\n')
    link = tmp_path / 'local.env'
    link.symlink_to(target)
    with open(f'{target}.lock', 'a') as lock:   # b2_settings.py locks the real file's sidecar
        fcntl.flock(lock, fcntl.LOCK_EX)
        writer = threading.Thread(target=write_setting, args=(link, 'CLUTTER_REMOVAL', 'auto'))
        writer.start()
        writer.join(0.5)
        assert writer.is_alive() and target.read_text() == 'BAG_DIR=/x\n'
    writer.join(5)
    assert not writer.is_alive()
    assert target.read_text() == 'BAG_DIR=/x\nCLUTTER_REMOVAL=auto\n'


def test_read_settings_defaults_without_a_file(tmp_path, monkeypatch):
    monkeypatch.delenv('CLUTTER_REMOVAL', raising=False)
    monkeypatch.delenv('POSE_OFFSET_S', raising=False)
    assert read_settings(tmp_path / 'absent.env') == dict(CLUTTER_REMOVAL='false',
                                                          POSE_OFFSET_S='-0.06')


def test_clutter_setting_round_trips_and_offers_the_radar_restart(qapp, repo):
    env = repo / 'local.env'
    env.write_text('# my radar\nBAG_DIR=/data\nCLUTTER_REMOVAL=false\n')
    tab, settings = settings_tab_for(repo)
    assert settings.clutter.currentData() == 'false'
    assert settings.restart.isHidden()

    settings.clutter.setCurrentIndex(settings.clutter.findData('auto'))
    settings.clutter_save.click()
    until(lambda: not settings.restart.isHidden())
    assert env.read_text() == '# my radar\nBAG_DIR=/data\nCLUTTER_REMOVAL=auto\n'
    assert 'Restart radar to apply' in settings.clutter_result.text()
    assert calls(repo) == []   # saving alone does not restart anything

    settings.restart.click()
    until(lambda: 'completed' in settings.clutter_result.text())
    assert calls(repo) == ['restart radar']
    assert settings.restart.isHidden()
    _, reopened = settings_tab_for(repo)
    assert reopened.clutter.currentData() == 'auto'
    reopened.shutdown()
    settings.shutdown()
    tab.shutdown()


def test_failed_radar_restart_keeps_the_button(qapp, repo):
    (repo / 'action_fail').write_text('')
    tab, settings = settings_tab_for(repo)
    settings.clutter_save.click()
    until(lambda: not settings.restart.isHidden())
    settings.restart.click()
    until(lambda: 'failed' in settings.clutter_result.text())
    assert not settings.restart.isHidden() and settings.restart.isEnabled()
    settings.shutdown()
    tab.shutdown()


def fake_ros2(tmp_path, monkeypatch, describe=True):
    log = tmp_path / 'ros2.log'
    script(tmp_path / 'bin' / 'ros2', f'''
echo "$*" >> {log}
if [ "$2" = describe ]; then echo "{POSE_OFFSET_DESCRIPTION if describe else 'old node'}"; fi
if [ "$2" = set ]; then echo "Set parameter successful"; fi
''')
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}{os.pathsep}{os.environ["PATH"]}')
    return log


def test_pose_offset_is_saved_and_applied_live_through_the_detector_parameter(
        qapp, repo, tmp_path_factory, monkeypatch):
    log = fake_ros2(tmp_path_factory.mktemp('ros'), monkeypatch)
    tab, settings = settings_tab_for(repo)
    assert settings.pose.text() == '-0.06'
    settings.pose.setText('-0.08')
    settings.pose_save.click()
    until(lambda: 'applied to the live detector' in settings.pose_result.text())
    assert (repo / 'local.env').read_text() == 'POSE_OFFSET_S=-0.08\n'
    assert log.read_text().splitlines() == [
        'param describe /rigsa_detector pose_offset_s',
        'param set /rigsa_detector pose_offset_s -0.08']
    settings.shutdown()
    tab.shutdown()


def test_pose_offset_asks_for_a_dashboard_restart_when_live_apply_is_unavailable(
        qapp, repo, tmp_path_factory, monkeypatch):
    log = fake_ros2(tmp_path_factory.mktemp('ros'), monkeypatch, describe=False)
    tab, settings = settings_tab_for(repo)
    settings.pose.setText('0.05')
    settings.pose_save.click()
    until(lambda: 'Restart dashboard' in settings.pose_result.text())
    assert (repo / 'local.env').read_text() == 'POSE_OFFSET_S=0.05\n'
    assert 'param set' not in log.read_text()   # an old detector is not poked
    settings.shutdown()
    tab.shutdown()


def test_pose_offset_asks_for_a_dashboard_restart_without_ros2(qapp, repo, monkeypatch):
    monkeypatch.setenv('PATH', str(repo))   # no ros2 anywhere
    tab, settings = settings_tab_for(repo)
    settings.pose.setText('0.05')
    settings.pose_save.click()
    until(lambda: 'Restart dashboard' in settings.pose_result.text())
    assert (repo / 'local.env').read_text() == 'POSE_OFFSET_S=0.05\n'
    settings.shutdown()
    tab.shutdown()


@pytest.mark.parametrize('text', ['abc', '', 'nan', 'inf', '1e300', '5.01', '-100', '1e8'])
def test_pose_offset_rejects_values_that_are_not_finite_seconds(qapp, repo, text):
    tab, settings = settings_tab_for(repo)
    settings.pose.setText(text)
    settings.pose_save.click()
    assert 'finite pose offset' in settings.pose_result.text()
    assert not (repo / 'local.env').exists()
    settings.shutdown()
    tab.shutdown()


@pytest.mark.parametrize('text', ['5', '-5'])
def test_pose_offset_accepts_the_limits_of_the_cli_range(qapp, repo, monkeypatch, text):
    monkeypatch.setenv('PATH', str(repo))   # no ros2: only the saved value matters
    tab, settings = settings_tab_for(repo)
    settings.pose.setText(text)
    settings.pose_save.click()
    until(lambda: 'Restart dashboard' in settings.pose_result.text())
    assert (repo / 'local.env').read_text() == f'POSE_OFFSET_S={text}.0\n'
    settings.shutdown()
    tab.shutdown()


def test_settings_lists_every_recording_preset_read_only(qapp, repo):
    tab, settings = settings_tab_for(repo)
    assert settings.presets.count() == len(PRESETS)
    assert settings.preset_details.text() == PRESETS[0].instructions
    settings.presets.setCurrentRow(2)
    assert settings.preset_details.text() == PRESETS[2].instructions
    settings.shutdown()
    tab.shutdown()


def test_settings_without_a_repository_cannot_edit(qapp):
    tab = ConnectionTab(None, FakeRecording())
    settings = SettingsTab(None, tab)
    assert not settings.clutter_save.isEnabled() and not settings.pose_save.isEnabled()
    assert 'local.env cannot be edited' in settings.clutter_result.text()
    settings.shutdown()
    tab.shutdown()


def test_session_root_prefers_the_environment_then_the_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv('RIGSA_REPO', str(tmp_path))
    assert session_root() == tmp_path.resolve()
    monkeypatch.delenv('RIGSA_REPO')
    root = session_root()
    assert root is None or (root / 'scripts' / 'b2').is_file() or (
        root / 'scripts' / 'b2_session.sh').is_file()


# ------------------------------------------------------------------------------ alerts

def person(event, track='P1', **kw):
    row = dict(event=event, track=track, distance=3.04, bearing_deg=20.0, state='new',
               last_seen=99.0, motion='moving')
    row.update(kw)
    return row


@pytest.fixture
def alerts(qapp, monkeypatch):
    beeps, acked = [], []
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: beeps.append(1)))
    view = AlertsView(lambda events: acked.append(events))
    view.beeps, view.acked = beeps, acked
    return view


def texts(view):
    return [[view.table.item(i, j).text() for j in range(6)]
            for i in range(view.table.rowCount())]


def test_alert_list_shows_each_person_with_distance_bearing_age_and_motion(alerts):
    alerts.on_tracks([person(1, distance=3.04, bearing_deg=20.0, last_seen=99.5),
                      person(2, 'P7', distance=None, bearing_deg=-5.0, motion='static',
                             last_seen=98.0)], 100.0, now=10.0)
    alerts.refresh(10.5)
    assert alerts.status.text() == '2 live people'
    assert texts(alerts) == [['P1', '3.0 m', '20° left', '1.0 s ago', 'Moving', 'NEW'],
                             ['P7', '—', '5° right', '2.5 s ago', 'Held', 'NEW']]


def test_rows_update_in_place_and_leave_when_tracks_go_stale(alerts):
    alerts.on_tracks([person(1)], 100.0, now=10.0)
    alerts.refresh(10.0)
    alerts.on_tracks([person(1, distance=2.0, last_seen=100.5)], 100.5, now=10.5)
    alerts.refresh(10.5)
    assert texts(alerts) == [['P1', '2.0 m', '20° left', '0.0 s ago', 'Moving', 'NEW']]
    alerts.refresh(14.0)
    assert alerts.table.rowCount() == 0 and alerts.status.text() == 'Track feed stale'
    alerts.on_tracks([], 101.0, now=14.0)
    alerts.refresh(14.0)
    assert alerts.status.text() == 'No confirmed people'


def test_new_alert_is_highlighted_and_beeps_once_until_muted(alerts):
    alerts.on_alert(dict(event=5, track='P5', distance=2.0, bearing_deg=0.0), now=1.0)
    alerts.on_alert(dict(event=5, track='P5', distance=2.0, bearing_deg=0.0), now=1.1)
    assert alerts.beeps == [1]
    assert alerts.table.item(0, 0).background().color().name() == '#ffe09a'
    assert texts(alerts) == [['P5', '2.0 m', '0°', '0.0 s ago', '—', 'NEW']]

    alerts.mute.setChecked(True)
    alerts.on_alert(dict(event=6, track='P6'), now=2.0)
    assert alerts.beeps == [1]
    assert alerts.table.rowCount() == 2


def test_an_alert_already_handled_elsewhere_stays_quiet(alerts):
    alerts.set_state(8, 'ack')
    alerts.on_alert(dict(event=8, track='P8'), now=1.0)
    assert alerts.beeps == []
    assert texts(alerts)[0][5] == 'Acknowledged'


def test_alert_row_hands_over_to_the_track_row_without_a_duplicate(alerts):
    alerts.on_alert(dict(event=4, track='P4', distance=5.0), now=1.0)
    alerts.on_tracks([person(4, 'P4')], 100.0, now=1.2)
    alerts.refresh(1.2)
    assert alerts.table.rowCount() == 1 and alerts.pending == {}


def test_acknowledge_selected_and_ack_all_report_only_unhandled_events(alerts):
    alerts.on_tracks([person(1), person(2, 'P2'), person(3, 'P3', state='ack')], 100.0, now=1.0)
    alerts.refresh(1.0)
    assert not alerts.ack_button.isEnabled() and alerts.ack_all_button.isEnabled()
    alerts.table.selectRow(1)
    assert alerts.ack_button.isEnabled()
    alerts.ack_button.click()
    assert alerts.acked == [(2,)]
    alerts.ack_all_button.click()
    assert alerts.acked[1] == (1, 2)   # ack-all ignores the already acknowledged event 3
    alerts.table.selectRow(2)
    assert not alerts.ack_button.isEnabled()


def test_ack_state_and_selection_survive_track_updates(alerts):
    alerts.on_tracks([person(1), person(2, 'P2')], 100.0, now=1.0)
    alerts.refresh(1.0)
    alerts.table.selectRow(1)
    alerts.set_state(2, 'ack')
    # The detector keeps reporting 'new' until it has processed the ack.
    for step in range(1, 4):
        alerts.on_tracks([person(1), person(2, 'P2')], 100.0 + step, now=1.0 + step * 0.1)
        alerts.refresh(1.0 + step * 0.1)
        assert [row[5] for row in texts(alerts)] == ['NEW', 'Acknowledged']
        assert alerts.table.item(1, 0).background().color().name() != '#ffe09a'
        assert alerts._selected() == 2
    alerts.on_tracks([person(2, 'P2', state='ack')], 105.0, now=1.5)
    alerts.refresh(1.5)
    assert texts(alerts)[0][5] == 'Acknowledged'


def test_false_alarm_state_is_shown_and_reset_clears_everything(alerts):
    alerts.on_tracks([person(1, state='false_alarm')], 100.0, now=1.0)
    alerts.refresh(1.0)
    assert texts(alerts)[0][5] == 'False alarm'
    alerts.reset(2.0)
    assert alerts.table.rowCount() == 0 and not alerts.handled
    assert alerts.status.text() == 'Waiting for live people tracks'
