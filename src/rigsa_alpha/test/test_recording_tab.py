"""Field recording UI without a B2, plus one real Humble recorder smoke test."""

import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime
from types import SimpleNamespace

import pytest
import yaml

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('rclpy')
pytest.importorskip('python_qt_binding.QtWidgets')
import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from python_qt_binding.QtCore import QProcess  # noqa: E402
from python_qt_binding.QtTest import QTest  # noqa: E402
from python_qt_binding.QtWidgets import QApplication  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from test_replay_walk import write_walk_bag  # noqa: E402

from replay_walk import load_truth, mark_command, truth_marks  # noqa: E402
from rigsa_alpha import recording_tab  # noqa: E402
from rigsa_alpha.field_recording import RADAR_TOPIC, VELOCITY_TOPIC, scan_recordings  # noqa: E402
from rigsa_alpha.operator_panel import OperatorPanel  # noqa: E402
from rigsa_alpha.recording_tab import RecordingTab  # noqa: E402


class Event:
    callback = None

    def connect(self, callback):
        self.callback = callback

    def emit(self, *args):
        if self.callback is not None:
            self.callback(*args)


class FakeProcess:
    def __init__(self, pid):
        self.pid = pid
        self.started, self.finished = Event(), Event()
        self.readyReadStandardOutput, self.errorOccurred = Event(), Event()
        self.command = None
        self.env = None

    def start(self, program, args):
        self.command = program, args
        self.started.emit()

    def normal_exit(self):
        self.finished.emit(0, QProcess.NormalExit)

    def setProcessChannelMode(self, _):
        pass

    def setProcessEnvironment(self, env):
        self.env = env

    def readAllStandardOutput(self):
        return b''

    def processId(self):
        return self.pid

    def state(self):
        return QProcess.Running

    def deleteLater(self):
        pass


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def fake_tab(qapp, tmp_path, monkeypatch):
    sent, procs, signals = [], [], []
    node = SimpleNamespace(create_publisher=lambda *a: SimpleNamespace(publish=sent.append),
                           create_subscription=lambda *a: None)

    def factory(_):
        proc = FakeProcess(100 + len(procs))
        procs.append(proc)
        return proc

    monkeypatch.setattr(recording_tab.os, 'kill', lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(recording_tab.time, 'time_ns', lambda: 1_000_000_000_000)
    tab = RecordingTab(node, root=tmp_path, raw=True, process_factory=factory)
    yield tab, sent, procs, signals
    tab.shutdown()


def until(predicate, seconds=4):
    deadline = time.monotonic() + seconds
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert predicate()


def test_preset_recording_stops_both_bags_and_replays_its_marks(fake_tab, tmp_path, monkeypatch):
    pytest.importorskip('rosbag2_py')
    tab, sent, procs, signals = fake_tab
    monkeypatch.setenv('BRIDGE_DOMAIN', '51')
    idx = tab.presets.findText('Cross behind')
    assert idx > 0
    tab.presets.setCurrentIndex(idx)
    assert tab.scene_name.text() == 'cross_behind'
    assert 'second crosses behind' in tab.instructions.text()
    assert 'Suggested people: 2' in tab.instructions.text()

    tab.start_button.click()
    bag = tab.bag
    assert bag.parent == tmp_path
    datetime.strptime(bag.name.removesuffix('_cross_behind'), '%Y%m%d_%H%M%S')
    raw = tmp_path / 'raw' / f'{bag.name}_raw'
    assert procs[0].command == (sys.executable, [
        '-m', 'rigsa_alpha.field_recording', 'exec-recorder', str(os.getpid()),
        'bag', 'record', '-o', str(bag), '/radar/live_points', '/tf', '/tf_static', '/alerts',
        '/scene_mark', '/b2/base_velocity', '/sportmodestate'])
    assert procs[1].command[1][4:] == ['bag', 'record', '-o', str(raw), '/sportmodestate']
    assert procs[1].env.value('ROS_DOMAIN_ID') == '51'
    write_walk_bag(str(bag), seconds=0.4)

    monkeypatch.setattr(recording_tab.time, 'time_ns', lambda: 1_000_525_000_000)
    for key in ('people 0', 'people 1', 'people 2', 'people 3+', 'person entering',
                'person crossing', 'B2 walking', 'B2 parked'):
        tab.mark_buttons[key].click()
    tab.note.setText('  person   alice  5 1 ')
    tab.note_button.click()
    labels = ['people 0', 'people 1', 'people 2', 'people 3', 'person entering',
              'person crossing', 'B2 walking', 'B2 parked', 'person alice 5 1']
    assert json.loads(sent[0].data) == {'t': 1000.0, 'label': 'scene cross_behind'}
    assert [json.loads(msg.data) for msg in sent[1:]] == [
        {'t': 1000.525, 'label': label} for label in labels]
    assert tab.marks.item(4).text().endswith('people 3')
    assert mark_command(json.loads(sent[4].data)['label']) == ('people', 3)

    tab.stop_button.click()
    assert signals == [(100, signal.SIGINT), (101, signal.SIGINT)]
    procs[0].normal_exit()
    assert tab.busy and not (bag / 'truth.yaml').exists()
    procs[1].normal_exit()
    until(lambda: not tab.busy)
    truth = load_truth(bag / 'truth.yaml')
    assert truth['people'] == 3
    assert truth_marks(SimpleNamespace(marks=[(0.0, 'duplicate')]), truth) == (
        [(-0.025, 'scene cross_behind')] + sorted((0.5, label) for label in labels))
    assert str(bag) in tab.status.text() and 'labels saved' in tab.status.text()


def test_recording_history_reads_metadata_and_scores_only_selected_bag(fake_tab, tmp_path):
    tab, _, procs, _ = fake_tab
    bag = tmp_path / '20261213_100000_abreast'
    bag.mkdir()
    (tmp_path / 'unfinished').mkdir()
    (bag / 'metadata.yaml').write_text(yaml.safe_dump({'rosbag2_bagfile_information': {
        'starting_time': {'nanoseconds_since_epoch': 1_768_000_000_000_000_000},
        'duration': {'nanoseconds': 3_500_000_000}}}), encoding='utf-8')
    (bag / 'truth.yaml').write_text('people: 2\n', encoding='utf-8')
    (bag / 'test.db3').write_bytes(bytes(1024))
    [saved] = scan_recordings(tmp_path)
    assert saved.path == bag and saved.duration_s == 3.5 and saved.people == 2
    assert saved.size == sum(p.stat().st_size for p in bag.iterdir())
    tab.refresh_history()
    until(lambda: tab.table.rowCount() == 1)
    assert tab.table.item(0, 0).text() == bag.name
    assert tab.table.item(0, 2).text() == '3.5 s'
    assert tab.table.item(0, 4).text() == '2'
    tab.table.selectRow(0)
    tab.check_button.click()
    assert procs[-1].command[1][-1] == str(bag)
    procs[-1].normal_exit()
    tab.score_button.click()
    assert procs[-1].command[1][-4:] == ['--bag', str(bag), '--rooms', '']
    procs[-1].normal_exit()


def test_pose_health_requires_base_link_and_detects_stale_streams(fake_tab, monkeypatch):
    tab, _, _, _ = fake_tab
    now = [100.0]
    monkeypatch.setattr(recording_tab.time, 'monotonic', lambda: now[0])
    tab.on_tf(TFMessage(transforms=[TransformStamped(child_frame_id='radar_link')]))
    tab.tick()
    assert 'Pose /tf (base_link) missing' in tab.warning.text()
    tab.on_tf(TFMessage(transforms=[TransformStamped(
        header=Header(frame_id='map'), child_frame_id='base_link')]))
    tab.observe(RADAR_TOPIC)
    tab.observe(VELOCITY_TOPIC)
    tab.tick()
    assert tab.warning.text() == ''
    now[0] += 2.0
    tab.tick()
    assert all(f'{name} stale' in tab.warning.text() for name in (
        '/radar/live_points', '/tf (base_link)', '/b2/base_velocity'))


@pytest.mark.skipif(sys.platform != 'linux' or not shutil.which('ros2'), reason='needs ros2 bag')
def test_closing_panel_waits_for_real_recorder_to_flush_live_clouds(qapp, tmp_path, monkeypatch):
    pytest.importorskip('rosbag2_py')
    monkeypatch.setenv('ROS_DOMAIN_ID', str(100 + os.getpid() % 80))
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    # Exercise creation of a new output root, not just writing into an existing directory.
    root = tmp_path / 'new bag root'
    monkeypatch.setenv('BAG_DIR', str(root))
    monkeypatch.setenv('RECORD_RAW_STATE', '0')
    context = rclpy.Context()
    rclpy.init(context=context)
    node = rclpy.create_node('recording_tab_test', context=context)
    pub = node.create_publisher(PointCloud2, RADAR_TOPIC, 10)
    panel = OperatorPanel(node, None, 'test', real_b2=True)
    tab = panel.recording
    try:
        panel.show()
        panel.views.setCurrentWidget(tab)
        tab.scene_name.setText('live')
        tab.start_button.click()
        # The panel subscribes too; wait for its recorder to join.
        until(lambda: pub.get_subscription_count() > 1 or not tab.busy, seconds=7)
        assert tab.busy, tab.status.text()
        bag = tab.bag
        for _ in range(12):
            cloud = PointCloud2()
            cloud.header.stamp = node.get_clock().now().to_msg()
            pub.publish(cloud)
            QTest.qWait(90)
        tab.mark_buttons['people 1'].click()
        assert not panel.close()
        assert panel.isVisible()
        until(lambda: not panel.isVisible())
        [saved] = scan_recordings(root)
        assert saved.path == bag and saved.duration_s >= 0.8
        truth = load_truth(bag / 'truth.yaml')
        assert truth['people'] == 1 and not truth['bag_marks']
        at, mark = next((t, label) for t, label in truth['marks'] if label == 'people 1')
        assert mark == 'people 1' and 0.8 < at < 2.0
        assert 'labels saved' in tab.status.text()
    finally:
        panel.close()
        until(lambda: not tab.busy, seconds=22)
        node.destroy_node()
        rclpy.shutdown(context=context)
