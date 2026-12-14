"""The TI frame parser, cloud layout and runtime clutter switches without a physical radar."""
import json
from queue import Empty, Queue
import struct
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('serial')
from builtin_interfaces.msg import Time  # noqa: E402
from sensor_msgs.msg import PointField  # noqa: E402

from rigsa_alpha import radar_driver_node as driver  # noqa: E402
from rigsa_alpha.common import RADAR_FRAME, make_cloud, read_cloud_full  # noqa: E402
from rigsa_alpha.radar_driver_node import MAGIC, TLV_DETECTED_POINTS, RadarDriver  # noqa: E402


def ti_frame(points, q=7):
    """
    One xWR14xx SDK 2.x frame: 36-byte header + a detected-points TLV.

    points: (range, doppler, peak, x, y, z).
    """
    body = struct.pack('<HH', len(points), q) + b''.join(
        struct.pack('<HhHhhh', *p) for p in points)
    tlv = struct.pack('<II', TLV_DETECTED_POINTS, len(body)) + body
    total = 36 + len(tlv)
    header = MAGIC + struct.pack('<7I', 0x01000000, total, 0x1443, 1, 0, len(points), 1)
    return header + tlv


class FakeDriver:
    """Driver methods with capture publishers and no ROS executor."""
    parse_points = RadarDriver.parse_points
    publish_status = RadarDriver.publish_status
    on_motion = RadarDriver.on_motion
    clutter_loop = RadarDriver.clutter_loop
    clutter_failure = RadarDriver.clutter_failure
    configure = RadarDriver.configure
    stop_sensor = RadarDriver.stop_sensor
    stop = RadarDriver.stop

    def __init__(self, vel_res):
        self.vel_res = vel_res
        self.frame_period = 0.1
        self.fixed_tag = 0.0
        self.auto = None
        self.frames = self.points = 0
        self.sent = []
        self.status = []
        self.logs = Queue()
        self.cloud_pub = SimpleNamespace(publish=self.sent.append)
        self.pub = SimpleNamespace(publish=lambda msg: self.status.append(json.loads(msg.data)))
        self.stopping = threading.Event()

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time))

    def get_logger(self):
        return SimpleNamespace(info=self.logs.put, error=self.logs.put)


def clutter_tags(msg):
    offset = next(f.offset for f in msg.fields if f.name == 'clutter_removal')
    return [struct.unpack_from('<f', msg.data, start + offset)[0]
            for start in range(0, msg.row_step, msg.point_step)]


def test_frame_to_radar_points():
    q = 7   # TI Q format: value / 2^q metres
    drv = FakeDriver(vel_res=0.1)
    pkt = ti_frame([(0, -3, 999, 128, 256, 64),    # x=1.0 right, y=2.0 forward, z=0.5 up
                    (0, 5, 0, -64, 384, 0)], q)     # x=0.5 left, y=3.0 forward
    RadarDriver.parse_frame(drv, pkt, 0.0)
    assert drv.frames == 1 and drv.points == 2
    msg = drv.sent[0]
    assert msg.header.frame_id == RADAR_FRAME == 'radar_link'
    assert [f.name for f in msg.fields] == [
        'x', 'y', 'z', 'intensity', 'velocity', 'clutter_removal']
    assert [(f.offset, f.datatype, f.count) for f in msg.fields] == [
        (offset, PointField.FLOAT32, 1) for offset in range(0, 24, 4)]
    assert msg.point_step == 24 and msg.row_step == 48
    assert clutter_tags(msg) == [0.0, 0.0]
    pts = read_cloud_full(msg)
    # radar_link: x forward, y left, z up
    np.testing.assert_allclose(pts[:, :3], [[2.0, -1.0, 0.5], [3.0, 0.5, 0.0]], atol=1e-6)
    # intensity, dB
    np.testing.assert_allclose(pts[:, 3], [10 * np.log10(1000.0), 0.0], rtol=1e-6)
    # velocity, m/s
    np.testing.assert_allclose(pts[:, 4], [-0.3, 0.5], atol=1e-6)


def test_empty_frame_publishes_empty_cloud():
    drv = FakeDriver(vel_res=0.1)
    RadarDriver.parse_frame(drv, ti_frame([]), 0.0)
    assert drv.frames == 1 and drv.sent[0].width == 0
    assert drv.sent[0].fields[-1].name == 'clutter_removal'


def test_doppler_resolution_from_cfg():
    drv = SimpleNamespace(vel_res=0.0)
    lines = ['profileCfg 0 77 186 7 57.14 0 0 70 1 240 4884 0 0 30', 'frameCfg 0 1 16 0 100 1 0']
    RadarDriver.doppler_resolution(drv, lines)
    # lambda / (2 * N_doppler * N_tx * (idle + ramp)) with 16 loops, 2 TX, 186 + 57.14 us
    lam = 299792458.0 / 77e9
    assert drv.vel_res == pytest.approx(lam / (2 * 16 * 2 * 243.14e-6))


def test_make_cloud_round_trip():
    pts = np.array([[1.0, 2.0, 3.0, 20.0, -0.5]], dtype=np.float32)
    msg = make_cloud(pts, Time())
    assert msg.point_step == 20 and msg.width == 1
    np.testing.assert_array_equal(read_cloud_full(msg), pts)


def test_wrong_tlv_type_is_ignored():
    drv = FakeDriver(vel_res=0.1)
    pkt = bytearray(ti_frame([(0, 0, 10, 128, 256, 0)]))
    pkt[36:40] = struct.pack('<I', 99)   # not TLV_DETECTED_POINTS
    RadarDriver.parse_frame(drv, bytes(pkt), 0.0)
    assert drv.frames == 1 and drv.points == 0
    assert drv.sent[0].width == 0


def test_truncated_point_list_keeps_only_complete_points():
    drv = FakeDriver(vel_res=0.1)
    pkt = ti_frame([(0, 0, 10, 128, 256, 0), (0, 0, 10, 64, 128, 0)])
    RadarDriver.parse_frame(drv, pkt[:-6], 0.0)   # cut the second point in half
    assert drv.points == 1
    assert drv.sent[0].width == 1


def test_point_count_larger_than_payload_is_clamped():
    drv = FakeDriver(vel_res=0.1)
    pkt = bytearray(ti_frame([(0, 0, 10, 128, 256, 0)]))
    pkt[44:46] = struct.pack('<H', 500)   # header says 500 points, only 1 is there
    RadarDriver.parse_frame(drv, bytes(pkt), 0.0)
    assert drv.points == 1


def test_truncated_tlv_header_publishes_empty_cloud():
    drv = FakeDriver(vel_res=0.1)
    pkt = ti_frame([(0, 0, 10, 128, 256, 0)])
    RadarDriver.parse_frame(drv, pkt[:36 + 5], 0.0)   # header + 5 bytes of the TLV header
    assert drv.frames == 1 and drv.points == 0


def test_doppler_resolution_without_profile_keeps_zero():
    drv = SimpleNamespace(vel_res=0.0)
    RadarDriver.doppler_resolution(drv, ['frameCfg 0 1 16 0 100 1 0'])   # no profileCfg
    assert drv.vel_res == 0.0


@pytest.mark.parametrize('loops, n_doppler', [(0, 1), (1, 1), (3, 4)])
def test_doppler_resolution_rounds_loops_up_to_a_power_of_two(loops, n_doppler):
    drv = SimpleNamespace(vel_res=0.0)
    lines = ['profileCfg 0 77 186 7 57.14 0 0 70 1 240 4884 0 0 30',
             'frameCfg 0 1 %d 0 100 1 0' % loops]
    RadarDriver.doppler_resolution(drv, lines)
    lam = 299792458.0 / 77e9
    assert drv.vel_res == pytest.approx(lam / (2 * n_doppler * 2 * 243.14e-6))


def test_header_with_subframe_field_is_parsed():
    drv = FakeDriver(vel_res=0.1)
    pkt = ti_frame([(0, 0, 10, 128, 256, 0)])
    # xWR16xx variant: the number-of-TLVs slot holds another value, the real count follows it
    variant = pkt[:32] + struct.pack('<II', 99, 1) + pkt[36:]
    RadarDriver.parse_frame(drv, variant, 0.0)
    assert drv.points == 1


def cfg_driver():
    return SimpleNamespace(doppler_resolution=lambda lines: None,
                           get_logger=lambda: SimpleNamespace(info=lambda msg: None))


def test_read_cfg_without_a_path_raises():
    with pytest.raises(RuntimeError):
        RadarDriver.read_cfg(cfg_driver(), '', True)


@pytest.mark.parametrize('clutter, expected', [(True, 'clutterRemoval 1'),
                                               (False, 'clutterRemoval 0')])
def test_read_cfg_skips_comments_and_forces_clutter_removal(tmp_path, clutter, expected):
    cfg = tmp_path / 'radar.cfg'
    cfg.write_text('% saved from the visualizer\n\nclutterRemoval -1 0\nsensorStart\n')
    lines = RadarDriver.read_cfg(cfg_driver(), str(cfg), clutter)
    assert lines == [expected, 'sensorStart']


def test_read_cfg_inserts_clutter_command_before_sensor_start_with_args(tmp_path):
    cfg = tmp_path / 'radar.cfg'
    cfg.write_text('sensorStop\nsensorStart 0\n')
    assert RadarDriver.read_cfg(cfg_driver(), str(cfg), False) == [
        'sensorStop', 'clutterRemoval 0', 'sensorStart 0']


def test_empty_cloud_round_trip():
    msg = make_cloud(np.zeros((0, 5)), Time())
    assert msg.width == 0 and len(msg.data) == 0
    assert read_cloud_full(msg).shape == (0, 5)


class FakeSerial:
    """A byte stream with controllable replies; writes and replies can overlap."""

    def __init__(self, ack=False):
        self.writes = Queue()
        self.replies = Queue()
        self.buf = b''
        self.ack = ack

    @property
    def in_waiting(self):
        return len(self.buf)

    def write(self, data):
        self.writes.put(data)
        if self.ack:
            self.replies.put(b'Done\n')

    def read(self, n):
        if not self.buf:
            try:
                self.buf = self.replies.get(timeout=0.01)
            except Empty:
                return b''
        part, self.buf = self.buf[:n], self.buf[n:]
        return part

    def reset_input_buffer(self):
        self.buf = b''

    def close(self):
        pass


@pytest.mark.parametrize('param, tag, motion_type', [
    ('true', 1.0, None), ('false', 0.0, None), ('auto', 0.0, None), ('auto', 0.0, object),
], ids=['on', 'off', 'auto without overlay', 'auto with invalid type'])
def test_startup_modes_apply_cfg_and_tag_points(tmp_path, monkeypatch, param, tag, motion_type):
    cfg = tmp_path / 'radar.cfg'
    cfg.write_text('clutterRemoval 1\nsensorStart\n')
    cli, data = FakeSerial(ack=True), FakeSerial()
    monkeypatch.setattr(driver.serial, 'Serial',
                        lambda port, baud, **kw: cli if baud == 115200 else data)
    monkeypatch.setitem(sys.modules, 'unitree_go',
                        None if motion_type is None else SimpleNamespace())
    if motion_type is not None:
        monkeypatch.setitem(sys.modules, 'unitree_go.msg',
                            SimpleNamespace(SportModeState=motion_type))
    rclpy.init(args=['--ros-args', '-p', 'radar_cfg:=' + str(cfg),
                     '-p', 'clutter_removal:=' + param])
    try:
        node = RadarDriver()
        try:
            assert cli.writes.get_nowait() == ('clutterRemoval %d\n' % tag).encode()
            assert cli.writes.get_nowait() == b'sensorStart\n'
            clouds, status = [], []
            node.cloud_pub = SimpleNamespace(publish=clouds.append)
            node.pub = SimpleNamespace(publish=status.append)
            node.parse_frame(ti_frame([(0, 0, 10, 128, 256, 0)]), 0.0)
            node.parse_frame(ti_frame([(0, 0, 10, 64, 128, 0)]), 1.0)
            assert [clutter_tags(cloud) for cloud in clouds] == [[tag], [tag]]
            node.publish_status()
            report = json.loads(status[-1].data)
            assert report['clutter_removal'] == ('on' if tag else 'off')
            if param == 'auto':
                assert report['clutter_removal_reason'] == 'motion stale'
                assert 'Unitree' in report['clutter_removal_error']
        finally:
            node.stop()
            node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize('profile, replies, message, commands', [
    ('clutterRemoval 0\nsensorStart 0\n', (b'Done\n', b'mmwDemo:/>sensorStart 0\r\nError -1\n'),
     'sensorStart 0.*Error -1', [b'clutterRemoval 0\n', b'sensorStart 0\n', b'sensorStop\n']),
    ('flushCfg\nclutterRemoval 0\nsensorStart\n', (),
     'flushCfg.*no reply', [b'flushCfg\n', b'sensorStop\n']),
    ('clutterRemoval 0\n', (), 'requires sensorStart', []),
], ids=['start rejection', 'previous timeout', 'missing start'])
def test_auto_startup_aborts_if_sensor_start_cannot_be_confirmed(
        tmp_path, monkeypatch, profile, replies, message, commands):
    cfg = tmp_path / 'radar.cfg'
    cfg.write_text(profile)
    cli, data = FakeSerial(), FakeSerial()
    for reply in replies:
        cli.replies.put(reply)
    if not replies:
        monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=iter(range(100)).__next__))
    monkeypatch.setattr(driver.serial, 'Serial',
                        lambda port, baud, **kw: cli if baud == 115200 else data)
    monkeypatch.setitem(sys.modules, 'unitree_go', None)
    rclpy.init(args=['--ros-args', '-p', 'radar_cfg:=' + str(cfg),
                     '-p', 'clutter_removal:=auto'])
    try:
        with pytest.raises(RuntimeError, match=message):
            RadarDriver()
        assert [cli.writes.get_nowait() for _ in commands] == commands
        assert cli.writes.empty()
    finally:
        rclpy.shutdown()


@pytest.fixture
def auto_driver(monkeypatch):
    drv = FakeDriver(vel_res=0.1)
    drv.auto, drv.cli, drv.clock = driver._AutoClutter(), FakeSerial(), SimpleNamespace(now=0.0)
    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: drv.clock.now))
    drv.worker = threading.Thread(target=drv.clutter_loop, daemon=True)
    drv.worker.start()
    try:
        yield drv
    finally:
        drv.stopping.set()
        drv.auto.wake.set()
        drv.worker.join(timeout=1.0)
        assert not drv.worker.is_alive()


def motion(drv, at, vx=0.0, vy=0.0, yaw=0.0):
    drv.clock.now = at
    drv.on_motion(SimpleNamespace(velocity=[vx, vy, 0.0], yaw_speed=yaw))


def park(drv, start=0.0):
    for offset in (0.0, 0.25, 0.5, 0.75, 1.0):
        motion(drv, start + offset)
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 1\n'


def tags(drv, *times):
    results = []
    for at in times:
        RadarDriver.parse_frame(drv, ti_frame([(0, 0, 10, 128, 256, 0)]), at)
        results.extend(clutter_tags(drv.sent[-1]))
    return results


def ack(drv, cmd):
    drv.cli.replies.put(b'Do')
    drv.cli.replies.put(b'ne\nmmwDemo:/>')
    assert drv.logs.get(timeout=1.0) == 'CLI "clutterRemoval %d" -> Done' % cmd


def test_auto_tags_follow_acknowledgements_and_frame_margin(auto_driver):
    drv = auto_driver
    assert tags(drv, 0.0) == [0.0]
    park(drv)
    assert tags(drv, 1.0) == [0.5]
    ack(drv, 1)
    # Backlogged packets in one batch must not exhaust the frame margin, even after a period.
    assert tags(drv, 0.99, 1.12, 1.12, 1.12, 1.14, 1.24) == [
        0.5, 0.5, 0.5, 0.5, 0.5, 1.0]
    drv.publish_status()
    assert drv.status[-1]['clutter_removal'] == 'on'
    assert drv.status[-1]['clutter_removal_reason'] == 'parked'

    motion(drv, 1.25, vx=0.09)
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 0\n'
    drv.publish_status()
    assert drv.status[-1]['clutter_removal'] == 'switching'
    assert drv.status[-1]['clutter_removal_reason'] == 'moving'
    assert tags(drv, 1.26) == [0.5]
    ack(drv, 0)
    assert tags(drv, 1.31, 1.41, 1.51) == [0.5, 0.5, 0.0]


@pytest.mark.parametrize('pause', ['queue probe', 'partial packet'])
def test_delayed_data_read_does_not_promote_an_old_packet(auto_driver, monkeypatch, pause):
    drv = auto_driver
    park(drv)
    ack(drv, 1)
    assert tags(drv, 1.02, 1.03) == [0.5, 0.5]
    drv.clock.now = 1.04
    drv.sent.clear()
    packet = ti_frame([(0, 0, 10, 128, 256, 0)])
    pieces = iter((packet[:1], packet[1:2], packet[2:]))
    probes = iter((0, 0, len(packet) - 2))

    class Data:
        @property
        def in_waiting(self):
            waiting = next(probes)
            if pause == 'queue probe':
                drv.clock.now = 1.2
            return waiting

        def read(self, size):
            data = next(pieces)
            if pause == 'partial packet':
                drv.clock.now = 1.2
            if len(data) > 1:
                drv.stopping.set()
            return data

    monkeypatch.setattr(driver.rclpy, 'ok', lambda: True)
    drv.data = Data()
    drv.parse_frame = lambda *args: RadarDriver.parse_frame(drv, *args)
    RadarDriver.read_loop(drv)
    assert [clutter_tags(cloud) for cloud in drv.sent] == [[0.5]]


def test_echo_and_diagnostics_cannot_complete_an_enable_command(auto_driver):
    drv = auto_driver
    park(drv)
    drv.cli.replies.put(b'mmwDemo:/>clutterRemoval 1\r\nCalibration Done\nError monitoring off\n')
    drv.cli.replies.put(b'Error -1\n')
    assert 'Error -1' in drv.logs.get(timeout=1.0)
    assert tags(drv, 1.1, 1.2, 1.3, 1.4)[-1] == 0.0


def test_shutdown_sends_stop_without_waiting_for_a_pending_reply(auto_driver):
    drv = auto_driver
    park(drv)
    drv.cli_thread = drv.worker
    drv.thread = threading.Thread()
    drv.thread.start()
    drv.data = FakeSerial()
    drv.stop()
    assert drv.cli.writes.get_nowait() == b'sensorStop\n'


def test_auto_sends_off_before_enable_reply_when_motion_starts(auto_driver):
    drv = auto_driver
    park(drv)
    motion(drv, 1.05, yaw=0.11)
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 0\n'
    ack(drv, 1)
    assert tags(drv, 1.12, 1.22, 1.32) == [0.5, 0.5, 0.5]
    ack(drv, 0)
    assert tags(drv, 1.42, 1.52, 1.62) == [0.5, 0.5, 0.0]


def test_auto_lease_expires_without_another_motion_sample(auto_driver):
    drv = auto_driver
    park(drv)
    ack(drv, 1)
    drv.clock.now = 1.25
    drv.publish_status()
    assert drv.status[-1]['clutter_removal_reason'] == 'parked'
    drv.clock.now = 1.5
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 0\n'
    ack(drv, 0)
    assert tags(drv, 1.6, 1.7, 1.8) == [0.5, 0.5, 0.0]
    drv.publish_status()
    assert drv.status[-1]['clutter_removal_reason'] == 'motion stale'


def test_auto_hysteresis_uses_radar_lever_arm_and_requires_continuous_parking():
    auto = driver._AutoClutter()
    for at in (0.0, 0.25, 0.5, 0.75, 1.0):
        auto.motion(0.0, 0.038, 0.04, at)    # 0.0516 m/s at the radar: in the deadband
        assert auto.command(at, False) is None
    for at in (1.25, 1.5, 1.75, 2.0):
        auto.motion(0.0, 0.0, 0.0, at)
        assert auto.command(at, False) is None
    auto.motion(0.0, 0.0, 0.0, 2.25)
    assert auto.command(2.25, False) is True
    auto.motion(0.0, 0.038, 0.04, 2.3)  # same deadband now holds on
    assert auto.command(2.3, False) is None
    auto.motion(0.0, 0.060, 0.08, 2.35)  # above off threshold only at the radar
    assert auto.command(2.35, False) is False


def test_lease_gap_restarts_unfinished_park_dwell():
    auto = driver._AutoClutter()
    for at in (0.0, 0.25, 0.5, 1.25, 1.5, 1.75, 2.0):
        auto.motion(0.0, 0.0, 0.0, at)
        assert auto.command(at, False) is None
    auto.motion(0.0, 0.0, 0.0, 2.25)
    assert auto.command(2.25, False) is True


@pytest.mark.parametrize('reply', [b'Error -1\n', b'clutterRemoval is not recognized\n'])
def test_rejected_enable_disables_auto_and_stays_off(auto_driver, reply):
    drv = auto_driver
    park(drv)
    drv.cli.replies.put(reply)
    assert 'auto disabled' in drv.logs.get(timeout=1.0)
    drv.worker.join(timeout=1.0)
    assert not drv.worker.is_alive()
    assert tags(drv, 1.01, 1.02) == [0.0, 0.0]
    for at in (1.5, 1.75, 2.0, 2.25, 2.5):
        motion(drv, at)
    assert drv.cli.writes.empty()
    drv.publish_status()
    assert drv.status[-1]['clutter_removal'] == 'off'
    assert reply.decode().strip() in drv.status[-1]['clutter_removal_error']


def test_rejected_disable_recovers_off_without_runtime_switching(auto_driver):
    drv = auto_driver
    park(drv)
    ack(drv, 1)
    assert tags(drv, 1.05, 1.15, 1.25)[-1] == 1.0
    motion(drv, 1.25, vx=0.1)
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 0\n'
    drv.cli.replies.put(b'Error -1\n')
    assert 'auto disabled' in drv.logs.get(timeout=1.0)
    for command in (b'sensorStop\n', b'clutterRemoval 0\n', b'sensorStart\n'):
        assert drv.cli.writes.get(timeout=1.0) == command
        drv.cli.replies.put(b'Done\n')
    assert drv.logs.get(timeout=1.0) == 'CLI "clutterRemoval 0" -> Done'
    drv.worker.join(timeout=1.0)
    assert not drv.worker.is_alive()
    assert tags(drv, 1.35, 1.45, 1.55, 1.65)[-1] == 0.0
    drv.publish_status()
    assert 'Error -1' in drv.status[-1]['clutter_removal_error']


def test_rejected_recovery_stop_does_not_reconfigure_a_running_sensor(auto_driver):
    drv = auto_driver
    park(drv)
    ack(drv, 1)
    assert tags(drv, 1.05, 1.15, 1.25)[-1] == 1.0
    motion(drv, 1.25, vx=0.1)
    assert drv.cli.writes.get(timeout=1.0) == b'clutterRemoval 0\n'
    drv.cli.replies.put(b'Error -1\n')
    assert drv.cli.writes.get(timeout=1.0) == b'sensorStop\n'
    drv.cli.replies.put(b'Error -1\n')
    # With no successful stop, don't try to configure and restart the sensor.
    assert drv.cli.writes.get(timeout=1.0) == b'sensorStop\n'
    assert tags(drv, 1.35, 1.45, 1.55) == [0.5, 0.5, 0.5]


def test_unanswered_runtime_command_stops_sensor_without_claiming_off(auto_driver):
    drv = auto_driver
    park(drv)
    drv.clock.now = 2.01
    # Lease expiry also requests off, but the missing reply makes the hardware mode unprovable.
    assert 'timed out' in drv.logs.get(timeout=1.0)
    drv.worker.join(timeout=1.0)
    assert not drv.worker.is_alive()
    commands = []
    while not drv.cli.writes.empty():
        commands.append(drv.cli.writes.get_nowait())
    assert commands[-1] == b'sensorStop\n'
    assert tags(drv, 2.1, 2.2, 2.3) == [0.5, 0.5, 0.5]
    drv.publish_status()
    assert 'timed out' in drv.status[-1]['clutter_removal_error']
