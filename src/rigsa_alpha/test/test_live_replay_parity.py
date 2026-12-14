"""Real B2 launch tuning and alert parity without real-time bag playback."""
from datetime import datetime
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]


def _rotor_targets():
    """A vent the walking-rotor veto must drop, and a person marching beside the B2's path.

    The marching person is close enough that the paired Doppler bands are checked for relative
    range as well as angle, so the walking veto cannot be what decides it.
    """
    still, ahead = np.zeros(2), np.array((1.0, 0.0))
    across = np.array((0.0, 1.0))
    vent, marcher = np.array((3.4, 0.5)), np.array((1.9, -0.4))
    return (
        (vent, still, 4, 0.04),
        (vent, 1.1 * ahead, 3, 0.04), (vent, -1.1 * ahead, 3, 0.04),
        (marcher, still, 6, 0.04),
        (marcher + 0.08 * ahead + 0.1 * across, 1.05 * ahead, 4, 0.04),
        (marcher - 0.08 * ahead - 0.1 * across, -1.05 * ahead, 4, 0.04),
    )


@pytest.fixture
def live_detector(monkeypatch, tmp_path, request):
    rclpy = pytest.importorskip('rclpy')
    pytest.importorskip('tf2_ros')
    pytest.importorskip('launch_ros')
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    from launch_ros.actions import node as launch_ros_node
    from rigsa_alpha.detector_node import DetectorNode

    spec = spec_from_file_location('real_b2_launch', PACKAGE / 'launch' / 'real_b2.launch.py')
    launch_file = module_from_spec(spec)
    spec.loader.exec_module(launch_file)
    monkeypatch.setattr(launch_file, 'get_package_share_directory', lambda _: str(PACKAGE))
    monkeypatch.setattr(launch_ros_node, 'NamedTemporaryFile',
                        partial(NamedTemporaryFile, dir=tmp_path))
    monkeypatch.syspath_prepend(str(PACKAGE / 'tools'))
    context = LaunchContext()
    for action in launch_file.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
        elif isinstance(action, OpaqueFunction):
            mode = getattr(request, 'param', False)
            callspec = getattr(request.node, 'callspec', None)
            if callspec and 'pose_offset' in callspec.params:
                context.launch_configurations['pose_offset_s'] = str(
                    callspec.params['pose_offset'])
            if mode == 'patrol':
                context.launch_configurations.update(b2_velocity='true',
                                                     adaptive_static_doppler='true',
                                                     wrap_static_doppler='true')
            elif mode == 'parked-tf':
                context.launch_configurations['b2_velocity'] = 'false'
            elif mode in (True, 'all-doppler'):
                context.launch_configurations['ego_doppler_fit'] = 'true'
            if mode == 'all-doppler':
                context.launch_configurations.update(kf_doppler_update='0.3',
                                                     report_doppler_sigma='0.5')
            detector = next(a for a in action.execute(context) if a.node_executable == 'detector')

    # Let launch_ros produce its real parameter files, in override order, and rclpy parse them.
    detector._perform_substitutions(context)
    args = ['--ros-args']
    for argument, is_file in detector._Node__expanded_parameter_arguments:
        args.extend(('--params-file' if is_file else '-p', argument))
    rclpy.init(args=args)
    try:
        node = DetectorNode()
        try:
            yield node
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_real_b2_launch_defaults_match_effective_replay_tuning(live_detector):
    from replay_walk import field_params
    from rigsa_alpha.detection import Detector

    expected = {name: param.default for name, param in signature(Detector).parameters.items()
                if name != 'mask'}
    expected.update(field_params())
    assert live_detector.tuning == expected
    assert {k: type(v) for k, v in live_detector.tuning.items()} == {
        k: type(v) for k, v in expected.items()}
    assert live_detector.room is False
    assert live_detector.wall_mask is False
    assert live_detector.get_parameter('use_sim_time').value is False


@pytest.mark.parametrize(('live_detector', 'pose_offset'),
                         [(False, 0.0), (True, 0.0), ('all-doppler', 0.0), (False, -0.06),
                          ('patrol', 0.0), ('parked-tf', -0.06), ('parked-b2', -0.06),
                          ('rotors', 0.0)],
                         indirect=['live_detector'])
def test_live_point_callback_and_replay_emit_the_same_alerts(
        tmp_path, live_detector, pose_offset, request, monkeypatch):
    rosbag2_py = pytest.importorskip('rosbag2_py')
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.serialization import deserialize_message
    from replay_walk import Recording, field_params, replay, stamp_ns
    from rosidl_runtime_py.utilities import get_message
    from rigsa_alpha.detection import Detector
    from test_replay_walk import WALKER_Y, write_walk_bag
    from b2_radar.b2_live_pose import BASE_VELOCITY_TOPIC

    mode = request.node.callspec.params['live_detector']
    patrol = mode == 'patrol'
    parked = mode in ('parked-tf', 'parked-b2')
    fit = mode in (True, 'all-doppler')
    rotors = mode == 'rotors'
    path = str(tmp_path / 'walk')
    write_walk_bag(path, seconds=6.0 if parked else 3.0, with_walls=fit or patrol,
                   upside_down=mode == 'all-doppler', pose_history_frames=2 if pose_offset else 0,
                   with_base_velocity=patrol or mode == 'parked-b2', parked_slow=parked,
                   extra=_rotor_targets() if rotors else ())
    # Both the live node and the replay run the same detector class: count what they decide.
    vetoes, relative_range_checks = [], []
    for name, record in (('_walking_oscillator', vetoes.append),
                         ('_resolved_oscillation', relative_range_checks.append)):
        original = getattr(Detector, name)

        def counted(*args, _original=original, _record=record, **kwargs):
            result = _original(*args, **kwargs)
            _record(result)
            return result
        monkeypatch.setattr(Detector, name, counted)
    rec = Recording(path)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    kinds = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()
             if t.name in ('/tf_static', '/tf', '/radar/live_points', BASE_VELOCITY_TOPIC)}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(kinds)))
    alerts, frames, foreground_sizes = [], [], []
    live_detector.fg_pub = SimpleNamespace(publish=lambda msg: foreground_sizes.append(msg.width))
    live_detector.alert_pub = SimpleNamespace(
        publish=lambda msg: alerts.append(json.loads(msg.data)))
    live_detector.tracks_pub = SimpleNamespace(
        publish=lambda msg: frames.append(json.loads(msg.data)))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        msg = deserialize_message(data, kinds[topic])
        if topic == '/radar/live_points':
            live_detector.on_points(msg)
        elif topic == BASE_VELOCITY_TOPIC:
            live_detector.on_base_velocity(msg)
        else:
            store = (live_detector.tf_buffer.set_transform_static if topic == '/tf_static'
                     else live_detector.tf_buffer.set_transform)
            for transform in msg.transforms:
                store(transform, 'bag')

    stamps = [stamp_ns(c.header.stamp) * 1e-9 for c in rec.clouds]
    if pose_offset:
        # The earlier pose is already in TF even for the last cloud. The second cloud
        # still lacks history for velocity at the shifted stamp, although unshifted TF has it.
        assert [f['stamp'] for f in frames] == stamps
        assert foreground_sizes[1] == 0

    # At zero offset the last pose arrived after its cloud. Retry without another cloud callback.
    executor = SingleThreadedExecutor()
    executor.add_node(live_detector)
    try:
        deadline = monotonic() + 1.0
        while len(frames) < len(rec.clouds) and monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.remove_node(live_detector)
        executor.shutdown()
    assert [f['stamp'] for f in frames] == stamps
    if fit:
        # The biased TF in this bag would leave the wall returns above the static threshold.
        assert max(foreground_sizes) == 8

    if patrol:
        # The B2 velocity suppresses the wall through TF warm-up. Once the stream stops,
        # stale B2 velocity must give way to the intentionally biased TF estimate.
        assert foreground_sizes[0] == 8
        assert foreground_sizes[-1] > 8

    params = dict(field_params(), ego_doppler_fit=fit, b2_velocity=patrol or mode == 'parked-b2',
                  adaptive_static_doppler=patrol or parked, wrap_static_doppler=patrol or parked)
    if mode == 'all-doppler':
        params.update(kf_doppler_update=0.3, report_doppler_sigma=0.5)
    result = replay(rec, params, pose_offset)
    if pose_offset:
        robot_vx = 0.0 if parked else 0.4
        assert result['robot'][0][0] == pytest.approx((0.025 + pose_offset) * robot_vx)
    expected_alerts = result['alerts']
    assert len(alerts) == len(expected_alerts) == (2 if rotors else 1)
    if rotors:
        # Only the marching person and the walker alert; the vent is dropped by the walking veto
        # and the marcher's bands are compared by relative range, in the live node and in replay.
        assert sum(abs(a['y'] - WALKER_Y) < 0.5 for a in alerts) == 1
        assert sum(abs(a['x'] - 1.9) < 0.5 for a in alerts) == 1
        assert vetoes.count(True) >= 2
        assert relative_range_checks
    else:
        expected, actual = expected_alerts[0], alerts[0]
        if parked:
            assert not any(foreground_sizes)
            assert not replay(rec, dict(params, parked_slow_mover=False), pose_offset)['alerts']
            assert 4.0 < expected['t'] < 5.5
            assert actual['x'] == pytest.approx(4.75 - 0.2 * (expected['t'] + 0.025), abs=0.15)
        assert actual['y'] == pytest.approx(WALKER_Y, abs=0.5)
    for frame, (_, tracks) in zip(frames, result['frames']):
        assert [(tr['track'], tr['x'], tr['y']) for tr in frame['tracks']] == [
            (tid, round(x, 2), round(y, 2)) for tid, x, y, _ in tracks]
    t0 = stamp_ns(rec.clouds[0].header.stamp) * 1e-9
    for expected, actual in zip(expected_alerts, alerts):
        assert (actual['event'], actual['track'], actual['n_points']) == (
            expected['event'], expected['track'], expected['n_points'])
        assert (actual['x'], actual['y'], actual['distance'], actual['bearing_deg']) == (
            round(expected['x'], 2), round(expected['y'], 2), round(expected['distance'], 2),
            round(expected['bearing'], 1))
        assert datetime.fromisoformat(actual['stamp']).timestamp() - t0 == pytest.approx(
            expected['t'], abs=1e-6, rel=0.0)  # ISO timestamps serialize to microseconds.


def test_live_uses_latest_pose_when_stamped_tf_never_arrives(live_detector, monkeypatch):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf, read_cloud_full

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform(make_tf(Time(sec=1000), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    cloud = make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1001))
    cloud.fields = [f for f in cloud.fields if f.name != 'velocity']
    clouds = []
    live_detector.fg_pub = SimpleNamespace(publish=clouds.append)

    live_detector.on_points(cloud)
    assert not clouds
    now = detector_node.MAX_WAIT_NS
    live_detector.drain_pending()

    # The analysis replay skips unplaceable stamps; live still places position-only returns.
    [foreground] = clouds
    assert foreground.header.stamp == cloud.header.stamp
    [point] = read_cloud_full(foreground)
    assert point[:3].tolist() == [3.25, 0.0, 0.0]


@pytest.mark.parametrize('pose_offset', [0.0])   # synthetic poses sit exactly at the cloud stamps
@pytest.mark.parametrize('latest_pose', [False, True])
def test_live_pose_stall_publishes_only_transitions(
        live_detector, monkeypatch, latest_pose, pose_offset):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    if latest_pose:
        tf.set_transform(make_tf(Time(sec=1000), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    statuses = []
    live_detector.status_pub = SimpleNamespace(publish=lambda msg: statuses.append(
        json.loads(msg.data)))

    def send_cloud(sec):
        live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=sec)))

    send_cloud(1001)
    send_cloud(1002)
    now = detector_node.MAX_WAIT_NS - 1
    live_detector.drain_pending()
    assert statuses == []
    now += 1
    live_detector.drain_pending()
    warning = dict(radar_status='Radar degraded: no stamped B2 pose, detection paused',
                   radar_degraded=True)
    assert statuses == [warning]

    now += 1_000_000_000
    tf.set_transform(make_tf(Time(sec=1003), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    send_cloud(1003)
    send_cloud(1003)
    count = 2 if latest_pose else 0
    assert statuses == [
        warning,
        dict(radar_status=f'Radar recovered: stamped poses restored after 1.0 s '
                          f'({count} fallback clouds)', radar_degraded=False),
    ]


@pytest.mark.parametrize('pose_offset', [0.0])
def test_parked_slow_proof_requires_stamped_radar_and_robot_poses(
        live_detector, monkeypatch, pose_offset):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    tf = live_detector.tf_buffer
    # The radar still has stamped TF, but its transform cannot substitute for the robot's pose
    # when the robot tree is delayed. TF-only velocity would look like a parked antenna.
    tf.set_transform_static(make_tf(Time(), 'map', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    alerts = []
    live_detector.alert_pub = SimpleNamespace(
        publish=lambda msg: alerts.append(json.loads(msg.data)))

    def send(k, *, stamped):
        stamp = Time(sec=1000 + k // 10, nanosec=k % 10 * 100_000_000)
        if stamped:
            tf.set_transform(make_tf(stamp, 'map', 'base_link', (0.0, 0.0, 0.0)), 'bag')
        rows = [[4.5 - 0.02 * k + dx, 0.25 + dy, 0.4, 25.0, -0.2]
                for dx in (-0.04, -0.01, 0.01, 0.04) for dy in (-0.03, 0.03)]
        live_detector.on_points(make_cloud(rows, stamp))

    for k in range(38):
        send(k, stamped=True)
    for k in range(38, 51):
        send(k, stamped=False)
        now += detector_node.MAX_WAIT_NS
        live_detector.drain_pending()

    assert live_detector.fallback_clouds == 13
    assert not alerts

    for k in range(51, 91):
        send(k, stamped=True)
    assert not alerts

    for k in range(91, 107):
        send(k, stamped=True)
    [alert] = alerts
    assert alert['track'] == 'P1'
    assert live_detector.pose_stall_since is None


def test_slow_live_updates_yield_then_catch_up_without_losing_newest(live_detector, monkeypatch):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf
    from rigsa_alpha.detection import Detector

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    updated, statuses, warnings = [], [], []
    live_detector.status_pub = SimpleNamespace(publish=lambda msg: statuses.append(
        json.loads(msg.data)))
    logger = live_detector.get_logger()
    monkeypatch.setattr(logger, 'warn', lambda text, **kwargs: warnings.append(text))
    update = Detector.update

    def slow_update(self, pts, stamp, **kwargs):
        nonlocal now
        sleep(0.005)
        now += 150_000_000  # slower than the 100 ms cloud cadence, without real-time dependence
        updated.append(stamp)
        return update(self, pts, stamp, **kwargs)

    monkeypatch.setattr(Detector, 'update', slow_update)
    for i in range(12):
        now = i * 100_000_000
        cloud = make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]],
                           Time(sec=1000 + i // 10, nanosec=i % 10 * 100_000_000))
        live_detector.on_points(cloud)
    assert not updated

    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform_static(make_tf(Time(), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    live_detector.drain_pending()
    assert updated == pytest.approx([1000.2])  # time slice ended with ready work still pending
    assert not live_detector.tf_retry.is_canceled()

    for _ in range(12):
        live_detector.drain_pending()
    assert updated == sorted(set(updated))
    assert updated[-1] == pytest.approx(1001.1)
    assert len(updated) < 12
    assert live_detector.tf_retry.is_canceled()
    assert statuses == [dict(radar_status='Radar degraded: detector processing backlog',
                             radar_degraded=True)]
    assert 'Dropping old radar clouds to catch up with the live stream' in warnings

    live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1002)))
    assert statuses[-1]['radar_degraded'] is False
    assert 'stale clouds discarded' in statuses[-1]['radar_status']


def test_ingress_lag_catches_executor_backlog_but_keeps_lone_cloud(live_detector, monkeypatch):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf

    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform_static(make_tf(Time(), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    now = 1002 * 1_000_000_000
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    monkeypatch.setattr(live_detector, 'get_clock', lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=now)))
    frames, statuses = [], []
    live_detector.fg_pub = SimpleNamespace(publish=lambda msg: frames.append(msg.header.stamp.sec))
    live_detector.status_pub = SimpleNamespace(publish=lambda msg: statuses.append(
        json.loads(msg.data)))

    def send(sec):
        live_detector._on_radar_cloud(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=sec)))

    send(1000)
    assert not frames
    send(1002)
    assert frames == [1002]
    assert [s['radar_degraded'] for s in statuses] == [True, False]
    assert '1 stale clouds discarded' in statuses[-1]['radar_status']

    now += 3_000_000_000
    send(1003)
    assert frames == [1002]
    live_detector.drain_pending()
    assert frames == [1002, 1003]
    assert [s['radar_degraded'] for s in statuses] == [True, False, True]


def test_tf_wait_caps_pending_clouds_and_preserves_the_newest(live_detector, monkeypatch):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf

    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: 0)
    frames, statuses = [], []
    live_detector.fg_pub = SimpleNamespace(publish=lambda msg: frames.append(msg.header.stamp.sec))
    live_detector.status_pub = SimpleNamespace(publish=lambda msg: statuses.append(
        json.loads(msg.data)))
    count = detector_node.MAX_PENDING_CLOUDS + 3
    for i in range(count):
        live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1000 + i)))
    assert not frames

    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform_static(make_tf(Time(), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    live_detector.drain_pending()

    assert frames == list(range(1003, 1000 + count))
    assert [s['radar_degraded'] for s in statuses] == [True, False]
    assert '3 stale clouds discarded' in statuses[-1]['radar_status']


def test_expiring_clouds_yield_for_tf_before_dropping_the_newest(live_detector, monkeypatch):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf
    from tf2_ros import LookupException

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    frames = []
    live_detector.fg_pub = SimpleNamespace(publish=lambda msg: frames.append(msg.header.stamp.sec))
    for sec in range(1000, 1004):
        live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=sec)))

    now = detector_node.MAX_WAIT_NS

    def missing_tf(*args):
        nonlocal now
        now += 30_000_000  # each failed lookup takes time, even without detector.update()
        raise LookupException('TF not here yet')

    with monkeypatch.context() as patch:
        patch.setattr(detector_node, 'cloud_pose', missing_tf)
        live_detector.drain_pending()

    # TF can arrive once the drain yields to the executor.
    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform_static(make_tf(Time(), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    live_detector.drain_pending()
    assert frames == [1003]


@pytest.mark.parametrize('pose_offset', [0.0])   # synthetic poses sit exactly at the cloud stamps
@pytest.mark.parametrize('newest_waits', [False, True])
def test_stale_cloud_without_tf_does_not_block_fresh_stamped_work(
        live_detector, monkeypatch, newest_waits, pose_offset):
    from builtin_interfaces.msg import Time
    from rigsa_alpha import detector_node
    from rigsa_alpha.common import make_cloud, make_tf

    now = 0
    monkeypatch.setattr(detector_node, 'monotonic_ns', lambda: now)
    frames, statuses = [], []
    live_detector.fg_pub = SimpleNamespace(publish=lambda msg: frames.append(msg.header.stamp.sec))
    live_detector.status_pub = SimpleNamespace(publish=lambda msg: statuses.append(
        json.loads(msg.data)))
    live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1000)))

    now = detector_node.MAX_PROCESS_LAG_NS
    live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1002)))
    if newest_waits:
        live_detector.on_points(make_cloud([[2.0, 0.0, 0.0, 25.0, 0.0]], Time(sec=1003)))
    tf = live_detector.tf_buffer
    tf.set_transform_static(make_tf(Time(), 'base_link', 'radar_link', (0.25, 0.0, 0.0)), 'bag')
    tf.set_transform(make_tf(Time(sec=1002), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
    live_detector.drain_pending()

    assert frames == [1002]
    assert [s['radar_degraded'] for s in statuses] == [True, False]
    assert '1 stale clouds discarded' in statuses[-1]['radar_status']
    if newest_waits:
        tf.set_transform(make_tf(Time(sec=1003), 'map', 'base_link', (1.0, 0.0, 0.0)), 'bag')
        live_detector.drain_pending()
        assert frames == [1002, 1003]
