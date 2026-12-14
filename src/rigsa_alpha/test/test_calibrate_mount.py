"""tools/calibrate_mount.py on a synthetic recording with a known mount and pose delay."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))

from calibrate_mount import (Data, calibrate, doppler_cost, matrix_mount,  # noqa: E402
                             mount_matrix, state_args, within)

BAG_MOUNT = (0.34, 0.0, 0.30, 0.0, 0.0, 0.0)                       # what run_remote_b2 published
TRUE_MOUNT = (0.30, 0.05, 0.30, math.radians(4.0), math.radians(8.0), 0.0)
DELAY = -0.10        # s: each cloud saw the scene at its stamp - 0.1 s (pose lags the radar)
BASE_Z = 0.5
SPEED = 0.5
SECONDS = 16.0
WALLS = [((-2.0, -3.0), (8.0, -3.0)), ((8.0, -3.0), (8.0, 7.0)), ((8.0, 7.0), (-2.0, 7.0)),
         ((-2.0, 7.0), (-2.0, -3.0)), ((3.0, 1.0), (4.0, 1.0)), ((4.0, 1.0), (4.0, 2.0))]


def yaw_rate(t):
    return 0.4 if 4.0 <= t < 8.0 else (-0.4 if 10.0 <= t < 14.0 else 0.0)


def path(speed=SPEED, rate=yaw_rate):
    """(t, x, y, yaw) at 1 ms: by default the B2 walks 0.5 m/s with a left and a right turn."""
    dt = 0.001
    t = np.arange(0.0, SECONDS + dt, dt)
    yaw = np.cumsum([rate(v) * dt for v in t])
    x = np.cumsum(speed * np.cos(yaw) * dt)
    y = np.cumsum(speed * np.sin(yaw) * dt)
    return t, x, y, yaw


def base_pose(p, t):
    ts, x, y, yaw = p
    xi, yi, wi = (np.interp(t, ts, v) for v in (x, y, yaw))
    T = np.eye(4)
    T[:3, :3] = [[math.cos(wi), -math.sin(wi), 0], [math.sin(wi), math.cos(wi), 0], [0, 0, 1]]
    T[:3, 3] = xi, yi, BASE_Z
    return T


def wall_points(rng, n=400):
    out = []
    for (ax, ay), (bx, by) in WALLS:
        s = rng.uniform(0, 1, n)
        out.append(np.column_stack([ax + s * (bx - ax), ay + s * (by - ay),
                                    rng.uniform(0, 2.5, n)]))
    return np.vstack(out)


def write_bag(path_dir, p=None, clutter_tag=None):
    import rosbag2_py
    from builtin_interfaces.msg import Time
    from rclpy.serialization import serialize_message
    from tf2_msgs.msg import TFMessage
    from rigsa_alpha.common import CLOUD_FIELDS, make_cloud, make_tf, rpy_quat, yaw_quat
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path_dir), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for name, kind in (('/radar/live_points', 'sensor_msgs/msg/PointCloud2'),
                       ('/tf', 'tf2_msgs/msg/TFMessage'),
                       ('/tf_static', 'tf2_msgs/msg/TFMessage')):
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=kind,
                                                     serialization_format='cdr'))
    rng = np.random.default_rng(7)
    p = path() if p is None else p
    t0 = 1_000 * 10**9

    def stamp(ns):
        return Time(sec=ns // 10**9, nanosec=ns % 10**9)

    x, y, z, yaw, pitch, roll = BAG_MOUNT
    writer.write('/tf_static', serialize_message(TFMessage(transforms=[
        make_tf(stamp(t0), 'base_link', 'radar_link', (x, y, z), rpy_quat(roll, pitch, yaw))])),
        t0)
    for k in range(int(SECONDS * 20) + 1):
        ns = t0 + k * 50_000_000
        T = base_pose(p, k * 0.05)
        writer.write('/tf', serialize_message(TFMessage(transforms=[
            make_tf(stamp(ns), 'map', 'base_link', T[:3, 3],
                    yaw_quat(math.atan2(T[1, 0], T[0, 0])))])), ns)
    Tb = mount_matrix(*TRUE_MOUNT)
    walls = wall_points(rng)
    for k in range(7, int(SECONDS * 10) - 7):
        t = k * 0.1
        seen = t + DELAY

        def radar(when):
            return base_pose(p, when) @ Tb

        Tr = radar(seen)
        vel = (radar(seen + 0.001)[:3, 3] - radar(seen - 0.001)[:3, 3]) / 0.002
        local = (walls - Tr[:3, 3]) @ Tr[:3, :3]                      # radar frame
        r = np.linalg.norm(local, axis=1)
        az = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
        el = np.degrees(np.arcsin(local[:, 2] / r))
        ok = np.flatnonzero((r < 6.0) & (r > 0.5) & (np.abs(az) < 60) & (np.abs(el) < 20))
        ok = rng.choice(ok, size=min(60, len(ok)), replace=False)
        u = (walls[ok] - Tr[:3, 3]) / r[ok, None]
        doppler = -(u @ vel) + rng.normal(0, 0.03, len(ok))
        rows = np.column_stack([local[ok], np.full(len(ok), 25.0), doppler])
        ns = t0 + round(t * 1e9)
        fields = CLOUD_FIELDS
        if clutter_tag is not None:
            rows = np.column_stack((rows, np.full(len(rows), clutter_tag(t))))
            fields = (*fields, 'clutter_removal')
        writer.write('/radar/live_points',
                     serialize_message(make_cloud(rows, stamp(ns), fields=fields)), ns)
    del writer


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    pytest.importorskip('rosbag2_py')
    from replay_walk import Recording
    bag = tmp_path_factory.mktemp('cal') / 'walk'
    write_bag(bag)
    return Data(Recording(str(bag)))


@pytest.fixture(scope='module')
def turning_data(tmp_path_factory):
    pytest.importorskip('rosbag2_py')
    from replay_walk import Recording
    bag = tmp_path_factory.mktemp('cal') / 'turn'
    # turns in place, left then right every 4 s (a constant rate can't tell a delay from yaw)
    write_bag(bag, path(speed=0.0, rate=lambda t: 0.8 if int(t // 4) % 2 == 0 else -0.8))
    return Data(Recording(str(bag)))


def test_clutter_on_frames_are_not_used_for_calibration(tmp_path):
    pytest.importorskip('rosbag2_py')
    from replay_walk import Recording

    bag = tmp_path / 'mixed'
    write_bag(bag, clutter_tag=lambda t: 0.0 if t < 4 else (1.0 if t < 8 else 0.5))
    data = Data(Recording(str(bag)))
    used_times = data.stamps[data.idx] * 1e-9 - 1000

    assert np.any(used_times < 4)
    assert not np.any((used_times >= 4) & (used_times < 8))
    assert np.any(used_times >= 8)


def test_check_bag_skips_calibration_when_walking_only_with_clutter_on(tmp_path):
    pytest.importorskip('rosbag2_py')
    from check_bag import check

    bag = tmp_path / 'clutter_on'
    write_bag(bag, clutter_tag=lambda _: 1.0)
    output = []
    redo, _ = check(str(bag), out=output.append)

    assert not redo
    assert any('calibration: skipped (no usable radar returns while walking' in line
               for line in output)


def test_mount_matrix_round_trips():
    m = (0.3, -0.1, 0.2, 0.3, -0.2, 0.1)
    assert matrix_mount(mount_matrix(*m)) == pytest.approx(m)


def test_reads_the_bag_mount(data):
    assert data.bag_mount == pytest.approx(BAG_MOUNT, abs=1e-6)


def test_recovers_mount_yaw_pitch_xy_and_the_pose_delay(data):
    # Act
    state, curves, checks, _, fitted = calibrate([data], data.bag_mount)
    # Assert
    assert state['offset'] == pytest.approx(DELAY, abs=0.03)
    assert math.degrees(state['yaw']) == pytest.approx(4.0, abs=1.0)
    assert math.degrees(state['pitch']) == pytest.approx(8.0, abs=3.0)
    assert state['x'] == pytest.approx(TRUE_MOUNT[0], abs=0.05)
    assert state['y'] == pytest.approx(TRUE_MOUNT[1], abs=0.05)
    assert not within(curves['yaw'])[2] and not within(curves['offset'])[2]


def test_turning_in_place_keeps_the_radar_off_the_turn_axis(turning_data):
    # Act
    state, _, _, _, _ = calibrate([turning_data], turning_data.bag_mount)
    # Assert: the fitted mount still explains the Doppler of the walls, and the delay is found
    assert doppler_cost([turning_data], *state_args(state)) is not None
    assert state['offset'] == pytest.approx(DELAY, abs=0.04)
    assert state['x'] == pytest.approx(TRUE_MOUNT[0], abs=0.1)
