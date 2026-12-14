"""Detector branches the other detection tests do not reach."""
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rigsa_alpha.detection import (COAST_S, MAX_DBSCAN_POINTS, MAX_SPEED, MIN_POINTS, PREDICT_S,
                                   BackgroundMask, Cluster, Detector, Track, _EGO_VELOCITY_OMITTED,
                                   _ParkedSlowMotion, _SlowTrajectory, assign, dbscan,
                                   merge_close)

ROOM = dict(gate=2.0, lost_after=4.0, reacquire_s=15.0, reacquire_m=3.0, eps=0.6)
STILL, WALKING = (0.0, 0.0), (0.5, 0.0)     # radar velocity in the map


def open_room():
    return BackgroundMask(np.zeros((320, 280), dtype=np.int8), 0.05, (-2.0, -8.0))


def blob(rng, x, y, n, vr=0.0, db=22.0, std=0.04):
    """n tight radar points around (x, y) as an (N, 5) map-frame array."""
    return np.column_stack([rng.normal(x, std, n), rng.normal(y, std, n), np.full(n, 1.0),
                            np.full(n, db), np.full(n, vr)])


def walking_frames(rng, n=20):
    return [blob(rng, 1.0 + 0.04 * k, 0.0, 4) for k in range(n)]


def feed(det, frames, t0=0.0, dt=0.1):
    alerts = []
    for k, pts in enumerate(frames):
        alerts += det.update(pts, t0 + k * dt, sensor_xy=(0.0, 0.0))
    return alerts


# ------------------------------------------------------------------------- set_state

def test_set_state_changes_only_the_track_with_that_event():
    # Arrange
    det = Detector(open_room(), **ROOM)
    rng = np.random.default_rng(1)
    first = feed(det, walking_frames(rng))[0]
    other = Track('P9', (5.0, 5.0), 0.0)
    other.event = first.event + 1
    det.tracks.append(other)
    # Act
    det.set_state(first.event, 'ack')
    # Assert
    assert first.state == 'ack'
    assert other.state == 'new'


def test_set_state_also_reaches_a_recently_lost_track():
    # Arrange: person walks, then nothing for longer than lost_after, so the track is "lost"
    det = Detector(open_room(), **ROOM)
    rng = np.random.default_rng(1)
    first = feed(det, walking_frames(rng))[0]
    feed(det, [np.zeros((0, 5))] * 50, t0=2.0)
    assert det.tracks == [] and [tr for tr, _ in det.lost] == [first]
    # Act
    det.set_state(first.event, 'false_alarm')
    # Assert
    assert first.state == 'false_alarm'


def test_set_state_unknown_event_changes_nothing():
    # Arrange
    det = Detector(open_room(), **ROOM)
    rng = np.random.default_rng(1)
    first = feed(det, walking_frames(rng))[0]
    # Act
    det.set_state(999, 'ack')
    # Assert
    assert first.state == 'new'


# ------------------------------------------------------------------------ update input

@pytest.mark.parametrize('frame_doppler_comp', [False, True])
def test_update_accepts_xyz_only_points(frame_doppler_comp):
    # Arrange: (N, 3) frames, no intensity or velocity columns
    rng = np.random.default_rng(1)
    det = Detector(open_room(), static_doppler=0.3, frame_doppler_comp=frame_doppler_comp, **ROOM)
    # Act: explicit unknown ego motion must not drop points that lack measured Doppler.
    alerts = []
    for k in range(20):
        pts = blob(rng, 1.0 + 0.04 * k, 0.0, 4)[:, :3]
        alerts += det.update(pts, k / 10, sensor_xy=(0.0, 0.0), sensor_vel=None)
    # Assert
    assert len(alerts) == 1


@pytest.mark.parametrize('velocity', [STILL, WALKING, None], ids=['parked', 'moving', 'unknown'])
def test_cr_on_admits_a_one_bin_return_only_with_parked_pose(velocity):
    det = Detector(None, static_doppler=0.3, adaptive_static_doppler=True, clutter_map_hits=3.0)
    radial = 0.125 - (velocity[0] if velocity is not None else 0.0)
    cloud = np.array([[4.0, 0.0, 1.0, 22.0, radial]])
    det.update(cloud, 0.0, (0.0, 0.0), velocity, clutter_removed=True)
    foreground = det.frames[-1].points
    if velocity == STILL:
        np.testing.assert_array_equal(foreground, cloud)
    else:
        assert len(foreground) == 0


@pytest.mark.parametrize('ego', [dict(sensor_vel=STILL), dict(sensor_xy=STILL)],
                         ids=['missing pose', 'omitted velocity'])
def test_cr_on_does_not_accept_uncompensated_doppler_without_antenna_motion(ego):
    det = Detector(None, static_doppler=0.3)
    cloud = np.array([[4.0, 0.0, 1.0, 22.0, 0.125]])
    det.update(cloud, 0.0, clutter_removed=True, **ego)
    assert len(det.frames[-1].points) == 0


def test_cr_on_preserves_previously_learned_clutter_but_does_not_learn_from_people():
    det = Detector(None, static_doppler=0.3, clutter_map_hits=3.0)
    wall = np.array([[4.0, 0.0, 1.0, 22.0, 0.0]])
    for k in range(10):
        det.update(wall, k / 10, (0.0, 0.0), STILL)
    person = np.array([[5.0, 0.0, 1.0, 22.0, 0.125 - WALKING[0]]])
    # Motion resumes before the hardware tag switches off. Filter as moving but don't learn.
    for k in range(10, 25):
        det.update(person, k / 10, (0.0, 0.0), WALKING, clutter_removed=True)

    # After the switch, a wall sidelobe and a fast step now both pass the Doppler filter.
    # Only the previously learned wall should be removed by the map.
    person[:, 4] = 0.0
    det.update(np.vstack((wall, person)), 2.5, (0.0, 0.0), WALKING)
    np.testing.assert_array_equal(det.frames[-1].points, person)


def test_clutter_tags_produce_the_same_slow_walker_alert_live_and_in_replay(monkeypatch):
    pytest.importorskip('rclpy')
    pytest.importorskip('tf2_ros')
    from rclpy.time import Time
    from tf2_ros import Buffer
    from rigsa_alpha.common import CLOUD_FIELDS, make_cloud, make_tf
    from rigsa_alpha.detector_node import DetectorNode, cloud_pose

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    from replay_walk import field_params, replay, stamp_ns

    buffer = Buffer()
    for parent, child, height in [('map', 'base_link', 0.), ('base_link', 'radar_link', 1.)]:
        tf = make_tf(Time().to_msg(), parent, child, (0.0, 0.0, height))
        buffer.set_transform_static(tf, 'clutter-test')

    live, widths = [], []
    node = SimpleNamespace(
        detector=Detector(None, **field_params()), tf_buffer=buffer, base_velocities=(),
        room=False, publish_tracks=lambda *args: None,
        raise_alert=lambda tr, robot, stamp: live.append((stamp_ns(stamp), tr.id, tuple(tr.pos))),
        fg_pub=SimpleNamespace(publish=lambda msg: widths.append(msg.width)))
    clouds = []
    for k in range(24):
        when = Time(nanoseconds=10_000_000_000 + k * 100_000_000)
        tag = (None, 0.0, 0.5)[k % 3] if k < 12 else 1.0
        points = np.tile([3.9 - k * 0.02, 0.4, 0.0, 24.0, -0.125], (8, 1))
        fields = CLOUD_FIELDS
        if tag is not None:
            points = np.column_stack((points, np.full(len(points), tag)))
            fields = (*fields, 'clutter_removal')
        msg = make_cloud(points, when.to_msg(), fields=fields)
        clouds.append(msg)
        DetectorNode.process(node, msg, when, *cloud_pose(buffer, msg.header.frame_id, when))

    rec = SimpleNamespace(clouds=clouds, base_velocities=(), buffer=buffer)
    [recorded] = replay(rec, field_params())['alerts']
    [(stamp, tid, pos)] = live
    assert widths[:12] == [0] * 12 and widths[12:] == [8] * 12
    assert recorded['t'] == pytest.approx(1.7)  # half a second from the first confirmed-on frame
    assert recorded['t'] == pytest.approx((stamp - stamp_ns(clouds[0].header.stamp)) * 1e-9)
    assert (recorded['track'], recorded['x'], recorded['y']) == (tid, *pos)


@pytest.mark.parametrize('invalid_doppler', [False, True])
def test_ego_doppler_fit_removes_walls_and_recovers_two_walkers_ground_doppler(invalid_doppler):
    sensor = np.array([8.3, -2.7])
    true_vel = np.array([0.55, -0.12])
    tf_vel = (0.94, 0.02)
    xy = np.column_stack([np.full(32, 3.0), np.linspace(-2, 2, 32)])
    xy = np.vstack([xy, np.column_stack([np.linspace(2.7, 2.8, 6), np.full(6, -1.8)]),
                    np.column_stack([np.linspace(4.0, 4.1, 6), np.full(6, 1.8)])])
    ray = xy / np.linalg.norm(xy, axis=1, keepdims=True)
    ground = np.repeat([0.0, -0.6, 0.9], [32, 6, 6])
    pts = np.column_stack([sensor + xy, np.ones(len(xy)), np.full(len(xy), 20.0),
                           ground - ray @ true_vel])
    det = Detector(None, static_doppler=0.3, frame_doppler_comp=True, ego_doppler_fit=True)

    if invalid_doppler:
        invalid = pts[:1].copy()
        invalid[:, 4] = np.nan
        sample = np.vstack([pts, invalid])
    else:
        sample = pts
    det.update(sample, 1.0, sensor, tf_vel)

    frame = det.frames[-1]
    np.testing.assert_array_equal(frame.points, pts[32:])
    np.testing.assert_allclose(frame.compensated, ground[32:], atol=1e-12)


@pytest.mark.parametrize('count,span', [(30, 0.0), (30, 0.08), (14, 1.0)])
def test_ego_doppler_fit_keeps_tf_without_enough_widely_spread_returns(count, span):
    angles = np.linspace(-span / 2, span / 2, count)
    ray = np.column_stack([np.cos(angles), np.sin(angles)])
    tf_vel = (0.35, 0.35)
    measured = -(ray @ [0.6, 0.0])
    pts = np.column_stack([3 * ray, np.ones(count), np.full(count, 20.0), measured])
    det = Detector(None, frame_doppler_comp=True, ego_doppler_fit=True)

    det.update(pts, 1.0, (0.0, 0.0), tf_vel)

    np.testing.assert_allclose(det.frames[-1].compensated, measured + ray @ tf_vel)


def test_ego_doppler_fit_does_not_remove_two_walkers_moving_with_the_radar():
    bearings = np.concatenate([np.linspace(center - 0.04, center + 0.04, 12)
                               for center in (-0.35, 0.35)])
    ray = np.column_stack([np.cos(bearings), np.sin(bearings)])
    # Both walkers have zero radar-relative Doppler. These two narrow groups span 45 degrees
    # together but are not enough evidence that the antenna is stationary in the room.
    pts = np.column_stack([3 * ray, np.ones(24), np.full(24, 20.0), np.zeros(24)])
    det = Detector(None, static_doppler=0.3, ego_doppler_fit=True)

    det.update(pts, 1.0, (0.0, 0.0), (0.48, 0.0))

    np.testing.assert_array_equal(det.frames[-1].points, pts)


# --------------------------------------------------------------------------- cluster

def test_cluster_doppler_separates_people_moving_in_opposite_directions():
    # Arrange: two people at the same spot, one walking towards and one away from the radar
    rng = np.random.default_rng(2)
    acc = np.vstack([blob(rng, 2.0, 0.0, 8, vr=1.0), blob(rng, 2.0, 0.3, 8, vr=-1.0)])
    # Act
    together = Detector(open_room(), eps=0.6).cluster(acc)
    apart = Detector(open_room(), eps=0.6, doppler_k=1.0).cluster(acc)
    # Assert
    assert len(together) == 1
    assert len(apart) == 2


@pytest.mark.parametrize('compensate, speed_known, sizes', [
    (False, True, [6, 6]),
    (True, True, [12]),
    (True, False, [12]),  # position-only when past and present speeds cannot be compared
])
def test_clustering_compares_doppler_in_each_frames_own_motion(compensate, speed_known, sizes):
    rng = np.random.default_rng(42)
    det = Detector(None, eps=0.4, doppler_k=1.0, frame_doppler_comp=compensate)
    # A walker recedes at +0.8 m/s in both frames; the radar changes from approaching to receding.
    for i, ego in enumerate((1.3, -0.3)):
        pts = blob(rng, 3.0 + 0.08 * i, 0.0, 6, vr=0.8 - ego, std=0.0)
        sensor_vel = (ego, 0.0) if i == 0 or speed_known else None
        det.update(pts, i/10, sensor_xy=(0.0, 0.0), sensor_vel=sensor_vel)
    assert sorted(c.n for c in det.clusters) == sizes
    assert det.frames[-1].points[:, 4] == pytest.approx(np.full(6, 1.1))


@pytest.mark.parametrize('compensate, alert_count', [(False, 0), (True, 1)])
def test_doppler_confirmation_does_not_apply_new_ego_motion_to_old_points(compensate, alert_count):
    rng = np.random.default_rng(43)
    det = Detector(None, static_doppler=0.3, doppler_check_m=0.15, frame_doppler_comp=compensate)
    # Closing walker, but the B2 changes direction just before confirmation.
    alerts = []
    radar_x = 0.0
    for i, ego in enumerate((-1.2, -1.2, -1.2, -1.2, 1.2)):
        radar_x += ego / 10
        pts = blob(rng, 4.0 - 0.08 * i, 0.0, 8, vr=-0.8 - ego, std=0.0)
        alerts += det.update(pts, i/10, sensor_xy=(radar_x, 0.0), sensor_vel=(ego, 0.0))
    assert len(alerts) == alert_count


FIELD_STATIC = dict(static_doppler=0.3, tracker='kalman')


def test_startup_static_returns_do_not_accumulate_before_ego_velocity_is_known():
    rng = np.random.default_rng(59)
    static = blob(rng, 2.0, 0.0, 8)
    det = Detector(None, **FIELD_STATIC)
    alerts = []
    for frame in range(8):
        alerts += det.update(static, frame / 10, sensor_xy=(0.0, 0.0),
                             sensor_vel=None if frame < 2 else STILL)
    assert alerts == []


def test_static_filter_keeps_position_only_callers_that_omit_ego_velocity():
    rng = np.random.default_rng(60)
    det = Detector(None, **FIELD_STATIC)
    assert [tr.id for tr in feed(det, walking_frames(rng))] == ['P1']


@pytest.mark.parametrize('direction', [1, -1])
def test_static_wrap_rejects_multiple_aliases_without_changing_mover_doppler(direction):
    rng = np.random.default_rng(59)
    det = Detector(None, **FIELD_STATIC, frame_doppler_comp=True,
                   wrap_static_doppler=True, doppler_period=4.0)
    # At high speed a static return can cross the ambiguity boundary twice, in either
    # direction. A mover outside the static uncertainty band should keep its Doppler.
    wall = blob(rng, 3.0, 0.0, 8, vr=direction * 1.9, std=0.0)
    walker = blob(rng, 4.0, 0.0, 8, vr=direction * 0.1, std=0.0)
    det.update(np.vstack((wall, walker)), 0.0, sensor_xy=(0.0, 0.0),
               sensor_vel=(direction * 6.1, 0.0))
    [cluster] = det.clusters
    assert cluster.pos == pytest.approx((4.0, 0.0))
    assert cluster.ground_doppler == pytest.approx(direction * 6.2)


def seen_with(pts, sensor_xy, sensor_vel, ground):
    """pts with the radar-relative Doppler that makes their ground Doppler `ground`."""
    ray = pts[:, :2] - np.asarray(sensor_xy)
    out = pts.copy()
    out[:, 4] = ground - (ray @ np.asarray(sensor_vel)) / np.hypot(ray[:, 0], ray[:, 1])
    return out


@pytest.mark.parametrize('opts, x, speeds, db, fresh', [
    ({'track_refresh_doppler': 0.24}, 2.15, [0.26, 0.27], 22.0, True),
    ({'track_refresh_doppler': 0.24}, 2.15, [0.26, -0.27], 22.0, False),
    ({'track_refresh_doppler': 0.24}, 2.15, [0.23, 0.27], 22.0, False),
    ({'track_refresh_doppler': 0.24}, 2.15, [0.26, 0.27], 10.0, False),
    ({'track_refresh_doppler': 0.24}, 2.70, [0.26, 0.27], 22.0, False),
    ({}, 2.15, [0.26, 0.27], 22.0, False),
])
def test_slow_returns_refresh_a_recent_person_without_moving_them(opts, x, speeds, db, fresh):
    rng = np.random.default_rng(71)
    radar = (0.0, 0.0)
    det = Detector(None, snr_db=16.0, **FIELD_STATIC, **opts)
    strong = seen_with(blob(rng, 2.0, 0.0, 6, std=0.0), radar, WALKING, 0.8)
    for k in range(5):
        det.update(strong, k / 10, radar, WALKING)
    person, = det.confirmed_tracks()
    # Remove all older foreground before supplying only slow returns.
    for k in range(5, 9):
        det.update(np.empty((0, 5)), k / 10, radar, WALKING)
    last = person.last
    slow = seen_with(blob(rng, x, 0.0, 2, db=db, std=0.0), radar, WALKING, speeds)
    assert det.update(slow, 0.9, radar, WALKING) == []
    assert person.last == (0.9 if fresh else last)
    assert person.pos == pytest.approx((2.0, 0.0))


@pytest.mark.parametrize('age, speeds, fresh', [
    (1.0, [0.26, 0.27], True),
    (1.0, [0.13, 0.14], False),
    (1.0, [0.13, 0.14, -0.15], False),
    (2.1, [0.13, 0.14, 0.15], True),
    (2.1, [0.26, 0.27], False),
    (2.6, [0.13, 0.14, 0.15], False),
])
def test_weak_refresh_needs_more_support_and_a_recent_cluster(monkeypatch, age, speeds, fresh):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(71)
    radar = (0.0, 0.0)
    det = Detector(None, lost_after=4.0, track_refresh_doppler=0.24,
                   track_refresh_doppler_weak=0.125, **FIELD_STATIC)
    strong = blob(rng, 2.0, 0.0, 6, vr=0.8, std=0.0)
    for k in range(5):
        det.update(strong, k / 10, radar, STILL)
    person, = det.confirmed_tracks()
    last = person.last
    slow = seen_with(blob(rng, 2.15, 0.0, len(speeds), std=0.0), radar, STILL, speeds)

    assert det.update(slow, last + age, radar, STILL) == []
    assert person.last == (last + age if fresh else last)
    assert person.pos == pytest.approx((2.0, 0.0))


def test_slow_returns_cannot_make_a_held_person_claim_a_crossing_person(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(73)
    radar = (0.0, 0.0)
    det = Detector(None, track_refresh_doppler=0.24, static_hold_s=30.0, **FIELD_STATIC)
    strong = blob(rng, 2.0, 0.0, 6, vr=0.8, std=0.0)
    slow = blob(rng, 2.0, 0.0, 2, vr=0.26, std=0.0)
    crossing = blob(rng, 4.4, 0.0, 6, vr=-0.8, std=0.0)

    for k in range(5):
        det.update(strong, k / 10, radar, STILL)
    person, = det.confirmed_tracks()
    for k in range(5, 19):
        det.update(slow, k / 10, radar, STILL)
    assert person.last == 1.8

    # Beyond static_radius but inside the old person's wide, unmeasured moving gate.
    alerts = []
    for k in range(19, 24):
        alerts += det.update(crossing, k / 10, radar, STILL)
    newcomer, = alerts
    assert newcomer.id != person.id
    assert newcomer.pos == pytest.approx((4.4, 0.0))
    assert person.pos == pytest.approx((2.0, 0.0))


@pytest.mark.parametrize('tracker', ['kalman', 'greedy'])
def test_sparse_seated_person_keeps_id_when_another_person_walks_by(monkeypatch, tracker):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(77)
    radar = (0.0, 0.0)
    det = Detector(None, tracker=tracker, static_doppler=0.3, static_hold_s=30.0,
                   clutter_map_hits=15.0)
    for k in range(20):
        walking = blob(rng, 2.0 + 0.08 * k, 0.0, 8, vr=0.8, std=0.0)
        det.update(walking, k / 10, radar, STILL)
    person, = det.confirmed_tracks()

    seated = blob(rng, 3.52, 0.0, 2, std=0.0)
    for k in range(20, 50):
        det.update(seated, k / 10, radar, STILL)
    assert person.life == 'static'
    alerts = []
    for k in range(50, 56):
        passing = blob(rng, 3.52 + 0.05 * (k - 50), 1.25, 8, vr=0.65, std=0.0)
        alerts += det.update(np.vstack((seated, passing)), k / 10, radar, STILL)

    newcomer, = alerts
    assert newcomer.id != person.id
    assert set(det.confirmed_tracks()) == {person, newcomer}
    assert person.pos == pytest.approx((3.52, 0.0), abs=0.05)


def test_lateral_arrival_is_not_an_echo_of_a_person_already_out_of_range(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(79)
    radar = (0.0, 0.0)
    det = Detector(None, tracker='kalman', ghost_filter=True, ghost_ratio=2.0,
                   radial_reacquire=True, max_range=6.5, lost_after=6.0, reacquire_m=4.0)
    for k in range(18):
        outgoing = blob(rng, 4.7 + 0.10 * k, 0.0, 8, vr=1.0, std=0.0)
        det.update(outgoing, k / 10, radar, STILL)
    person, = det.confirmed_tracks()
    for k in range(18, 53):
        det.update(np.empty((0, 5)), k / 10, radar, STILL)

    alerts = []
    for k in range(53, 59):
        arriving = blob(rng, 5.85, 2.30 + 0.03 * (k - 53), 6, vr=0.6, std=0.0)
        alerts += det.update(arriving, k / 10, radar, STILL)

    newcomer, = alerts
    assert newcomer.id != person.id
    assert set(det.confirmed_tracks()) == {person, newcomer}


def test_repeated_radar_timestamp_cannot_prove_a_gesture():
    rng = np.random.default_rng(80)
    radar = (0.0, 0.0)
    det = Detector(None, static_doppler=0.3, doppler_k=0.75, ghost_filter=True,
                   new_track_min_points=9)
    torso = blob(rng, 3.0, 0.0, 6, std=0.0)
    alerts = []
    for sign in (-1, -1, 1, 1, -1):
        hand = blob(rng, 3.1, 0.0, 2, vr=0.8 * sign, std=0.0)
        alerts += det.update(np.vstack((torso, hand)), 1.0, radar, STILL)
    assert alerts == []


def test_repeated_radar_timestamp_cannot_prove_a_sparse_walk():
    rng = np.random.default_rng(81)
    radar = (0.0, 0.0)
    det = Detector(None, static_doppler=0.3, ghost_filter=True, new_track_min_points=10,
                   doppler_check_m=0.15, snr_db=16.0)
    alerts = []
    for k in range(6):
        weak = blob(rng, 3.0 + 0.1 * k, 0.0, 2, vr=0.8, db=17.0, std=0.0)
        alerts += det.update(weak, 1.0, radar, STILL)
    assert alerts == []


def test_gesture_history_is_bounded_even_during_a_burst_of_unique_timestamps():
    rng = np.random.default_rng(82)
    det = Detector(None, static_doppler=0.3, doppler_k=0.75, ghost_filter=True,
                   new_track_min_points=10)
    quiet = blob(rng, 3.0, 0.0, 6, std=0.0)
    hand = blob(rng, 3.1, 0.0, 2, vr=0.8, std=0.0)
    scan = np.vstack((quiet, hand))
    for k in range(100):
        det.update(scan, k / 100, (0.0, 0.0), STILL)
    assert len(det._gestures) <= 32


def test_slow_returns_cannot_create_or_indefinitely_refresh_a_track():
    rng = np.random.default_rng(72)
    radar = (0.0, 0.0)
    det = Detector(None, track_refresh_doppler=0.24, lost_after=1.6, **FIELD_STATIC)
    strong = blob(rng, 2.0, 0.0, 6, vr=0.8, std=0.0)
    slow = blob(rng, 2.0, 0.0, 6, vr=0.26, std=0.0)
    for k in range(5):
        det.update(strong, k / 10, radar, STILL)
    person, = det.confirmed_tracks()
    alerts = []
    for k in range(5, 50):
        alerts += det.update(slow, k / 10, radar, STILL)

    assert person.last > 1.0  # the return can extend the track briefly
    assert det.confirmed_tracks() == []
    assert alerts == []


@pytest.mark.parametrize('hits, walking, alert_count', [
    (0.0, True, 1),     # map off: the chair becomes a person
    (15.0, True, 0),    # learned while standing, dropped while walking
    (15.0, False, 1),   # standing: the map never drops anything
])
def test_furniture_seen_static_is_not_confirmed_when_its_doppler_turns_noisy(
        hits, walking, alert_count):
    rng = np.random.default_rng(50)
    det = Detector(None, clutter_map_hits=hits, **FIELD_STATIC)
    alerts, t = [], 0.0
    # Arrange: the B2 stands; a chair 5 m ahead returns zero Doppler for 2 s
    for _ in range(20):
        alerts += det.update(blob(rng, 5.0, 2.0, 8, std=0.0), t, sensor_xy=(0.0, 0.0),
                             sensor_vel=STILL)
        t += 0.1
    # Act: an ego-motion error gives the chair 0.6 m/s of ground Doppler
    vel = WALKING if walking else STILL
    for _ in range(20):
        pts = seen_with(blob(rng, 5.0, 2.0, 8, std=0.0), (0.0, 0.0), vel, 0.6)
        alerts += det.update(pts, t, sensor_xy=(0.0, 0.0), sensor_vel=vel)
        t += 0.1
    # Assert
    assert len(alerts) == alert_count


@pytest.mark.parametrize('guard, ground, step, alert_count', [
    (0.0, -0.5, 0.00, 1),
    (0.25, -0.5, 0.00, 0),
    (0.25, -0.5, 0.07, 1),
    (0.25, -1.4, 0.00, 1),
    (0.25, 0.5, 0.00, 1),
])
def test_distant_confirmation_needs_more_than_ego_like_doppler_near_clutter(
        guard, ground, step, alert_count):
    # Arrange: repeated static sightings, below the threshold for dropping a clutter cell.
    rng = np.random.default_rng(66)
    radar = (0.0, 0.0)
    det = Detector(None, clutter_map_hits=15.0, clutter_confirm_m=guard, **FIELD_STATIC)
    for k in range(6):
        det.update(blob(rng, 5.2, 0.0, 8, std=0.0), k / 10, sensor_xy=radar, sensor_vel=STILL)

    # Act: the candidate has Doppler while the radar moves; it may or may not move in the map.
    alerts = []
    for k in range(10):
        pts = blob(rng, 5.4 - step * k, 0.0, 8, std=0.0)
        pts = seen_with(pts, radar, WALKING, ground)
        alerts += det.update(pts, (6 + k) / 10, sensor_xy=radar, sensor_vel=WALKING)

    # Assert: only a near-static, ego-like Doppler return is denied a new alert.
    assert len(alerts) == alert_count


@pytest.mark.parametrize('enabled, alert_frames', [(False, [4, 10, 34]), (True, [10])])
def test_parked_echo_filter_keeps_the_near_walker_without_extra_alerts(
        monkeypatch, enabled, alert_frames):
    # Arrange: a short first reflection, then a direct walker and a weaker echo to the side.
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(75)
    det = Detector(None, parked_echo_filter=enabled, id_merge_m=2.5, **FIELD_STATIC)

    # Act: the far and near returns briefly overlap, then a separate echo arrives later.
    alerts = []
    for k in range(35):
        points = []
        if k < 7:
            points.append(blob(rng, 5.8 - 0.07 * k, 0.0, 10, vr=-0.7, std=0.0))
        if k >= 6:
            points.append(blob(rng, 1.5 + 0.015 * k, 0.1, 16, vr=0.5, std=0.0))
        if k >= 30:
            points.append(blob(rng, 3.2, -2.7, 6, vr=0.5, std=0.0))
        for tr in det.update(np.vstack(points), k / 10, (0.0, 0.0), STILL):
            alerts.append((k, tr.id))

    # Assert: the near walker alerts on time and keeps their ID while the later echo is visible.
    assert [k for k, _ in alerts] == alert_frames
    assert {tr.id for tr in det.confirmed_tracks()} == {tid for k, tid in alerts if k >= 10}


@pytest.mark.parametrize('enabled, lateral, expected', [
    (False, 0.0, {'P1', 'P2'}),
    (True, 0.0, {'P1'}),
    (True, 0.6, {'P1', 'P2'}),
])
def test_radial_reacquire_keeps_returning_id_but_not_for_a_side_by_side_walker(
        monkeypatch, enabled, lateral, expected):
    # Arrange: one person confirms at 4 m, then disappears briefly.
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(77)
    det = Detector(None, gate=0.28, new_track_min_points=10, ghost_filter=True, ghost_ratio=2.0,
                   radial_reacquire=enabled)
    radar = (0.0, 0.0)
    for k in range(5):
        det.update(blob(rng, 4.0, 0.0, 20, std=0.0), k / 10, radar, STILL)
    [first] = det.confirmed_tracks()
    det.set_state(first.event, 'ack')

    # Act: a strong return comes back just in front of P1 or from a second person to the side.
    # A weak return at P1's old position resumes after the new hypothesis is ready.
    alerts = set()
    for k in range(11):
        x = 3.5 if k < 5 or lateral else 3.5 - 0.08 * (k - 4)
        y = lateral + (0.2 if lateral and k >= 5 else 0.0)
        points = blob(rng, x, y, 30, std=0.0)
        if k >= 5:
            points = np.vstack((points, blob(rng, 4.0, 0.0, 6, std=0.0)))
        alerts.update(tr.id for tr in det.update(points, 0.75 + k / 10, radar, STILL))

    # Assert: a handoff keeps the active target and acknowledgement, not the weak old return.
    tracks = {tr.id: tr for tr in det.confirmed_tracks()}
    assert tracks.keys() == expected
    assert alerts == expected - {'P1'}
    assert tracks['P1'].state == 'ack'
    assert tracks['P1'].pos[0] == pytest.approx(x if expected == {'P1'} else 4.0, abs=0.1)
    if 'P2' in tracks:
        assert tracks['P2'].pos == pytest.approx((x, y), abs=0.1)


def test_strong_fresh_return_reuses_the_unobserved_held_walkers_id(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(78)
    det = Detector(None, tracker='kalman', ghost_filter=True, radial_reacquire=True,
                   static_hold_s=30.0, static_speed=0.6, static_radius=1.5,
                   lost_after=6.0, new_track_min_points=10, doppler_check_m=0.15)
    radar = (0.0, 0.0)
    for k in range(5):
        points = blob(rng, 4.0 + 0.03 * k, 0.0, 10, vr=0.5, std=0.0)
        det.update(points, k / 10, radar, STILL)
    [first] = det.confirmed_tracks()
    det.set_state(first.event, 'ack')
    det.update(np.empty((0, 5)), 4.2, radar, STILL)
    assert first.life == 'static'

    # A tentative track has wandered off a distant echo and now claims the returning
    # walker's clusters. Its distant seed suggests the opposite of their recent Doppler.
    tentative = Track(None, (3.4, 0.0), 4.3)
    tentative.origin = np.array([6.0, 0.0])
    det.tracks.append(tentative)
    alerts = []
    for k in range(6):
        x = 3.42 + 0.03 * k
        points = blob(rng, x, 0.0, 30, vr=0.5, std=0.0)
        alerts.extend(det.update(points, 4.4 + k / 10, radar, STILL))

    [returned] = det.confirmed_tracks()
    assert alerts == []
    assert (returned.id, returned.state, returned.life) == (first.id, 'ack', 'moving')
    assert returned.pos == pytest.approx((x, 0.0), abs=0.1)


def test_a_tracked_walker_keeps_its_track_through_learned_clutter():
    rng = np.random.default_rng(51)
    det = Detector(None, clutter_map_hits=15.0, **FIELD_STATIC)
    t, radar = 0.0, (0.0, -3.0)
    wall = np.vstack([blob(rng, x, 0.0, 2, std=0.0) for x in np.arange(3.0, 5.01, 0.25)])
    # Arrange: a static wall segment from x = 3 to 5 m is learned
    for _ in range(20):
        det.update(wall, t, sensor_xy=radar, sensor_vel=STILL)
        t += 0.1
    # Act: while the B2 walks, a walker is confirmed before the wall, then walks along it
    alerts, in_clutter = [], []
    for k in range(60):
        x = 1.0 + 0.08 * k
        pts = seen_with(blob(rng, x, 0.0, 8, std=0.0), radar, WALKING, 0.6)
        alerts += det.update(pts, t, sensor_xy=radar, sensor_vel=WALKING)
        if 3.5 <= x <= 4.5:
            in_clutter.append(det.confirmed_tracks()[0].pos[0] - x)
        t += 0.1
    # Assert: one person, and the track keeps up with the walker inside the clutter cells
    assert len(alerts) == 1
    assert in_clutter and max(abs(d) for d in in_clutter) < 0.5


@pytest.mark.parametrize('age, protected', [(0.2, True), (0.4, False)])
def test_clutter_allows_a_centroid_jump_only_after_a_recent_cluster_hit(
        monkeypatch, age, protected):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(53)
    radar = (0.0, 0.0)
    det = Detector(None, clutter_map_hits=15.0, kf_meas=0.6, track_refresh_doppler=0.24,
                   **FIELD_STATIC)
    wall = blob(rng, 3.25, 1.0, 8, std=0.0)
    for k in range(20):
        det.update(wall, k / 10, sensor_xy=radar, sensor_vel=STILL)
    person_points = blob(rng, 2.0, 1.0, 8, vr=0.6, std=0.0)
    for k in range(20, 31):
        det.update(person_points, k / 10, sensor_xy=radar, sensor_vel=STILL)
    person, = det.confirmed_tracks()

    # A slow return keeps presence current but must not give a stale position the wider radius.
    slow = seen_with(person_points, radar, STILL, 0.27)
    det.update(slow, 3.0 + age - 0.1, sensor_xy=radar, sensor_vel=STILL)
    assert person.last == pytest.approx(3.0 + age - 0.1)

    # The walker now returns in the learned cell, 1.25 m from the last matched cluster.
    mover = seen_with(wall, radar, WALKING, 0.6)
    for k in range(3):
        assert not det.update(mover, 3.0 + age + k / 10, sensor_xy=radar, sensor_vel=WALKING)
    if protected:
        assert person.pos[0] > 2.5
    else:
        assert person.pos[0] == pytest.approx(2.0)


def test_a_person_who_stood_still_is_not_dropped_as_clutter_when_they_walk_on():
    rng = np.random.default_rng(52)
    det = Detector(None, clutter_map_hits=15.0, **FIELD_STATIC)
    t = 0.0
    # Arrange: a walker is confirmed, then stands at (3, 1) for 4 s (zero Doppler): the track is
    # lost after 1.5 s, so the static returns go on for 2.5 s without a live track
    for k in range(10):
        det.update(blob(rng, 2.2 + 0.08 * k, 1.0, 8, vr=0.6, std=0.0), t, sensor_xy=(0.0, 0.0),
                   sensor_vel=STILL)
        t += 0.1
    assert det.confirmed_tracks()
    for _ in range(40):
        det.update(blob(rng, 3.0, 1.0, 8, std=0.0), t, sensor_xy=(0.0, 0.0), sensor_vel=STILL)
        t += 0.1
    assert not det.confirmed_tracks()
    # Act: the person walks on from that spot while the B2 walks too
    pts = seen_with(blob(rng, 3.0, 1.0, 8, std=0.0), (0.0, 0.0), WALKING, 0.6)
    det.update(pts, t, sensor_xy=(0.0, 0.0), sensor_vel=WALKING)
    # Assert: their returns are still foreground, not clutter
    assert len(det.frames[-1].points) == 8


@pytest.mark.parametrize('n, kept', [(8, 0), (9, 1)])
def test_cluster_far_clusters_need_more_points(n, kept):
    # Arrange: at 6 m from the radar a cluster needs MIN_POINTS + 1.0 * (6 - 2) = 9 points
    assert MIN_POINTS == 5
    rng = np.random.default_rng(3)
    det = Detector(open_room(), min_points_per_m=1.0, min_points_r0=2.0)
    # Act
    clusters = det.cluster(blob(rng, 6.0, 0.0, n, std=0.0), sensor_xy=(0.0, 0.0))
    # Assert: the limit is strict, exactly 9 points still counts
    assert len(clusters) == kept


def test_cluster_near_clusters_keep_the_basic_point_limit():
    # Arrange: at 1 m the extra requirement is negative, 6 points are enough
    rng = np.random.default_rng(3)
    det = Detector(open_room(), min_points_per_m=1.0, min_points_r0=2.0)
    # Act
    clusters = det.cluster(blob(rng, 1.0, 0.0, 6, std=0.0), sensor_xy=(0.0, 0.0))
    # Assert
    assert len(clusters) == 1


def test_cluster_absorb_merges_two_blobs_of_one_person():
    # Arrange: two blobs 0.8 m apart, further than eps so DBSCAN keeps them apart
    rng = np.random.default_rng(4)
    acc = np.vstack([blob(rng, 2.0, 0.0, 8), blob(rng, 2.8, 0.0, 8)])
    # Act
    split = Detector(open_room(), eps=0.5).cluster(acc)
    merged = Detector(open_room(), eps=0.5, absorb_m=1.2).cluster(acc)
    # Assert: the merged blob has all points, at their centre
    assert len(split) == 2
    assert len(merged) == 1
    assert merged[0].n == 16
    assert merged[0].pos == pytest.approx([2.4, 0.0], abs=0.1)


@pytest.mark.parametrize('tracker', ['greedy', 'kalman'])
@pytest.mark.parametrize('fresh_confirm, observations, alert_frames', [
    (False, {0, 1}, [4]),        # two returns can sustain five overlapping-window hits
    (True, {0, 1}, []),          # a separate person visible throughout is not fresh support
    (True, {0, 2, 4}, [4]),      # three distinct frames are enough, even with gaps
    (True, {0, 4, 7, 9}, [9]),   # at frame 7, frame 0 has already aged out
])
def test_confirmation_uses_recent_returns_from_the_same_track(tracker, fresh_confirm,
                                                              observations, alert_frames):
    rng = np.random.default_rng(42)
    det = Detector(None, tracker=tracker, fresh_confirm=fresh_confirm)
    alerts = []
    for frame in range(10):
        pts = blob(rng, 6.0, 1.0, 8, std=0.0)
        if frame in observations:
            pts = np.vstack((pts, blob(rng, 2.0, 1.0, 8, std=0.0)))
        alerts.extend((frame, alert.pos[0]) for alert in det.update(pts, frame / 10))
    assert [frame for frame, x in alerts if x < 4.0] == alert_frames
    assert [frame for frame, x in alerts if x > 4.0] == [4]


def test_moving_radar_does_not_confirm_a_fading_weak_cluster_without_new_returns():
    rng = np.random.default_rng(42)
    det = Detector(None, tracker='kalman', new_track_min_points=10, static_doppler=0.3)
    alerts = []
    for frame, count in enumerate([10, 6, 0, 0, 0, 6]):
        pts = blob(rng, 3.0, 0.0, count, vr=-0.9, std=0.0)
        alerts.extend(frame for _ in det.update(pts, frame / 10, (0.04 * frame, 0.0), WALKING))
    # The seed fades below 10 points by the fifth vote; the next real return can confirm it.
    assert alerts == [5]


def test_fresh_returns_in_an_absorbed_blob_count_for_the_merged_track():
    rng = np.random.default_rng(43)
    det = Detector(None, eps=0.2, absorb_m=0.65, tracker='kalman', fresh_confirm=True)
    # The third return forms a separate DBSCAN blob that belongs to the same person.
    positions = {0: 2.0, 2: 2.0, 4: 2.5}
    alerts = []
    for frame in range(5):
        pts = (blob(rng, positions[frame], 1.0, 8, std=0.0) if frame in positions
               else np.empty((0, 5)))
        alerts.extend(frame for _ in det.update(pts, frame / 10))
    assert alerts == [4]


# --------------------------------------------------------------------------- tracking

@pytest.mark.parametrize('tracker,report_sigma', [('greedy', 0.0), ('kalman', 0.5)])
def test_reporting_freezes_after_coast_without_new_returns(tracker, report_sigma):
    rng = np.random.default_rng(92)
    det = Detector(None, tracker=tracker, report_doppler_sigma=report_sigma)
    alerts = []
    for k in range(8):
        pts = blob(rng, 3.0 + 0.1 * k, 0.0, 8, vr=1.0, std=0.0)
        alerts += det.update(pts, k / 10, (0.0, 0.0), STILL)
    [track] = alerts
    last_report = track.pos.copy()

    # A dropped span of clouds leaves old returns in the accumulator (>COAST_S old).
    det.update(np.empty((0, 5)), 1.3, (0.0, 0.0), STILL)

    assert track.pos == pytest.approx(last_report)
    assert track.last_cluster == pytest.approx(1.3)  # reused returns can still support detection


@pytest.mark.parametrize('report_sigma', [0.0, 0.5])
def test_first_cluster_after_coasting_does_not_apply_stale_position_lead(report_sigma):
    rng = np.random.default_rng(93)
    det = Detector(None, tracker='kalman', eps=0.7, report_doppler_sigma=report_sigma)
    alerts = []
    for k in range(8):
        pts = blob(rng, 3.0 + 0.04 * k, 0.0, 8, vr=1.0, std=0.0)
        alerts += det.update(pts, k / 10, (0.0, 0.0), STILL)
    [track] = alerts

    # No clouds arrive during the gap. The next one uses old returns in the position cluster.
    pts = blob(rng, 3.55, 0.0, 8, vr=1.0, std=0.0)
    assert not det.update(pts, 1.3, (0.0, 0.0), STILL)

    assert det.confirmed_tracks() == [track]
    assert track.hit_speed > 0.1
    assert track.pos == pytest.approx(track._pos)


def test_kf_doppler_update_does_not_remeasure_the_same_returns_on_an_empty_frame():
    rng = np.random.default_rng(94)
    baseline = Detector(None, tracker='kalman')
    enhanced = Detector(None, tracker='kalman', kf_doppler_update=0.3, report_doppler_sigma=0.5,
                        ego_doppler_fit=True)
    for k in range(5):
        pts = blob(rng, 3.0 + 0.04 * k, 0.0, 8, vr=1.4, std=0.0)
        for det in (baseline, enhanced):
            det.update(pts, k / 10, (0.0, 0.0), STILL)

    for det in (baseline, enhanced):
        det.update(np.empty((0, 5)), 0.5, (0.0, 0.0), STILL)
    [reference] = baseline.confirmed_tracks()
    [track] = enhanced.confirmed_tracks()
    assert track.vel == pytest.approx(reference.vel)

    pts = blob(rng, 3.24, 0.0, 8, vr=1.4, std=0.0)
    for det in (baseline, enhanced):
        det.update(pts, 0.6, (0.0, 0.0), STILL)
    assert track.vel[0] > reference.vel[0] + 0.1


def test_greedy_distance_is_scaled_for_a_static_track():
    # Arrange: static tracks accept points up to static_radius, gate scaled to match
    det = Detector(open_room(), gate=1.2, static_radius=1.5)
    moving, static = Track('a', (0.0, 0.0), 0.0), Track('b', (0.0, 0.0), 0.0)
    static.life = 'static'
    # Act
    d_moving = det.distance(moving, np.array([1.5, 0.0]), 0.0)
    d_static = det.distance(static, np.array([1.5, 0.0]), 0.0)
    # Assert: exactly at the edge of static_radius gives exactly the gate
    assert d_moving == pytest.approx(1.5)
    assert d_static == pytest.approx(1.2)


def test_greedy_association_matches_the_closer_track_first():
    # Arrange: two tracks, one cluster between them but closer to the second
    det = Detector(open_room(), gate=1.2)
    a, b = Track('a', (0.0, 0.0), 0.0), Track('b', (1.0, 0.0), 0.0)
    det.tracks = [a, b]
    # Act
    used_t, used_c = det.associate_greedy([Cluster(np.array([0.7, 0.0]), 6)], 0.1)
    # Assert
    assert (used_t, used_c) == ({1}, {0})
    assert b.n_points == 6
    assert a.n_points == 0


def test_kf_predict_moves_a_track_by_its_velocity():
    # Arrange
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (0.0, 0.0), 0.0)
    tr.kf_P = np.eye(4)
    tr.kf_x = np.array([0.0, 0.0, 1.0, 0.0])
    # Act: exactly PREDICT_S since the last update, still predicted
    det.kf_predict(tr, PREDICT_S)
    # Assert
    assert tr.kf_x[:2] == pytest.approx([1.0, 0.0])
    assert tr.kf_t == PREDICT_S


def test_kf_predict_stops_a_track_unseen_for_longer_than_predict_s():
    # Arrange
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (0.0, 0.0), 0.0)
    tr.kf_P = np.eye(4)
    tr.kf_x = np.array([0.0, 0.0, 1.0, 0.0])
    # Act: just past the limit, the velocity is dropped before predicting
    det.kf_predict(tr, PREDICT_S + 0.01)
    # Assert
    assert tr.kf_x[:2] == pytest.approx([0.0, 0.0])


def test_kf_predict_does_not_move_a_static_track():
    # Arrange
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (2.0, 1.0), 0.0)
    tr.life = 'static'
    tr.kf_P = np.eye(4)
    tr.kf_x = np.array([2.0, 1.0, 1.0, 1.0])
    # Act
    det.kf_predict(tr, 0.5)
    # Assert
    assert tr.kf_x[:2] == pytest.approx([2.0, 1.0])


def test_kf_predict_ignores_a_time_that_is_not_after_the_last_update():
    # Arrange
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (0.0, 0.0), 1.0)
    tr.kf_P = np.eye(4)
    tr.kf_x = np.array([0.0, 0.0, 1.0, 0.0])
    # Act: dt == 0 is the boundary
    det.kf_predict(tr, 1.0)
    # Assert: nothing changed
    assert tr.kf_x.tolist() == [0.0, 0.0, 1.0, 0.0]
    assert tr.kf_P.tolist() == np.eye(4).tolist()


def test_kf_predict_caps_the_speed_estimate():
    # Arrange
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (0.0, 0.0), 0.0)
    tr.kf_P = np.eye(4)
    tr.kf_x = np.array([0.0, 0.0, 5.0, 0.0])
    # Act
    det.kf_predict(tr, 0.1)
    # Assert
    assert np.linalg.norm(tr.vel) == pytest.approx(MAX_SPEED)


def test_associate_kalman_starts_the_filter_of_a_track_that_has_none():
    # Arrange: a track created without Kalman state, e.g. by the greedy tracker
    det = Detector(open_room(), tracker='kalman')
    tr = Track('a', (0.0, 0.0), 0.0)
    det.tracks = [tr]
    # Act
    used_t, used_c = det.associate_kalman([Cluster(np.array([0.1, 0.0]), 7)], 0.1)
    # Assert
    assert tr.kf_P is not None
    assert (used_t, used_c) == ({0}, {0})
    assert tr.n_points == 7


@pytest.mark.parametrize('jump, claimed', [(0.0, True), (2.5, False)])
def test_a_coasting_track_cannot_claim_a_cluster_beyond_kf_max_jump(jump, claimed):
    rng = np.random.default_rng(60)
    det = Detector(None, tracker='kalman', lost_after=4.0, kf_max_jump_m=jump)
    t = 0.0
    # Arrange: a walker is confirmed near (2, 0), then gives no returns for 2 s (coasting)
    for k in range(10):
        det.update(blob(rng, 1.6 + 0.04 * k, 0.0, 8, std=0.0), t)
        t += 0.1
    [person] = det.confirmed_tracks()
    for _ in range(20):
        det.update(np.zeros((0, 5)), t)
        t += 0.1
    held = person.pos.copy()
    # Act: someone else appears 3.4 m away
    det.update(blob(rng, held[0] + 3.4, 0.0, 8, std=0.0), t)
    # Assert: without the cap the coasting track jumps onto them; with it, it stays put
    assert (np.linalg.norm(person.pos - held) > 1.0) == claimed


@pytest.mark.parametrize('jump, points, new_person', [
    (0.0, 12, False), (2.5, 12, True), (2.5, 6, False),
])
def test_weak_tentative_coast_does_not_inherit_a_new_person(jump, points, new_person):
    # Arrange: a weak tentative track has been coasting for more than 3 s.
    rng = np.random.default_rng(61)
    det = Detector(None, tracker='kalman', lost_after=6.0, new_track_min_points=10,
                   doppler_check_m=0.15, kf_tentative_jump_m=jump)
    old = Track(None, (1.0, 0.0), 0.0)
    old.n_points = 6
    det.tracks = [old]
    # Act: an approaching cluster appears far away, contradicting the old track's jump.
    alerts = []
    for k in range(8):
        pts = blob(rng, 4.5 - 0.13 * k, 0.0, points, vr=-0.8, std=0.0)
        alerts += det.update(pts, 3.4 + 0.1 * k, sensor_xy=(0.0, 0.0), sensor_vel=(0.0, 0.0))
    # Assert: an independent strong cluster alerts; weak returns may still extend the old track.
    assert len(alerts) == int(new_person)
    assert (old.last_cluster == 0.0) == new_person


def test_a_held_person_resumes_before_a_stale_weak_tentative_track_claims_their_return():
    rng = np.random.default_rng(62)
    det = Detector(None, tracker='kalman', lost_after=6.0, static_hold_s=30.0,
                   static_radius=1.5, new_track_min_points=10, kf_tentative_jump_m=2.5)
    held = Track('P1', (3.8, 0.0), 0.0)
    held.confirmed, held.life, held.n_points = True, 'static', 15
    weak_echo = Track(None, (6.2, 0.0), 0.0)
    weak_echo.n_points = 6
    det.tracks = [held, weak_echo]

    # The first returning cluster is too weak to seed a track and arrives within 0.5 m
    # of the held position. The stale echo could reach it only via its grown uncertainty.
    det.update(blob(rng, 4.3, 0.0, 6, std=0.0), 4.5)
    [person] = det.confirmed_tracks()
    assert person.id == 'P1' and person.life == 'moving'
    assert person.pos == pytest.approx((4.3, 0.0), abs=0.1)


@pytest.mark.parametrize('weight', [0.0, 1.0])
def test_associate_kalman_leaves_a_cluster_outside_the_gate_unmatched(weight):
    # Matching Doppler cannot override the position gate.
    det = Detector(open_room(), tracker='kalman', doppler_assoc_weight=weight)
    det.tracks = [Track('a', (0.0, 0.0), 0.0)]
    # Act
    cluster = Cluster(np.array([8.0, 8.0]), 7, ground_doppler=0.0)
    used_t, used_c = det.associate_kalman([cluster], 0.1, sensor_xy=(0.0, 0.0))
    # Assert
    assert (used_t, used_c) == (set(), set())


@pytest.mark.parametrize('weight, sensor_vel, out_x, in_x', [
    (0.0, (0.8, 0.0), 3.0, 3.2),
    (1.0, None, 3.0, 3.2),  # no ego estimate: use the positional match
    (1.0, (0.8, 0.0), 3.1, 3.1),
])
def test_kalman_assignment_uses_corrected_doppler_to_keep_crossing_ids(
        weight, sensor_vel, out_x, in_x):
    rng = np.random.default_rng(44)
    det = Detector(None, tracker='kalman', doppler_k=1.0, doppler_assoc_weight=weight)
    outgoing = Track('P1', (3.0, 0.0), 0.0)
    incoming = Track('P2', (3.2, 0.0), 0.0)
    for tr, vx in ((outgoing, 1.0), (incoming, -1.0)):
        tr.kf_x[2] = vx
        tr.kf_P = np.diag([0.09, 0.09, 0.16, 0.16])
        tr.confirmed = True
    det.tracks = [outgoing, incoming]
    pts = np.vstack([blob(rng, 3.2, 0.0, 8, vr=0.2, std=0.0),
                     blob(rng, 3.0, 0.0, 8, vr=-1.8, std=0.0)])
    det.update(pts, 0.0, sensor_xy=(0.0, 0.0), sensor_vel=sensor_vel)
    assert outgoing.pos[0] == pytest.approx(out_x)
    assert incoming.pos[0] == pytest.approx(in_x)


@pytest.mark.parametrize('angle_deg, ids', [(0.0, 2), (5.0, 1)])
def test_far_walker_whose_centroid_jumps_sideways_keeps_one_id(monkeypatch, angle_deg, ids):
    # Arrange: walker 6 m away; for 6 frames the centroid is 0.7 m off across the line of sight,
    # which a 15 degree beam can do but kf_meas = 0.15 m does not allow. One frame per cluster,
    # so the jump is not diluted by older frames.
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(60)
    det = Detector(None, tracker='kalman', kf_meas=0.15, kf_meas_angle_deg=angle_deg)
    frames = [blob(rng, 6.0 + 0.04 * k, 0.7 if 12 <= k < 18 else 0.0, 12) for k in range(26)]
    # Act
    alerts = feed(det, frames)
    # Assert
    assert len({a.id for a in alerts}) == ids


def test_kf_meas_angle_leaves_a_clusters_near_the_radar_isotropic():
    # Arrange: at 1 m, range * 5 degrees = 0.09 m is below kf_meas
    det = Detector(None, tracker='kalman', kf_meas=0.3, kf_meas_angle_deg=5.0)
    # Act
    R = det.measurement_cov(np.array([0.0, 1.0]), (0.0, 0.0))
    # Assert
    assert R == pytest.approx(np.eye(2) * 0.09)


def test_kf_meas_angle_widens_noise_across_the_line_of_sight_only():
    # Arrange: cluster straight ahead along +y at 6 m
    det = Detector(None, tracker='kalman', kf_meas=0.3, kf_meas_angle_deg=5.0)
    # Act
    R = det.measurement_cov(np.array([0.0, 6.0]), (0.0, 0.0))
    # Assert
    assert R[0, 0] == pytest.approx((6.0 * np.radians(5.0)) ** 2)
    assert R[1, 1] == pytest.approx(0.09)


# ----------------------------------------------------------------------------- assign

def test_assign_hungarian_minimises_the_total_cost():
    # Arrange: greedy would take the 1 first; the cheapest total is 5 + 2
    cost = np.array([[1.0, 5.0], [2.0, 1e9]])
    # Act
    pairs = assign(cost, 1e9)
    # Assert
    assert sorted((int(r), int(c)) for r, c in pairs) == [(0, 1), (1, 0)]


def test_assign_without_scipy_falls_back_to_greedy(monkeypatch):
    # Arrange: make "from scipy.optimize import ..." raise ImportError
    monkeypatch.setitem(sys.modules, 'scipy.optimize', None)
    cost = np.array([[1.0, 5.0], [2.0, 1e9]])
    # Act
    pairs = assign(cost, 1e9)
    # Assert: cheapest pair first, then nothing else fits
    assert [(int(r), int(c)) for r, c in pairs] == [(0, 0)]


def test_assign_without_scipy_matches_each_row_and_column_once(monkeypatch):
    # Arrange
    monkeypatch.setitem(sys.modules, 'scipy.optimize', None)
    cost = np.array([[1.0, 2.0], [1.5, 3.0]])
    # Act
    pairs = assign(cost, 1e9)
    # Assert
    assert [(int(r), int(c)) for r, c in pairs] == [(0, 0), (1, 1)]


# --------------------------------------------------------------------------- reacquire

def confirmed_track(tid, pos, last):
    tr = Track(tid, pos, last)
    tr.confirmed = True
    return tr


def test_reacquire_takes_over_a_coasting_track_and_removes_it():
    # Arrange: old track not updated for more than COAST_S, new one 1 m away
    det = Detector(open_room(), **ROOM)
    old, new = confirmed_track('P1', (0.0, 0.0), 0.0), Track('x', (1.0, 0.0), 1.0)
    det.tracks = [old, new]
    # Act
    found = det.reacquire(new, 1.0)
    # Assert
    assert found is old
    assert det.tracks == [new]


def test_reacquire_ignores_a_track_updated_within_coast_s():
    # Arrange: boundary, exactly COAST_S since the last update is not coasting yet
    det = Detector(open_room(), **ROOM)
    old, new = confirmed_track('P1', (0.0, 0.0), 1.0 - COAST_S), Track('x', (1.0, 0.0), 1.0)
    det.tracks = [old, new]
    # Act
    found = det.reacquire(new, 1.0)
    # Assert
    assert found is None
    assert det.tracks == [old, new]


@pytest.mark.parametrize('dist, taken', [(2.99, True), (3.0, False)])
def test_reacquire_distance_limit_is_strict(dist, taken):
    # Arrange: reacquire_m is 3.0 in ROOM
    det = Detector(open_room(), **ROOM)
    old, new = confirmed_track('P1', (0.0, 0.0), 0.0), Track('x', (dist, 0.0), 1.0)
    det.tracks = [old, new]
    # Act
    found = det.reacquire(new, 1.0)
    # Assert
    assert (found is old) is taken


def test_reacquire_prefers_the_nearest_candidate():
    # Arrange: a coasting track 2 m away and a lost track 1 m away
    det = Detector(open_room(), **ROOM)
    coasting = confirmed_track('P1', (2.0, 0.0), 0.0)
    lost = confirmed_track('P2', (-1.0, 0.0), 0.0)
    new = Track('x', (0.0, 0.0), 1.0)
    det.tracks = [coasting, new]
    det.lost = [(lost, 0.5)]
    # Act
    found = det.reacquire(new, 1.0)
    # Assert: the lost track wins and leaves the lost list
    assert found is lost
    assert det.lost == []
    assert coasting in det.tracks


@pytest.mark.parametrize('radar_moving, arrival_x, speed, taken', [
    (True, 2.5, 0.0, False),    # a return that stays put across the room is not the held person
    (True, 2.5, 1.0, True),     # a walker can have left the hold unseen
    (False, 2.5, 0.0, True),    # a parked radar sees a person who stopped somewhere else
    (True, 1.0, 0.0, True),     # within static_radius of the hold
])
def test_reacquire_hands_a_held_id_to_a_distant_arrival_only_if_it_moves(
        radar_moving, arrival_x, speed, taken):
    # Arrange: a held track not updated for 4 s; its static_radius is 1.5 m
    det = Detector(open_room(), **ROOM)
    old, new = confirmed_track('P1', (0.0, 0.0), 0.0), Track('x', (arrival_x, 0.0), 4.0)
    old.life, new.hit_speed = 'static', speed
    det.tracks = [old, new]
    # Act
    found = det.reacquire(new, 4.0, radar_moving=radar_moving)
    # Assert
    assert (found is old) is taken


def test_reacquire_can_use_range_travel_when_a_held_return_has_an_immature_speed_fit():
    det = Detector(open_room(), **ROOM)
    old = confirmed_track('P1', (0.0, 0.0), 0.0)
    old.life = 'static'
    new = Track(None, (2.1, 0.0), 3.0)
    new.hit_speed = 0.22
    new.last_cluster_pos, new.cluster_stamp = np.array((2.45, 0.0)), 3.4
    new.last_fresh = 3.4
    det.tracks = [old, new]
    assert det.reacquire(new, 3.4, (-1.0, 0.0), radar_moving=True) is old


def test_reacquire_rejects_a_wall_at_the_lost_walkers_expected_position():
    det = Detector(open_room(), **ROOM)
    old = confirmed_track('P1', (0.0, 0.0), 0.0)
    old.hit_vel, old.hit_speed = np.array((1.0, 0.0)), 1.0
    det.lost = [(old, 2.0)]
    new = Track(None, (2.5, 0.0), 2.5)
    new.hit_speed = 0.15
    new.cluster_stamp, new.last_fresh = 2.9, 2.9
    new.last_cluster_pos = np.array((2.53, 0.0))
    det.tracks = [new]
    assert det.reacquire(new, 2.9, (-1.0, 0.0), radar_moving=True) is None
    assert det.lost == [(old, 2.0)]


# ----------------------------------------------------------------- update: new tracks

@pytest.mark.parametrize('tolerance, second_speed, know_ego, range_offset, noisy, expected', [
    (0.0, -0.5, True, 0.0, False, 2),     # too strong for the point-count rule alone
    (0.15, -0.5, True, 0.0, False, 1),    # same corrected Doppler, different raw Doppler
    (0.15, 0.5, True, 0.0, False, 2),     # opposite radial motion: a second walker
    (0.15, -0.5, False, 0.0, False, 2),   # ego motion unknown
    (0.15, -0.5, True, -1.3, True, 1),    # off-range echo whose Doppler briefly disagrees
])
def test_ghost_filter_can_check_corrected_doppler_for_sidelobes(
        tolerance, second_speed, know_ego, range_offset, noisy, expected):
    rng = np.random.default_rng(54)
    det = Detector(None, ghost_filter=True, ghost_ratio=0.5, ghost_doppler_match=tolerance)
    ego = (0.0, 1.0)
    angle = np.deg2rad(30)
    alert_y = []
    for frame in range(8):
        t = frame / 10
        sensor = (0.0, t)
        person = blob(rng, 4.0 - 0.5 * t, t, 10)
        r = 4.0 + second_speed * t + range_offset
        second = blob(rng, r * np.cos(angle), t + r * np.sin(angle), 6)
        speed = 0.5 if noisy and frame == 4 else second_speed
        pts = np.vstack([seen_with(person, sensor, ego, -0.5),
                         seen_with(second, sensor, ego, speed)])
        alerts = det.update(pts, t, sensor_xy=sensor, sensor_vel=ego if know_ego else None)
        alert_y.extend(tr.pos[1] for tr in alerts)
    assert len(alert_y) == expected
    assert alert_y[0] < 0.8


@pytest.mark.parametrize('clutter_removed', [False, True], ids=['cr-off-moving', 'cr-on-parked'])
@pytest.mark.parametrize('radius, second_speed, expected_ids', [
    pytest.param(2.25, 0.55, ['P1'], id='matching-split-reuses-id'),
    pytest.param(0.0, 0.55, ['P1', 'P2'], id='merge-disabled'),
    pytest.param(2.25, -0.55, ['P1', 'P2'], id='opposite-doppler-alerts'),
])
def test_identity_merge_only_reuses_an_id_for_a_weaker_track_with_matching_ground_doppler(
        radius, second_speed, expected_ids, clutter_removed):
    rng = np.random.default_rng(61)
    ego = STILL if clutter_removed else (0.0, 1.6)
    det = Detector(None, tracker='kalman', id_merge_m=radius,
                   static_doppler=0.3 if clutter_removed else 0.0)
    alerts = []
    for frame in range(22):
        t = frame / 10
        radar = (0.0, ego[1] * t)
        parts = []
        if frame < 15:
            main = blob(rng, 3.0 + 0.55 * t, 0.0, 18)
            parts.append(seen_with(main, radar, ego, 0.55))
        if frame >= 7:
            second = blob(rng, 4.2 + second_speed * t, 1.3, 7)
            parts.append(seen_with(second, radar, ego, second_speed))
        alerts += det.update(np.vstack(parts), t, sensor_xy=radar, sensor_vel=ego,
                             clutter_removed=clutter_removed)
        if frame == 6:
            det.set_state(alerts[0].event, 'ack')
        if frame == 13:
            visible = det.confirmed_tracks()
            assert [tr.id for tr in visible] == expected_ids
            assert visible[0].pos[1] == pytest.approx(0.0, abs=0.2)
    assert [tr.id for tr in alerts] == expected_ids
    if len(expected_ids) == 1:
        (visible,) = det.confirmed_tracks()
        assert visible.pos[1] == pytest.approx(1.3, abs=0.2)
        assert (visible.id, visible.event, visible.state) == ('P1', 1, 'ack')


@pytest.mark.parametrize('ratio, speed, expected', [
    pytest.param(1.4, 0.55, 1, id='just-strong-enough-to-merge'),
    pytest.param(0.0, 0.55, 2, id='not-strong-enough-without-override'),
    pytest.param(1.4, -0.55, 2, id='override-cannot-merge-opposite-motion'),
])
def test_id_merge_strength_changes_the_required_point_ratio(monkeypatch, ratio, speed, expected):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(67)
    det = Detector(None, eps=0.2, id_merge_m=2.25, id_merge_strength=ratio)
    alerts = []
    for frame in range(13):
        t = frame / 10
        parts = [blob(rng, 3.0 + 0.55 * t, 0.0, 14, vr=0.55, std=0.0)]
        if frame >= 7:
            parts.append(blob(rng, 4.7 + speed * t, 0.0, 10, vr=speed, std=0.0))
        alerts.extend(det.update(np.vstack(parts), t, sensor_xy=(0.0, 0.0), sensor_vel=(0.0, 0.0)))
    assert len(alerts) == expected
    assert len(det.confirmed_tracks()) == expected


@pytest.mark.parametrize('tol, bearing, speed, known_ego, persistent, expected', [
    pytest.param(0.45, 0, 0.55, True, True, 1, id='stronger-behind-echo'),
    pytest.param(0.0, 0, 0.55, True, True, 2, id='disabled'),
    pytest.param(0.45, 6, 0.55, True, True, 2, id='different-bearing'),
    pytest.param(0.45, 0, -0.55, True, True, 2, id='opposite-direction'),
    pytest.param(0.45, 0, 0.55, False, True, 2, id='unknown-ego-motion'),
    pytest.param(0.45, 0, 0.55, True, False, 2, id='only-two-matches'),
])
def test_doppler_can_defer_a_stronger_return_directly_behind_a_person(
        monkeypatch, tol, bearing, speed, known_ego, persistent, expected):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(68)
    ego = (0.0, 1.2)
    det = Detector(None, ghost_filter=True, ghost_ratio=2.0, ghost_behind_doppler=tol)
    angle = np.radians(bearing)
    alerts = []
    for frame in range(13):
        t = frame / 10
        sensor = (0.0, ego[1] * t)
        person = blob(rng, 3.0 + 0.55 * t, sensor[1], 10, std=0.0)
        parts = [seen_with(person, sensor, ego, 0.55)]
        if frame >= 7:
            r = 5.2 + speed * t
            behind = blob(rng, r * np.cos(angle), sensor[1] + r * np.sin(angle), 25, std=0.0)
            doppler = speed if persistent or frame in (10, 11) else -speed
            parts.append(seen_with(behind, sensor, ego, doppler))
        alerts.extend(det.update(np.vstack(parts), t, sensor_xy=sensor,
                                 sensor_vel=ego if known_ego else None))
    assert len(alerts) == expected
    assert alerts[0].pos[0] < 4.0


@pytest.mark.parametrize('tol, bearing, speed, expected', [
    pytest.param(0.25, 30, 0.55, 1, id='stronger-angle-return-keeps-event'),
    pytest.param(0.0, 30, 0.55, 2, id='disabled'),
    pytest.param(0.25, 30, -0.55, 2, id='opposite-direction'),
    pytest.param(0.25, 55, 0.55, 2, id='different-angle'),
])
def test_same_range_doppler_coherence_can_keep_the_event_when_the_stronger_return_switches(
        monkeypatch, tol, bearing, speed, expected):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(69)
    ego = (0.0, 1.2)
    det = Detector(None, ghost_filter=True, ghost_ratio=2.0, lost_after=0.6,
                   id_merge_angle_doppler=tol)
    angle = np.radians(bearing)
    alerts = []
    for frame in range(28):
        t = frame / 10
        sensor = (0.0, ego[1] * t)
        parts = []
        if frame < 20:
            main = blob(rng, 6.0 + 0.55 * t, sensor[1], 12, std=0.0)
            parts.append(seen_with(main, sensor, ego, 0.55))
        if frame >= 7:
            r = (6.0 if speed > 0 else 7.5) + speed * t
            n = 8 if frame < 15 else 32
            side = blob(rng, r * np.cos(angle), sensor[1] + r * np.sin(angle), n, std=0.0)
            parts.append(seen_with(side, sensor, ego, speed))
        alerts.extend(det.update(np.vstack(parts), t, sensor_xy=sensor, sensor_vel=ego))
        if frame == 6:
            det.set_state(alerts[0].event, 'ack')
        if frame == 18:
            assert len(det.confirmed_tracks()) == expected

    assert len(alerts) == expected
    (current,) = det.confirmed_tracks()
    assert current.pos[1] > 4.0
    if expected == 1:
        assert (current.id, current.event, current.state) == ('P1', 1, 'ack')


@pytest.mark.parametrize('absorb_m, tracks', [(1.2, 1), (0.0, 2)])
def test_update_blob_near_a_confirmed_track_does_not_start_a_second_person(absorb_m, tracks):
    # Arrange: a confirmed person at (2, 0); a new blob 1 m away is outside the small gate
    rng = np.random.default_rng(5)
    det = Detector(open_room(), gate=0.3, absorb_m=absorb_m)
    known = Track('P1', (2.0, 0.0), 0.0)
    known.confirmed = True
    det.tracks = [known]
    # Act
    det.update(blob(rng, 3.0, 0.0, 8), 0.1, sensor_xy=(0.0, 0.0))
    # Assert: absorbed when absorb_m covers the 1 m, otherwise tracked as a new candidate
    assert len(det.tracks) == tracks


def test_update_same_person_after_a_short_gap_keeps_id_and_raises_no_new_alert():
    # Arrange: walks, disappears for 4.5 s (longer than lost_after, shorter than reacquire_s),
    # then reappears close to where they vanished
    rng = np.random.default_rng(1)
    frames = walking_frames(rng)
    frames += [np.zeros((0, 5))] * 45
    frames += [blob(rng, 1.8 + 0.04 * k, 0.0, 4) for k in range(20)]
    det = Detector(open_room(), **ROOM)
    # Act
    alerts = feed(det, frames)
    # Assert
    assert len(alerts) == 1
    (tr,) = det.confirmed_tracks()
    assert (tr.id, tr.event) == (alerts[0].id, alerts[0].event) == ('P1', 1)


@pytest.mark.parametrize('use_scipy', [True, False], ids=['scipy', 'numpy'])
def test_dbscan_keeps_shared_border_with_the_first_component_across_row_blocks(
        monkeypatch, use_scipy):
    if not use_scipy:
        monkeypatch.setattr('rigsa_alpha.detection._cdist', None)
    # The origin is a non-core return exactly eps from a core in each component.
    # DBSCAN must not join the components or reassign the border when it finds the second.
    x = np.r_[0.0, np.arange(60) * 2.0 + 10.0, 1.0, [2.0] * 4, -1.0, [-2.0] * 4]
    labels = dbscan(np.column_stack((x, np.zeros(len(x)), np.zeros(len(x)))), eps=1.0)

    assert labels[0] == labels[61] == 0
    assert (labels[1:61] == -1).all()
    assert (labels[61:66] == 0).all()
    assert (labels[66:] == 1).all()


def test_dense_radar_voxels_preserve_support_for_two_people():
    rng = np.random.default_rng(92)
    det = Detector(None, new_track_min_points=10)
    returns = MAX_DBSCAN_POINTS // 2 + 1
    pts = np.vstack((blob(rng, 2.0, -1.0, returns, std=0),
                     blob(rng, 2.0, 1.0, returns, std=0)))
    alerts = feed(det, [pts] * 8)

    assert {a.id for a in alerts} == {'P1', 'P2'}
    assert sorted(a.pos[1] for a in alerts) == [-1.0, 1.0]
    assert all(a.n_points >= returns for a in alerts)


def test_dense_parked_cr_clouds_do_not_keep_departed_tracks_or_returns():
    rng = np.random.default_rng(92)
    det = Detector(None, static_doppler=0.3, lost_after=0.6, reacquire_s=0.8,
                   parked_slow_mover=True)
    cloud = np.vstack((blob(rng, 2.0, -1.0, 512, vr=0.125),
                       blob(rng, 2.0, 1.0, 512, vr=0.125)))
    empty = cloud[:0]
    alerts = []

    for k in range(10):
        alerts.extend(det.update(cloud, k / 10, STILL, STILL, clutter_removed=True))
        assert sum(len(frame.points) for frame in det.frames) <= 4 * len(cloud)
    assert sorted(round(tr.pos[1]) for tr in alerts) == [-1, 1]

    for k in range(10, 30):
        assert not det.update(empty, k / 10, STILL, STILL, clutter_removed=True)
        if k >= 13:
            assert not det.clusters
    assert not (det.tracks or det.lost)


def test_merge_close_revisits_rejected_pair_after_centroid_moves():
    clusters = [Cluster(np.asarray(pos), 5, 0.0, False)
                for pos in [(0.0, 0.0), (0.95, -0.35), (0.95, 0.35)]]
    [merged] = merge_close(clusters, 1.0)
    assert merged.n == 15
    assert merged.pos == pytest.approx((1.9 / 3, 0.0))


def test_clutter_map_does_not_keep_every_cell_on_a_long_patrol():
    rng = np.random.default_rng(92)
    det = Detector(None, clutter_map_hits=15.0, **FIELD_STATIC)
    for k in range(1_600):
        sensor = (float(k), 0.0)
        points = seen_with(blob(rng, sensor[0] + 3.0, 0.0, 6, std=0.0),
                           sensor, WALKING, 0.0)
        det.update(points, 5.0 * k, sensor, WALKING)
        assert len(det.clutter) <= 500


def test_clutter_expiry_preserves_recently_relearned_cells():
    rng = np.random.default_rng(92)
    det = Detector(None, clutter_map_hits=3.0, **FIELD_STATIC)
    radar = (0.0, 0.0)
    stale = blob(rng, 3.0, 0.0, 6, std=0.0)
    recent = blob(rng, 4.0, 0.0, 6, std=0.0)
    both = np.vstack((stale, recent))
    for k in range(5):
        det.update(both, k / 10, radar, STILL)
    for k in range(12):
        det.update(recent, 2499.0 + k / 10, radar, STILL)

    det.update(seen_with(both, radar, WALKING, 0.6), 2500.2, radar, WALKING)

    assert len(det.clutter) == 1
    np.testing.assert_array_equal(det.frames[-1].points[:, 0], stale[:, 0])


def test_clutter_expiry_preserves_evidence_that_can_rebuild_past_threshold():
    rng = np.random.default_rng(92)
    det = Detector(None, clutter_map_hits=3.0, **FIELD_STATIC)
    radar = (0.0, 0.0)
    static = blob(rng, 3.0, 0.0, 6, std=0.0)
    empty = static[:0]
    for k in range(5):
        det.update(static, k / 10, radar, STILL)
    # Force a sweep once even a capped cell is below both thresholds. The old
    # evidence still matters: three new hits alone decay to slightly less than 3.
    for k in range(10):
        det.update(empty, 190.0 + k / 10, radar, STILL)
    for k in range(3):
        det.update(static, 191.0 + k / 10, radar, STILL)

    det.update(seen_with(static, radar, WALKING, 0.6), 191.3, radar, WALKING)

    assert not len(det.frames[-1].points)


@pytest.mark.parametrize('age, protected', [(0.9, True), (1.0, False)])
def test_expired_lost_tracks_no_longer_protect_clutter(age, protected):
    rng = np.random.default_rng(93)
    det = Detector(None, clutter_map_hits=15.0, reacquire_s=1.0, **FIELD_STATIC)
    radar = (0.0, 0.0)
    static = blob(rng, 4.0, 0.0, 8, std=0.0)
    for k in range(20):
        det.update(static, k / 10, radar, STILL)
    det.lost = [(confirmed_track('P1', (4.0, 0.0), 0.0), 2.0)]

    det.update(seen_with(static, radar, WALKING, 0.6), 2.0 + age, radar, WALKING)

    assert bool(len(det.frames[-1].points)) == protected


def test_doppler_echo_history_drops_pairs_when_a_track_retires(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(94)
    det = Detector(None, gate=0.4, lost_after=0.15, ghost_filter=True, ghost_doppler_match=0.25)
    near = blob(rng, 3.0, 0.0, 6, vr=0.6, std=0.0)
    strong = blob(rng, 2.6, 1.5, 12, vr=0.6, std=0.0)
    together = np.vstack((near, strong))
    radar = (0.0, 0.0)
    for t in (0.0, 0.1):
        det.update(together, t, radar, STILL)
    assert det._ghost_doppler_hits

    det.update(near, 0.3, radar, STILL)

    assert len(det.tracks) == 1
    assert not det._ghost_doppler_hits


def test_multipath_history_does_not_own_retired_tracks(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(95)
    det = Detector(None, gate=0.4, lost_after=0.15, id_merge_angle_doppler=0.25)
    ahead = blob(rng, 3.0, 0.0, 7, vr=0.6, std=0.0)
    side = blob(rng, 2.6, 1.5, 7, vr=0.6, std=0.0)
    together = np.vstack((ahead, side))
    radar = (0.0, 0.0)
    for t in (0.0, 0.1):
        det.update(together, t, radar, STILL)
    retired = weakref.ref(max(det.tracks, key=lambda tr: tr.pos[1]))

    det.update(ahead, 0.3, radar, STILL)

    assert len(det.tracks) == 1
    assert retired() is None


def test_doppler_check_without_static_filter_still_checks_motion():
    rng = np.random.default_rng(96)
    det = Detector(None, doppler_check_m=0.15)
    radar = (0.0, 0.0)
    alerts = []
    for k in range(10):
        incoming = blob(rng, 4.0 - 0.08 * k, 0.0, 8, vr=0.6, std=0.0)
        # Match the cloud callback: request the ego estimate only if the tuning needs it.
        ego = STILL if det.needs_sensor_velocity else None
        alerts += det.update(incoming, k / 10, radar, ego)

    assert alerts == []


def test_doppler_unwrap_accepts_more_than_one_wrap_on_a_short_period(monkeypatch):
    monkeypatch.setattr('rigsa_alpha.detection.ACCUM_FRAMES', 1)
    rng = np.random.default_rng(97)
    det = Detector(None, doppler_check_m=0.15, static_doppler=0.3, doppler_period=1.6)
    alerts = []
    for k in range(10):
        # 2.64 m/s ground, 2.44 m/s radar-relative, -0.76 m/s after two wraps.
        ego = (0.2, 0.0)
        points = blob(rng, 2.0 + 0.264 * k, 0.0, 8, vr=-0.76, std=0.0)
        alerts += det.update(points, k / 10, (0.02 * k, 0.0), ego)

    assert [track.id for track in alerts] == ['P1']


def test_frame_corrected_ghost_matching_does_not_confuse_two_walkers_after_ego_motion_changes():
    rng = np.random.default_rng(98)
    det = Detector(None, ghost_filter=True, ghost_ratio=0.5, ghost_doppler_match=0.32,
                   frame_doppler_comp=True)
    alert_ids = []
    for k in range(5):
        ego = (0.0, 0.0 if k < 3 else 1.5)
        radar = (0.0, ego[1] * max(0, k - 2) / 10)
        person = blob(rng, 3.0 + 0.03 * k, radar[1], 12, std=0.0)
        angle = np.deg2rad(40.0)
        r = 3.0 - 0.048 * k
        other = blob(rng, r * np.cos(angle), radar[1] + r * np.sin(angle), 8, std=0.0)
        points = np.vstack((seen_with(person, radar, ego, 0.3),
                            seen_with(other, radar, ego, -0.48)))
        alert_ids.extend(tr.id for tr in det.update(points, k / 10, radar, ego))

    assert alert_ids == ['P1', 'P2']


def test_frame_corrected_clutter_confirmation_preserves_independent_motion_as_ego_slows():
    rng = np.random.default_rng(99)
    det = Detector(None, clutter_map_hits=15.0, clutter_confirm_m=0.25, static_doppler=0.3,
                   frame_doppler_comp=True)
    radar = (0.0, 0.0)
    static = blob(rng, 5.2, 0.0, 8, std=0.0)
    for k in range(6):
        det.update(static, k / 10, radar, STILL)

    alerts = []
    for k in range(5):
        ego = (1.5 if k < 4 else 0.5, 0.0)
        points = seen_with(static, radar, ego, 0.6)
        alerts += det.update(points, (k + 6) / 10, radar, ego)

    assert [track.id for track in alerts] == ['P1']


@pytest.mark.parametrize('sigma, converged', [(0.0, False), (0.3, True)])
def test_kf_doppler_update_speeds_up_the_velocity_of_an_approaching_walker(sigma, converged):
    # Arrange: a walker approaching a parked radar at 1.3 m/s, Doppler matching that speed.
    rng = np.random.default_rng(31)
    det = Detector(None, tracker='kalman', static_doppler=0.3, doppler_period=4.0,
                   kf_doppler_update=sigma)
    confirmed_at, error = None, None
    # Act: two updates after the alert; positions alone leave the velocity far from converged.
    for k in range(12):
        pts = seen_with(blob(rng, 5.0 - 0.13 * k, 0.0, 8), (0.0, 0.0), STILL, -1.3)
        det.update(pts, k / 10, sensor_xy=(0.0, 0.0), sensor_vel=STILL)
        if confirmed_at is None and det.confirmed_tracks():
            confirmed_at = k
        if confirmed_at is not None and k == confirmed_at + 2:
            error = abs(det.confirmed_tracks()[0].vel[0] + 1.3)
    # Assert
    assert (error < 0.15) == converged
    assert converged or error > 0.4


# ------------------------------------------------------------------ parked slow motion

SLOW_DT = 0.125   # s, exact in binary floating point, so a whole second is eight frames
PARKED_FRAMES = 8
SETTLE_FRAMES = PARKED_FRAMES + 2  # the first frame has no predecessor and only starts the clock


def armed_run(motion, speeds, first=0, xy=(0.0, 0.0)):
    """armed() after each frame, the antenna moving along x at each given speed (m/s)."""
    return [motion.armed(xy, (speed, 0.0), (first + k) * SLOW_DT)
            for k, speed in enumerate(speeds)]


def hold_history(motion, frame):
    t = frame * SLOW_DT
    motion.frames.append((t, np.zeros((1, 3))))
    motion.trajectories.append(_SlowTrajectory())
    motion.quiet_cells[(0, 0)] = t, t
    motion.snapshot_due = t + 0.27


def assert_history_cleared(motion):
    assert not motion.frames
    assert not motion.trajectories
    assert not motion.quiet_cells
    assert motion.snapshot_due == -np.inf


def test_parked_arming_does_not_flicker_while_speed_hovers_between_the_thresholds():
    # Arrange: speeds alternate between 0.055 and 0.07 m/s, above the 0.05 arming limit and
    # below the 0.075 release limit.
    hover = [0.055, 0.07]
    motion = _ParkedSlowMotion()

    # Act: hover unarmed, settle below 0.05 for a second, hover while armed, cross 0.075, hover.
    verdicts = [
        *armed_run(motion, hover * 8),
        *armed_run(motion, [0.045] * 12, first=16),
        *armed_run(motion, hover * 12, first=28),
        *armed_run(motion, [0.08], first=52),
        *armed_run(motion, hover * 12, first=53),
    ]

    # Assert: it never arms from the hover, arms once after a second below 0.05, stays armed
    # through the hover and releases once, staying released until the speed settles again.
    assert verdicts == ([False] * 16 + [False] * PARKED_FRAMES + [True] * 4 + [True] * 24
                        + [False] + [False] * 24)
    assert sum(a != b for a, b in zip(verdicts, verdicts[1:])) == 2


@pytest.mark.parametrize('speeds,expected', [
    pytest.param([0.02, 0.04, 0.06, 0.07, 0.07], [True] * 5, id='speed-0.07-stays'),
    pytest.param([0.02, 0.04, 0.06, 0.08], [True] * 3 + [False], id='speed-0.08-releases'),
    pytest.param([0.03, 0.03], [True] * 2, id='acceleration-0.24-stays'),
    pytest.param([0.06], [False], id='acceleration-0.48-releases'),
])
def test_parked_arming_releases_on_speed_above_0_075_or_acceleration_above_0_40(speeds, expected):
    motion = _ParkedSlowMotion()
    assert armed_run(motion, [0.0] * SETTLE_FRAMES)[-1]

    assert armed_run(motion, speeds, first=SETTLE_FRAMES) == expected


@pytest.mark.parametrize('reported_speed', [0.04, 0.0], ids=['velocity-creeps', 'velocity-zero'])
def test_parked_arming_releases_when_antenna_creep_exceeds_ten_centimetres(reported_speed):
    # Arrange: TF creeps 4 cm/s, under the 0.05 m/s arming limit.
    motion = _ParkedSlowMotion()
    verdicts = []

    # Act
    for k in range(26):
        verdicts.append(motion.armed((0.04 * k * SLOW_DT, 0.0), (reported_speed, 0.0),
                                     k * SLOW_DT))
        if k == 19:
            hold_history(motion, k)

    # Assert: it arms after the second spent settling and releases once the antenna is more
    # than 10 cm from where it settled, dropping the history.
    assert not any(verdicts[:SETTLE_FRAMES - 1])
    assert all(verdicts[SETTLE_FRAMES - 1:20])
    assert not verdicts[23]
    assert_history_cleared(motion)


@pytest.mark.parametrize('missing', ['sensor_xy', 'sensor_vel', 'omitted_vel'])
def test_parked_arming_needs_a_full_second_of_valid_motion_after_missing_pose(missing):
    # Arrange: armed after a second without motion.
    motion = _ParkedSlowMotion()
    assert armed_run(motion, [0.0] * SETTLE_FRAMES)[-1]
    hold_history(motion, SETTLE_FRAMES - 1)
    xy, vel = {'sensor_xy': (None, (0.0, 0.0)), 'sensor_vel': ((0.0, 0.0), None),
               'omitted_vel': ((0.0, 0.0), _EGO_VELOCITY_OMITTED)}[missing]
    first = SETTLE_FRAMES

    # Act: three frames without a usable pose or velocity, then valid motion resumes.
    lost = [motion.armed(xy, vel, (first + k) * SLOW_DT) for k in range(3)]
    cleared = (not motion.frames, not motion.trajectories, not motion.quiet_cells)
    resumed = armed_run(motion, [0.0] * (PARKED_FRAMES + 1), first=first + 3)

    # Assert: it disarms at once and arms again only a second after the first valid frame.
    assert not any(lost)
    assert all(cleared)
    assert resumed == [False] * PARKED_FRAMES + [True]


@pytest.mark.parametrize('gap,disarms', [
    pytest.param(0.0, False, id='repeated-stamp'),
    pytest.param(0.25, False, id='quarter-second'),
    pytest.param(0.375, True, id='over-quarter-second'),
    pytest.param(-0.125, True, id='time-steps-back'),
    pytest.param(-3.0, True, id='replay-restarts'),
])
def test_parked_arming_resets_history_on_a_gap_or_time_going_backwards(gap, disarms):
    # Arrange: armed with some history.
    motion = _ParkedSlowMotion()
    assert armed_run(motion, [0.0] * SETTLE_FRAMES)[-1]
    hold_history(motion, SETTLE_FRAMES - 1)
    t = (SETTLE_FRAMES - 1) * SLOW_DT + gap

    # Act
    verdict = motion.armed((0.0, 0.0), (0.0, 0.0), t)

    # Assert: a gap beyond a quarter second or a clock that went back starts over; the
    # detector may arm again only a second after the first frame that follows.
    assert verdict != disarms
    assert bool(motion.trajectories) != disarms
    if disarms:
        assert_history_cleared(motion)
        after = [motion.armed((0.0, 0.0), (0.0, 0.0), t + k * SLOW_DT)
                 for k in range(1, PARKED_FRAMES + 2)]
        assert after == [False] * PARKED_FRAMES + [True]
