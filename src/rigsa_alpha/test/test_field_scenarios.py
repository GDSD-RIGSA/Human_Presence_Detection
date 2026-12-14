"""Synthetic people and moving clutter under the full B2 field replay configuration."""
import math
import os
import sys
from functools import partial

import numpy as np
import pytest

from rigsa_alpha.detection import Detector, Track
from test_detector_options import STILL, WALKING, blob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))

from replay_walk import field_params  # noqa: E402

HZ = 10
POSE_LAG = 0.07  # s, measured from the real radar and B2 poses
DOPPLER_PERIOD = 4.0  # m/s, 32 bins of 0.125 m/s in the field profile
SIDE_WALL = ((5.4, -2.8), (5.4, -2.4), (5.4, -2.0))


class Scene:
    def __init__(self, seed, radar_velocity, *, yaw_rate=0.0, mount_x=0.0,
                 pose_lag=0.0, velocity_window=0.0, quantized_doppler=False,
                 direct_velocity=False, azimuth_bin_deg=0.0, pose_jitter=None,
                 **detector_overrides):
        params = field_params()
        params.update(detector_overrides)
        self.det = Detector(None, **params)
        self.rng = np.random.default_rng(seed)
        self.radar_velocity = np.asarray(radar_velocity)
        self.yaw_rate = yaw_rate
        self.mount_x = mount_x
        self.pose_lag = pose_lag
        self.velocity_window = velocity_window
        self.quantized_doppler = quantized_doppler
        self.direct_velocity = direct_velocity
        self.velocity_rng = (np.random.Generator(self.rng.bit_generator.jumped())
                             if direct_velocity else None)
        self.azimuth_bin_deg = azimuth_bin_deg
        self.pose_jitter = pose_jitter  # standard deviations in seconds, metres and radians
        self.pose_rng = (np.random.Generator(self.rng.bit_generator.jumped(2))
                         if pose_jitter is not None else None)
        self.frame = 0
        self.alerts = []
        self.hardware_clutter = False

    def radar_pose(self, t):
        """Position and velocity of the antenna, including its offset from the turn axis."""
        if not self.yaw_rate:
            return self.radar_velocity * t + (self.mount_x, 0.0), self.radar_velocity
        speed, lateral = self.radar_velocity
        assert lateral == 0.0   # turning scenes translate along the robot's forward axis
        yaw = self.yaw_rate * t
        heading = np.array((math.cos(yaw), math.sin(yaw)))
        tangent = np.array((-heading[1], heading[0]))
        base = speed / self.yaw_rate * np.array((heading[1], 1.0 - heading[0]))
        position = base + self.mount_x * heading
        velocity = speed * heading + self.yaw_rate * self.mount_x * tangent
        return position, velocity

    def step(self, *people, clutter=(), clutter_tag=None, hardware_clutter=None):
        """Feed a frame of (position, velocity, count[, dB[, Doppler]]) returns."""
        self.hardware_clutter = (clutter_tag == 1.0 if hardware_clutter is None
                                 else hardware_clutter)
        t = self.frame / HZ
        radar, radar_velocity = self.radar_pose(t)
        clouds = [self.returns(radar, radar_velocity, *person) for person in people]
        for pos in clutter:
            wall = self.returns(radar, radar_velocity, pos, STILL, 6, spread=0.025)
            if clutter_tag is not None and not self.hardware_clutter:
                # Weak Doppler sidelobes from an otherwise static range/angle peak.
                wall[:1, 4] += 0.375 * (-1) ** self.frame
            clouds.append(wall)
        points = np.vstack(clouds) if clouds else np.empty((0, 5))
        pose_lag = self.pose_lag
        if self.pose_jitter is not None:
            lag_std, xy_std, yaw_std = self.pose_jitter
            pose_lag += self.pose_rng.normal(0.0, lag_std)
        pose_t = t - pose_lag
        est_radar, est_velocity = self.radar_pose(pose_t) if pose_lag else (radar, radar_velocity)
        if pose_lag and len(points):
            # The cloud is measured at t, but the live map transform uses the delayed pose.
            if self.yaw_rate:
                yaw_error = self.yaw_rate * pose_lag
                c, s = math.cos(yaw_error), math.sin(yaw_error)
                points[:, :2] = (points[:, :2] - radar) @ np.array(((c, -s), (s, c))) + est_radar
            else:
                points[:, :2] += est_radar - radar
        if self.direct_velocity:
            # One controller sample period of age, and small odometry velocity noise.
            _, vel = self.radar_pose(t - 0.02)
            est_velocity = vel + self.velocity_rng.normal(0.0, 0.025, 2)
        elif self.velocity_window:
            prev_radar, _ = self.radar_pose(pose_t - self.velocity_window)
            est_velocity = (est_radar - prev_radar) / self.velocity_window
        if self.pose_jitter is not None:
            yaw_error = self.pose_rng.normal(0.0, yaw_std)
            c, s = math.cos(yaw_error), math.sin(yaw_error)
            noisy_radar = est_radar + self.pose_rng.normal(0.0, xy_std, 2)
            points[:, :2] = (points[:, :2] - est_radar) @ ((c, -s), (s, c)) + noisy_radar
            est_radar = noisy_radar
        for track in self.det.update(points, t, est_radar, est_velocity,
                                     clutter_removed=clutter_tag == 1.0):
            self.alerts.append((t, track.id, track.pos.copy()))
        self.frame += 1

    def returns(self, radar, radar_velocity, pos, vel, n, db=22.0, doppler=None, *, spread=0.06):
        points = blob(self.rng, *pos, n, db=db, std=spread)
        points[:, 3] += self.rng.normal(0.0, 1.5, n)
        if doppler is None:
            ray = points[:, :2] - radar
            doppler = (ray @ (vel - radar_velocity)) / np.hypot(*ray.T)
        if self.hardware_clutter:
            radial = np.broadcast_to(doppler, (n,))
            keep = np.abs(radial) >= 0.0625
            points, doppler = points[keep], radial[keep]
        if self.quantized_doppler:
            # 32 bins of 0.125 m/s, aliased to [-2, 2) m/s.
            doppler = (np.rint(doppler / 0.125) * 0.125 + DOPPLER_PERIOD / 2) % DOPPLER_PERIOD
            doppler -= DOPPLER_PERIOD / 2
        points[:, 4] = doppler
        if self.azimuth_bin_deg:
            ray = points[:, :2] - radar
            distance = np.hypot(*ray.T)
            # Angle bins are relative to the antenna; range and Doppler are unchanged.
            yaw = self.yaw_rate * self.frame / HZ
            bin_rad = math.radians(self.azimuth_bin_deg)
            azimuth = np.rint((np.arctan2(ray[:, 1], ray[:, 0]) - yaw) / bin_rad)
            azimuth = azimuth * bin_rad + yaw
            points[:, 0] = radar[0] + distance * np.cos(azimuth)
            points[:, 1] = radar[1] + distance * np.sin(azimuth)
        return points

    def assert_people(self, *people):
        """Match every truth position to a distinct, recently observed alerted identity."""
        tracks = self.det.confirmed_tracks()
        assert len(tracks) == len(self.alerts) == len(people)
        assert {track.id for track in tracks} == {tid for _, tid, _ in self.alerts}
        t = (self.frame - 1) / HZ
        ids = []
        for pos in people:
            [track] = [track for track in tracks if np.linalg.norm(track.pos - pos) < 0.35]
            assert t - track.last < 0.3
            ids.append(track.id)
        assert len(set(ids)) == len(people)
        return tuple(ids)


@pytest.mark.parametrize(
    'radar_velocity,pose_lag', [(STILL, 0.0), (WALKING, 0.0), (WALKING, POSE_LAG)],
    ids=['parked', 'walking', 'walking-lagged'],
)
@pytest.mark.parametrize('spacing', [1.05, 1.35], ids=['close', 'separate-blobs'])
def test_two_people_walk_abreast(radar_velocity, pose_lag, spacing):
    # Arrange: two equally visible people walking side by side towards the B2.
    scene = Scene(41, radar_velocity, pose_lag=pose_lag)
    vel = (-0.55, 0.0)

    # Act: both have more than enough returns to seed a track and stay abreast.
    for k in range(18):
        x = 4.5 + vel[0] * k / HZ
        left, right = (x, -spacing / 2), (x, spacing / 2)
        scene.step((left, vel, 7 + k % 3), (right, vel, 7 + (k + 1) % 3),
                   clutter=SIDE_WALL if pose_lag else ())

    # Assert: two distinct alerts and live tracks within 1.7 s, one for each walker.
    scene.assert_people(left, right)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_two_people_walk_abreast_with_different_return_counts(radar_velocity):
    # Arrange: from an oblique angle the stronger (farther) of two walkers is visible first.
    scene = Scene(46, radar_velocity)
    velocity = np.array((-0.55, -0.40))
    start = np.array((3.8, -0.52))
    across = np.array((-0.8, 1.09))

    # Act: the second walker enters the visible area, 1.35 m abreast and keeping pace.
    for k in range(19):
        far = start + velocity * k / HZ
        near = far + across
        people = [(far, velocity, 10)]
        if k >= 6:
            people.append((near, velocity, 6))
        scene.step(*people)

    # Assert: the nearer walker stays distinct despite fewer returns at the same speed.
    scene.assert_people(far, near)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_two_people_follow_in_line(radar_velocity):
    # Arrange: equal-strength walkers 2 m apart, both heading toward the B2 along its ray.
    scene = Scene(42, radar_velocity)
    vel = (-0.55, 0.0)

    # Act: the trailing walker remains in the same range/bearing relationship to the leader.
    for k in range(18):
        x = 4.1 + vel[0] * k / HZ
        leader, follower = (x, 0.0), (x + 2.0, 0.0)
        scene.step((leader, vel, 8), (follower, vel, 8))

    # Assert: the follower is not dismissed as a reflection of the leader.
    scene.assert_people(leader, follower)


def test_newcomer_alerts_in_front_of_briefly_occluded_person():
    # Arrange: from a parked B2, first observe one person walking away.
    scene = Scene(43, STILL)
    outgoing, incoming = (0.55, 0.0), (-0.55, 0.0)
    for k in range(22):
        first = (3.85 + outgoing[0] * k / HZ, 0.0)
        scene.step((first, outgoing, 12))
    scene.assert_people(first)
    [(_, first_id, _)] = scene.alerts

    # Act: for 1.3 s the first walker has no returns. In the gap a second walker enters the
    # beam ~2 m closer, walking toward the radar. Then both are visible in the same frames.
    for k in range(22, 45):
        first = (3.85 + outgoing[0] * k / HZ, 0.0)
        second = (2.95 + incoming[0] * (k - 28) / HZ, 0.0)
        people = [(second, incoming, 5)] if k >= 28 else []
        if k >= 35:
            people.append((first, outgoing, 12))
        scene.step(*people)

    # Assert: a new alert locates the newcomer, and the first person keeps their original ID.
    scene.assert_people(first, second)
    [(_, _, _), (alert_t, new_id, alert_pos)] = scene.alerts
    assert new_id != first_id
    assert alert_pos == pytest.approx((2.95 + incoming[0] * (alert_t - 2.8), 0.0), abs=0.35)
    tracks = {track.id: track for track in scene.det.confirmed_tracks()}
    assert tracks[first_id].pos == pytest.approx(first, abs=0.35)
    assert tracks[new_id].pos == pytest.approx(second, abs=0.35)


def test_newcomer_alerts_inside_the_radial_handoff_window():
    # Arrange: a parked B2 sees a walker heading away until they pass behind an occluder.
    scene = Scene(47, STILL)
    outgoing = np.array((0.90, 0.0))
    start = np.array((3.55, 0.0))
    for k in range(22):
        first = start + outgoing * k / HZ
        scene.step((first, outgoing, 7))
    scene.assert_people(first)
    [(_, first_id, _)] = scene.alerts

    # Act: a closer person walks out in line with the coasting track. The first is still
    # walking and turns behind the occluder, then both people produce returns again.
    newcomer = np.array((0.64, 0.0))
    turn = np.array((0.40, 0.70))
    for k in range(22, 40):
        second = (4.19, 0.0) + newcomer * (k - 26) / HZ
        first = start + outgoing * 2.5 + turn * (k - 25) / HZ
        people = [(second, newcomer, 10)] if k >= 26 else []
        if k >= 31:
            people.append((first, turn, 12))
        scene.step(*people)

    # Assert: the nearer person gets a new alert instead of taking the first person's ID.
    tracks = {track.id: track for track in scene.det.confirmed_tracks()}
    assert tracks[first_id].pos == pytest.approx(first, abs=0.35)
    scene.assert_people(first, second)
    [(_, _, _), (alert_t, _, alert_pos)] = scene.alerts
    assert alert_pos == pytest.approx((4.19, 0.0) + newcomer * (alert_t - 2.6), abs=0.35)


def test_far_slow_walker_next_to_clutter():
    # Arrange: the B2 walks diagonally at 0.5 m/s and learns a static reflector ahead.
    scene = Scene(44, (0.3, -0.4))
    reflector = ((6.33, -0.60),)
    for _ in range(22):
        scene.step(clutter=reflector)

    # Act: a 0.56 m/s walker passes within ~0.2 m of the reflector, with more transverse than
    # radial motion. They have seven returns per frame and remain beyond 5 m throughout.
    velocity = np.array((-0.36, -0.43))
    for k in range(14):
        person = (6.60, -0.64) + velocity * k / HZ
        scene.step((person, velocity, 7), clutter=reflector)

    # Assert: learned clutter and the far-range point requirement do not hide the walker.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert 2.2 <= t <= 3.5
    assert np.linalg.norm(pos - scene.radar_velocity * t) > 5.0


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_person_walks_stops_for_five_seconds_and_resumes(radar_velocity):
    # Arrange: a person walks across the field of view, then slows to 0.27 m/s before stopping.
    scene = Scene(45, radar_velocity)
    pos = np.array([4.0, 0.15])
    velocity = np.array([0.52, 0.0])
    for _ in range(17):
        scene.step((pos, velocity, 7))
        pos += velocity / HZ
    scene.assert_people(pos)
    [(_, person_id, _)] = scene.alerts

    # Act: the person slows, stands still for 5 s, and walks on. Capture the held track before
    # resuming, so dropping and recreating it with the same ID cannot satisfy the test.
    slowing = np.array([0.27, 0.0])
    for _ in range(7):
        scene.step((pos, slowing, 7))
        pos += slowing / HZ
    slowed_at = (scene.frame - 1) / HZ
    [slowed] = scene.det.confirmed_tracks()
    last_seen_slowing = slowed.last
    for _ in range(50):
        scene.step((pos, STILL, 7))
    held = [(tr.id, tr.life, tr.pos.copy()) for tr in scene.det.confirmed_tracks()]
    stop = pos.copy()
    for _ in range(15):
        scene.step((pos, velocity, 7))
        pos += velocity / HZ

    # Assert: the confirmed person was held where they stopped and is again being observed,
    # without a duplicate alert on restarting. Slow returns kept it visible before the stop.
    assert slowed_at - last_seen_slowing < 0.3
    [(held_id, life, held_pos)] = held
    assert (held_id, life) == (person_id, 'static')
    assert held_pos == pytest.approx(stop, abs=0.3)
    scene.assert_people(pos)


def test_person_approaches_while_b2_turns_in_place():
    # Arrange: the B2 turns about its base at 0.65 rad/s with a forward-mounted antenna.
    scene = Scene(51, STILL, yaw_rate=0.65, mount_x=0.30)
    start, velocity = np.array((4.5, 2.0)), np.array((-0.73, -0.32))
    walls = ((5.5, 2.0), (5.5, 2.4), (5.5, 2.8), (2.5, 4.1), (2.9, 4.1))

    # Act: the person walks toward the base and the fixed wall patches stay in view.
    for k in range(17):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 8), clutter=walls)

    # Assert: only the person alerts, despite the radar itself sweeping sideways.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('pose_lag', [0.0, POSE_LAG], ids=['aligned', 'lagged'])
def test_person_crosses_path_of_turning_b2(pose_lag):
    # Arrange: the base walks around a ~2 m radius and a walker heads across its path.
    scene = Scene(52, (0.60, 0.0), yaw_rate=0.28, mount_x=0.30, pose_lag=pose_lag)
    start, velocity = np.array((2.00, 2.25)), np.array((-0.09, -1.05))
    walls = ((4.8, -0.5), (4.8, -0.1), (4.8, 0.3))

    # Act: the person crosses the base's future path around 1 s, with a fixed wall in view.
    for k in range(16):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 9 + k % 3), clutter=walls)

    # Assert: the changing ego velocity does not hide the walker or generate a wall alert.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_people_keep_ids_after_crossing_paths(radar_velocity):
    # Arrange: two walkers cross the same point about 0.7 s apart, passing ~0.5 m from
    # one another. One is approaching the radar and the other is receding.
    scene = Scene(53, radar_velocity)
    starts = np.array(((3.15, -1.45), (6.00, -1.80)))
    velocities = np.array(((0.65, 0.72), (-0.58, 0.65)))

    # Act: identify both walkers before the crossing, then let them pass each other.
    for k in range(15):
        people = starts + velocities * k / HZ
        scene.step(*[(pos, vel, 8) for pos, vel in zip(people, velocities)])
    ids = scene.assert_people(*people)
    for k in range(15, 40):
        people = starts + velocities * k / HZ
        scene.step(*[(pos, vel, 8) for pos, vel in zip(people, velocities)])
        assert {track.id for track in scene.det.confirmed_tracks()} == set(ids)

    # Assert: both walkers have fresh returns and still have their original IDs.
    assert scene.assert_people(*people) == ids


def test_reported_position_keeps_up_with_approaching_walker():
    # Arrange: a 1.3 m/s walker approaches a walking B2 and confirms between 3 and 5 m away.
    scene = Scene(93, WALKING)
    start, velocity = np.array((5.4, 0.20)), np.array((-1.30, 0.0))
    errors, speed_errors = [], []

    # Act: compare the map report with the person's current position and velocity.
    for k in range(13):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 8), clutter=SIDE_WALL)
        if scene.alerts:
            [track] = scene.det.confirmed_tracks()
            errors.append(math.dist(track.pos, person))
            speed_errors.append(math.dist(track.report_vel, velocity))

    # Assert: the first report is already close, before the tracker has converged.
    [(t, _, pos)] = scene.alerts
    assert len(errors) >= 6
    assert np.median(errors) < 0.10
    assert math.dist(pos, start + velocity * t) < 0.10
    assert speed_errors[0] < 0.25


def test_reported_position_of_held_person_stays_where_they_stopped():
    # Arrange: a person walks at 1.3 m/s, slows to 0.27 m/s and stops at about 3.5 m.
    scene = Scene(95, WALKING)
    pos, velocity = np.array((5.0, 0.30)), np.array((-1.30, 0.0))
    for _ in range(12):
        scene.step((pos, velocity, 8))
        pos += velocity / HZ
    slowing = np.array((-0.27, 0.0))
    for _ in range(7):
        scene.step((pos, slowing, 8))
        pos += slowing / HZ
    stop = pos.copy()
    held = []

    # Act: stand still for 5 s, recording the reported position of the confirmed track.
    for _ in range(50):
        scene.step((stop, STILL, 8))
        [track] = scene.det.confirmed_tracks()
        held.append((track.life, track.pos.copy()))

    # Assert: once held, the reported position is near the stop and does not drift.
    assert held[-1][0] == 'static'
    final = held[-1][1]
    assert math.dist(final, stop) < 0.15  # 0.08 corrected, 0.26 without the correction
    assert all(math.dist(p, final) < 1e-9 for _, p in held[-10:])


def test_report_doppler_sigma_reports_the_walker_closer_and_leaves_the_held_person_alone():
    # Arrange: the approaching walker and the stopping person of the two tests above, with the
    # report-only Doppler shadow filter. Track.lag_pos is the age-only correction.
    walker = Scene(93, WALKING, report_doppler_sigma=0.5)
    start, velocity = np.array((5.4, 0.20)), np.array((-1.30, 0.0))
    shadow, lagged = [], []
    for k in range(13):
        person = start + velocity * k / HZ
        walker.step((person, velocity, 8), clutter=SIDE_WALL)
        if walker.alerts:
            [track] = walker.det.confirmed_tracks()
            shadow.append(math.dist(track.pos, person))
            lagged.append(math.dist(track.lag_pos, person))
    [(t, _, alert_pos)] = walker.alerts
    alert_truth = start + velocity * t
    stopper = Scene(95, WALKING, report_doppler_sigma=0.5)
    pos = np.array((5.0, 0.30))
    for speed, frames in ((1.30, 12), (0.27, 7)):
        for _ in range(frames):
            stopper.step((pos, (-speed, 0.0), 8))
            pos[0] -= speed / HZ
    held = []

    # Act: stand still for 5 s, recording the reported and the lag-corrected positions.
    for _ in range(50):
        stopper.step((pos, STILL, 8))
        [track] = stopper.det.confirmed_tracks()
        held.append((track.life, track.pos.copy(), track.lag_pos.copy()))

    # Assert: the walker is reported much closer to where they are, including at the alert,
    # and the held person's position is exactly the one reported without the option.
    assert np.median(shadow) < 0.08 and np.median(shadow) < np.median(lagged) / 2  # 0.02, 0.13
    assert math.dist(alert_pos, alert_truth) < 0.12  # 0.02 against 0.24 lag-corrected
    assert held[-1][0] == 'static'
    assert all(np.array_equal(on, off) for _, on, off in held[-30:])
    assert math.dist(held[-1][1], pos) < 0.15


def test_person_walks_very_close_past_radar():
    # Arrange: a fast walker enters the near edge of a parked radar's view at ~1.1 m.
    scene = Scene(54, STILL)
    start, velocity = np.array((0.72, -0.84)), np.array((0.0, 1.20))

    # Act: the person passes broadside at 0.72 m, briefly losing radial speed.
    for k in range(15):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 12 + k % 3))

    # Assert: the near walker alerts only once and has fresh returns on the way out.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize(
    'radar_velocity,pose_lag', [(STILL, 0.0), (WALKING, POSE_LAG)],
    ids=['parked', 'walking-lagged'],
)
def test_person_walks_toward_radar_from_long_range(radar_velocity, pose_lag):
    # Arrange: a walker approaches from 8.9 m, with sparser returns at greater range.
    scene = Scene(55, radar_velocity, pose_lag=pose_lag)
    start, velocity = np.array((8.85, 0.30)), np.array((-0.82, 0.0))
    # Keep the 6.5 m cutoff: extending it to 9 m raised nominal field-slice alerts
    # from 18 to 24 and extra IDs from +1 to +3.
    entry = (math.sqrt(6.5 ** 2 - start[1] ** 2) - start[0]) / (velocity[0] - radar_velocity[0])

    # Act: returns increase from 5 to 7 per frame as they move into the detection range.
    for k in range(41):
        person = start + velocity * k / HZ
        radar, _ = scene.radar_pose(k / HZ)
        distance = np.linalg.norm(person - radar)
        n = 5 if distance > 8.4 else 6 if distance > 7.8 else 7
        scene.step((person, velocity, n), clutter=SIDE_WALL if pose_lag else ())

    # Assert: the person alerts within one second of entering range and stays tracked.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert entry <= t <= entry + 1.0
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('pose_lag', [0.0, POSE_LAG], ids=['aligned', 'lagged'])
def test_four_people_walk_in_different_directions_while_b2_walks(pose_lag):
    # Arrange: four walkers with divergent headings and different returns, 2–6 m from the B2.
    scene = Scene(56, WALKING, pose_lag=pose_lag)
    starts = np.array(((2.40, -1.35), (3.35, 1.65), (4.0, -3.30), (5.70, 1.60)))
    velocities = np.array(((0.55, 0.12), (-0.65, 0.15), (0.15, -0.85), (-0.30, -0.85)))

    # Act: let the walkers move nearer, farther, and across the B2's forward path.
    for k in range(18):
        people = starts + velocities * k / HZ
        scene.step(*[(pos, vel, n + (k + i) % 3)
                     for i, (pos, vel, n) in enumerate(zip(people, velocities, (9, 8, 7, 6)))],
                   clutter=SIDE_WALL if pose_lag else ())

    # Assert: each person alerts once and still has a fresh, separate track under that ID.
    ids = scene.assert_people(*people)
    for t, tid, pos in scene.alerts:
        i = ids.index(tid)
        assert pos == pytest.approx(starts[i] + velocities[i] * t, abs=0.35)


class AcceleratingScene(Scene):
    accel_at, brake_at, ramp_s, peak_speed = 0.2, 2.2, 0.2, 0.6

    def radar_pose(self, t):
        """Integrate the B2's trapezoidal speed profile."""
        def ramp(start):
            age = max(0.0, t - start)
            rising = min(age, self.ramp_s)
            speed_fraction = rising / self.ramp_s
            return age - rising + rising * speed_fraction / 2, speed_fraction

        x_up, v_up = ramp(self.accel_at)
        x_down, v_down = ramp(self.brake_at)
        return (np.array((self.mount_x + self.peak_speed * (x_up - x_down), 0.0)),
                np.array((self.peak_speed * (v_up - v_down), 0.0)))


def test_person_alerts_while_b2_accelerates_and_brakes():
    # Arrange: fixed walls and a walker, with the live 0.2 s TF velocity estimate.
    scene = AcceleratingScene(61, STILL, velocity_window=0.2, quantized_doppler=True)
    start, velocity = np.array((4.6, 1.15)), np.array((-0.55, -0.25))
    walls = ((4.8, -0.45), (4.8, -0.1), (4.8, 0.25), *SIDE_WALL)

    # Act: observe before, during, and after the B2 speeds up and slows down.
    for k in range(36):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 8), clutter=walls)

    # Assert: alert on the walker while moving, and never on any wall.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert scene.accel_at <= t < scene.brake_at
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('seed', [62, (62, 4), (62, 13), (62, 24)],
                         ids=['seed-62', 'seed-62.4', 'seed-62.13', 'seed-62.24'])
def test_person_enters_at_fov_edge_and_walks_toward_centre(seed):
    # Arrange: a parked B2 first sees the walker at 58 degrees, near the 60 degree edge.
    scene = Scene(seed, STILL)
    start, velocity = np.array((2.0, 3.2)), np.array((0.0, -1.05))

    # Act: the edge has fewer and weaker returns; both improve toward the centre.
    for k in range(29):
        person = start + velocity * k / HZ
        bearing = math.degrees(math.atan2(person[1], person[0]))
        n, db = (4, 16.0) if bearing >= 55 else (5, 18.0) if bearing >= 45 else (8, 22.0)
        scene.step((person, velocity, n, db))

    # Assert: alert while still oblique, not only after reaching the centre.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    at_alert = start + velocity * t
    assert math.degrees(math.atan2(at_alert[1], at_alert[0])) >= 45
    assert pos == pytest.approx(at_alert, abs=0.35)


@pytest.mark.parametrize('gap_frames', [3, 5])
def test_walker_keeps_id_through_empty_radar_frames(gap_frames):
    # Arrange: verify a walker is already tracked by the moving B2.
    scene = Scene(63, WALKING)
    start, velocity = np.array((4.9, 0.4)), np.array((-0.66, 0.2))
    for k in range(13):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 8))
    ids = scene.assert_people(person)
    [original] = scene.det.confirmed_tracks()

    # Act: the radar returns nothing for 0.3–0.5 s, then observes the still-walking person.
    for _ in range(gap_frames):
        scene.step()
        assert scene.det.confirmed_tracks() == [original]
    for k in range(13 + gap_frames, 26 + gap_frames):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 8))

    # Assert: fresh returns update the same ID; the gap did not create a second alert.
    assert scene.assert_people(person) == ids


@pytest.mark.parametrize(
    'doppler_period',
    [pytest.param(0.0, id='no-unwrapping', marks=pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason='The sign veto resets confirmation because wrapped Doppler has the opposite sign.',
    )), pytest.param(DOPPLER_PERIOD, id='unwrapping')],
)
@pytest.mark.parametrize(
    'radial_speed,radar_velocity', [(-2.75, STILL), (2.75, STILL), (-2.75, WALKING)],
    ids=['approaching', 'receding', 'approaching-moving-b2'],
)
def test_jogger_tracks_with_wrapped_doppler(radial_speed, radar_velocity, doppler_period):
    # Arrange: a jogger at 2.75 m/s relative to the radar measures the opposite Doppler sign.
    scene = Scene(64, radar_velocity, quantized_doppler=True, doppler_period=doppler_period)
    start = np.array((6.1 if radial_speed < 0 else 0.9, 0.1))
    velocity = np.array((radial_speed + radar_velocity[0], 0.0))

    # Act: there are strong direct returns for the entire 5 m run.
    for k in range(19):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 10))

    # Assert: one alert while the jogger is still in view, with recent updates under the same ID.
    # At this speed a four-frame accumulation alone lags the jogger by about 0.4 m.
    tracks = scene.det.confirmed_tracks()
    assert len(tracks) == len(scene.alerts) == 1
    [track] = tracks
    [(t, tid, pos)] = scene.alerts
    assert track.id == tid
    assert t <= 1.0
    assert (scene.frame - 1) / HZ - track.last < 0.3
    # A wrapped jogger now alerts after 0.6 s, not 1.0 s: the track's velocity has not caught up
    # with 2.75 m/s yet, so its first reported position trails by up to 0.67 m instead of 0.59 m.
    assert pos == pytest.approx(start + velocity * t, abs=0.7)
    assert track.pos == pytest.approx(person, abs=0.65)


@pytest.mark.parametrize('missing_velocity', [False, True], ids=['stale-returns', 'no-velocity'])
def test_echo_cannot_confirm_on_reused_returns_after_wrap_deferral(missing_velocity):
    scene = Scene(0, STILL, quantized_doppler=True)
    # A multipath blob moves toward the radar but its Doppler points away. When it
    # disappears, dropping older clouds moves the accumulated centroid again.
    for k in range(5):
        scene.step(((5.5 - 3.5 * k / HZ, 0), STILL, 12, 22, 1.5))
    assert not scene.alerts

    if missing_velocity:
        alerts = scene.det.update(np.empty((0, 5)), 0.5, STILL, None)
        assert not alerts
        scene.frame += 1
    for _ in range(8):
        scene.step()
    assert not scene.alerts


def test_echo_cannot_confirm_when_fresh_motion_disagrees_with_doppler_alias():
    scene = Scene(0, STILL, quantized_doppler=True)
    # This echo keeps moving toward the radar at 3.5 m/s, but +1.5 m/s aliases
    # to -2.5 m/s. Only the lagging accumulated centroid supports that alias.
    for k in range(13):
        scene.step(((6.0 - 3.5 * k / HZ, 0), STILL, 12, 22, 1.5))

    assert not scene.alerts


def test_person_walking_along_wall_with_mirrored_echo():
    # Arrange: the walker is 0.45 m from a side wall; the echo mirrors them 0.45 m behind it.
    scene = Scene(65, STILL)
    wall_y = 1.55
    start, velocity = np.array((5.1, wall_y - 0.45)), np.array((-0.65, 0.0))
    walls = tuple((x, wall_y) for x in (3.2, 3.8, 4.4, 5.0, 5.6))

    # Act: the echo has the same Doppler as the direct return, but fewer/weaker points.
    for k in range(25):
        person = start + velocity * k / HZ
        mirror = (person[0], 2 * wall_y - person[1])
        doppler = person @ velocity / np.linalg.norm(person)
        scene.step((person, velocity, 11), (mirror, velocity, 6, 18.0, doppler), clutter=walls)

    # Assert: the direct return alerts; the virtual person behind the wall does not.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('spacing', [1.05, 1.30], ids=['close', 'separate-blobs'])
def test_two_people_stop_together_then_walk_apart(radar_velocity, spacing):
    # Arrange: two walkers enter together and slow into stops side by side.
    scene = Scene(71, radar_velocity)
    people = np.array(((4.58, -spacing / 2), (4.58, spacing / 2)))
    velocity, slowing = np.array((0.70, 0.0)), np.array((0.27, 0.0))
    for frames, speed in ((16, velocity), (5, slowing)):
        for _ in range(frames):
            scene.step(*[(pos, speed, 10) for pos in people])
            people += speed / HZ
    ids = scene.assert_people(*people)
    tracks = tuple(scene.det.confirmed_tracks())

    # Act: both stand still for 8 s, then depart in different directions.
    for _ in range(80):
        scene.step(*[(pos, STILL, 10) for pos in people])
        assert all(tr in scene.det.confirmed_tracks() for tr in tracks)
    for tr, pos in zip(sorted(tracks, key=lambda tr: tr.pos[1]), people):
        assert tr.life == 'static'
        assert tr.pos == pytest.approx(pos, abs=0.35)
    departing = np.array(((0.46, -0.45), (0.41, 0.62)))
    for _ in range(10):
        scene.step(*[(pos, vel, 10) for pos, vel in zip(people, departing)])
        people += departing / HZ
        assert all(tr in scene.det.confirmed_tracks() for tr in tracks)

    # Assert: two continuous identities and no third alert.
    assert scene.assert_people(*(people - departing / HZ)) == ids


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize(
    'spacing', [1.15, 1.85], ids=['inside-hold-radius', 'outside-hold-radius'],
)
@pytest.mark.parametrize('seed', [72, (72, 12), (72, 13)],
                         ids=['seed-72', 'seed-72.12', 'seed-72.13'])
def test_newcomer_alerts_and_stops_next_to_held_person(radar_velocity, spacing, seed):
    # Arrange: A walks in, slows to a stop and remains at that spot.
    scene = Scene(seed, radar_velocity)
    first = np.array((4.25, -0.60))
    slowing = np.array((0.27, 0.0))
    for frames, speed in ((16, np.array((0.58, 0.0))), (5, slowing)):
        for _ in range(frames):
            scene.step((first, speed, 10))
            first += speed / HZ
    scene.assert_people(first)
    [original] = scene.det.confirmed_tracks()
    for _ in range(22):
        scene.step((first, STILL, 10))
    assert original in scene.det.confirmed_tracks()
    assert original.life == 'static'

    # Act: B emerges from a doorway alongside A, walks up and stops separately.
    second = first + (-0.65, spacing)
    entry_t = scene.frame / HZ
    for frames, speed in ((18, np.array((0.50, 0.0))), (5, slowing), (20, np.asarray(STILL))):
        for _ in range(frames):
            scene.step((first, STILL, 10), (second, speed, 10))
            second += speed / HZ

    # Assert: alert on B before the stop and hold both people under different IDs.
    assert len(scene.alerts) == 2
    (_, first_id, _), (alert_t, second_id, alert_pos) = scene.alerts
    assert first_id == original.id and second_id != first_id
    assert entry_t <= alert_t < entry_t + 2.3
    elapsed = alert_t - entry_t
    advance = 0.50 * min(elapsed, 1.8) + 0.27 * max(0.0, elapsed - 1.8)
    assert alert_pos == pytest.approx(first + (-0.65 + advance, spacing), abs=0.35)
    assert original in scene.det.confirmed_tracks()
    tracks = {tr.id: tr for tr in scene.det.confirmed_tracks()}
    assert tracks.keys() == {first_id, second_id}
    for tid, pos in ((first_id, first), (second_id, second)):
        assert tracks[tid].life == 'static'
        assert tracks[tid].pos == pytest.approx(pos, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('same_person', [False, True], ids=['newcomer', 'returning'])
def test_person_enters_after_a_walker_exits_range(radar_velocity, same_person):
    # Arrange: A walks beyond the 6.5 m range limit and has been gone about 4 s.
    scene = Scene(73, radar_velocity)
    start = np.array((4.80, -0.35))
    outgoing = np.array(radar_velocity) + (0.95, 0.0)
    for k in range(17):
        first = start + outgoing * k / HZ
        scene.step((first, outgoing, 12))
    [first_id] = scene.assert_people(first)
    for k in range(17, 24):
        scene.step((start + outgoing * k / HZ, outgoing, 12))
    exit_pos = start + outgoing * ((math.sqrt(6.5 ** 2 - start[1] ** 2) - start[0]) / 0.95)
    for _ in range(34):
        scene.step()
    assert len(scene.alerts) == 1

    # Act: A returns close to the same spot, or B emerges from cover 2.5 m away, crossing
    # toward the B2 in a different direction from A's outgoing path.
    if same_person:
        entry, velocity = exit_pos + (-0.08, 0.0), np.array((-0.70, 0.0))
    else:
        entry, velocity = exit_pos + (-1.40, 2.05), np.array((-0.65, -0.35))
    entry_t = scene.frame / HZ
    for k in range(18):
        person = entry + velocity * k / HZ
        scene.step((person, velocity, 12))

    # Assert: the visible person is tracked again; only B must get a distinct new alert.
    tracks = [tr for tr in scene.det.confirmed_tracks() if math.dist(tr.pos, person) < 0.35]
    assert len(tracks) == 1
    [track] = tracks
    assert (scene.frame - 1) / HZ - track.last < 0.3
    if same_person:
        assert len(scene.alerts) <= 2
        assert track.id in {tid for _, tid, _ in scene.alerts}
    else:
        assert len(scene.alerts) == 2
        t, tid, pos = scene.alerts[1]
        assert tid == track.id and tid != first_id
        assert pos == pytest.approx(entry + velocity * (t - entry_t), abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_behind_walker_reappears_after_two_second_occlusion(radar_velocity):
    # Arrange: both walkers are tracked before B moves onto A's bearing.
    scene = Scene(74, radar_velocity)
    first, second = np.array((1.20, 0.0)), np.array((2.90, -1.40))
    velocity, closing = np.array((0.50, 0.0)), np.array((0.57, 1.00))
    for _ in range(9):
        scene.step((first, velocity, 11), (second, velocity, 10))
        first += velocity / HZ
        second += velocity / HZ
    first_id, second_id = scene.assert_people(first, second)
    [original] = [tr for tr in scene.det.confirmed_tracks() if tr.id == first_id]

    # Act: B crosses behind A, is hidden for two seconds, then steps back into view.
    for _ in range(14):
        scene.step((first, velocity, 11), (second, closing, 10))
        first += velocity / HZ
        second += closing / HZ
    for _ in range(20):
        scene.step((first, velocity, 11))
        first += velocity / HZ
        second += velocity / HZ
        assert original in scene.det.confirmed_tracks()
        assert (scene.frame - 1) / HZ - original.last < 0.3
    emerging = np.array((0.50, 0.65))
    for _ in range(15):
        scene.step((first, velocity, 11), (second, emerging, 10))
        first += velocity / HZ
        second += emerging / HZ
        assert original in scene.det.confirmed_tracks()

    # Assert: A never disappears or takes B's place; B still has its own live track.
    assert len(scene.det.confirmed_tracks()) == 2
    assert original.pos == pytest.approx(first, abs=0.35)
    [other] = [tr for tr in scene.det.confirmed_tracks() if tr is not original]
    assert other.pos == pytest.approx(second, abs=0.35)
    assert (scene.frame - 1) / HZ - min(original.last, other.last) < 0.3
    assert len(scene.alerts) <= 3
    assert other.id in {second_id, *(tid for _, tid, _ in scene.alerts[2:])}


class SpeedChangeScene(Scene):
    def __init__(self, seed, before, after, change_at, **kwargs):
        super().__init__(seed, before, **kwargs)
        self.after = np.asarray(after)
        self.change_at = change_at

    def radar_pose(self, t):
        """Continuous position through an instantaneous change of speed."""
        if t < self.change_at:
            return self.radar_velocity * t, self.radar_velocity
        return self.radar_velocity * self.change_at + self.after * (t - self.change_at), self.after


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_person_stops_half_a_metre_from_learned_wall(radar_velocity):
    # Arrange: first walk past a wall long enough to learn the reflecting cells.
    scene = SpeedChangeScene(75, WALKING, radar_velocity, 2.4)
    wall = np.array((5.55, 1.34))
    walls = ((4.35, 1.34), (4.95, 1.34), wall, (6.15, 1.34))
    for _ in range(24):
        scene.step(clutter=walls)
    assert scene.det.in_clutter(wall[None, :], 2.4)[0]
    stop = wall - (0.0, 0.50)
    velocity, slowing = np.array((0.64, 0.0)), np.array((0.27, 0.0))
    person = stop - (19 * velocity + 5 * slowing) / HZ
    for frames, speed in ((19, velocity), (5, slowing)):
        for _ in range(frames):
            scene.step((person, speed, 10), clutter=walls)
            person += speed / HZ
    ids = scene.assert_people(stop)
    [original] = scene.det.confirmed_tracks()

    # Act: stand next to the wall for five seconds, then walk on.
    for _ in range(50):
        scene.step((stop, STILL, 10), clutter=walls)
        assert original in scene.det.confirmed_tracks()
    assert original.life == 'static'
    assert original.pos == pytest.approx(stop, abs=0.35)
    departing = np.array((0.62, 0.10))
    for k in range(12):
        person = stop + departing * k / HZ
        scene.step((person, departing, 10), clutter=walls)
        assert original in scene.det.confirmed_tracks()

    # Assert: the learned wall neither hides the walker nor creates an extra alert.
    assert scene.assert_people(person) == ids


class _StopScene(Scene):
    """The walking B2 patrols sideways, keeping the person in view for the full stand."""

    def radar_pose(self, t):
        _, pace = self.radar_velocity
        half = t % 12.0
        sign = 1.0 if half < 6.0 else -1.0
        u = half % 6.0
        # Constant walking pace during the approach, with one-second turnarounds.
        ramp = max(0.0, u - 5.0)
        return (np.array((0.0, pace * (2.0 + sign * (2.5 - u + ramp ** 2)))),
                np.array((0.0, sign * pace * (2.0 * ramp - 1.0))))


def _gradual_stop_scene(seed, motion, walking, clutter_removed):
    scene = _StopScene(seed, STILL, pose_lag=POSE_LAG, direct_velocity=walking,
                       quantized_doppler=True)
    profile = np.random.Generator(scene.rng.bit_generator.jumped(3))
    pace, duration, speed = profile.uniform((0.3, 1.0, 1.0), (0.6, 3.0, 1.4))
    if walking:
        scene.radar_velocity = np.array((0.0, pace))
    stance = np.array((3.1, -0.55 if motion == 'crossing' else 0.5))
    direction = np.array((0.0, 1.0) if motion == 'crossing' else (-1.0, 0.0))
    times = (0.0, 1.5, 1.5 + duration * 0.5, 1.5 + duration * 0.75, 1.5 + duration)
    speeds = (speed, speed, 0.5, 0.25, 0.0)
    end = times[-1]
    wall = (stance + (0.18, 0.47), stance + (-0.3, 0.49)) if motion == 'vent' else ()
    hub = stance + (0.0, 0.40)
    identity = None
    samples = []
    for k in range(math.ceil((end + 20) * HZ)):
        t = k / HZ
        v = float(np.interp(t, times, speeds))
        remaining = sum((b - max(a, t)) * (float(np.interp(max(a, t), times, speeds)) + w) / 2
                        for a, b, w in zip(times, times[1:], speeds[1:]) if b > t)
        person = stance - direction * remaining
        # The vent comes on after the stop and runs for the rest of the stand.
        vent = ventilation_returns(hub, t, 3) if motion == 'vent' and t >= end + 2.0 else ()
        scene.step((person, direction * v, 8), *vent, clutter=wall,
                   clutter_tag=1.0 if clutter_removed else None)
        if scene.alerts and identity is None:
            identity = scene.alerts[0][1]
        if t >= end:
            samples.append([(tr.id, tr.life, math.dist(tr.pos, stance))
                            for tr in scene.det.confirmed_tracks()])
    return scene, identity, samples


@pytest.mark.parametrize('motion', ['radial', 'crossing', 'vent'])
@pytest.mark.parametrize('walking', [False, True], ids=['parked', 'walking'])
@pytest.mark.parametrize('clutter_removed', [False, True], ids=['cr-off', 'cr-on'])
def test_person_who_slows_to_a_stop_is_held_for_the_stand(motion, walking, clutter_removed):
    scene, identity, samples = _gradual_stop_scene(83, motion, walking, clutter_removed)

    assert identity is not None
    assert [tid for _, tid, _ in scene.alerts] == [identity]
    assert all([tid for tid, _, _ in frame] == [identity] for frame in samples)
    # Allow the stop cue to gather evidence, but require a static hold, not just a long coast.
    assert samples[-1][0][1] == 'static'
    assert max(error for frame in samples[20:] for _, _, error in frame) < 0.45


@pytest.mark.parametrize('walking', [False, True], ids=['parked', 'walking'])
@pytest.mark.parametrize('disappears', ['range', 'bearing', 'occluded'])
def test_person_who_vanishes_at_walking_speed_is_not_held(walking, disappears):
    scene = _StopScene(84, (0.0, 0.45 if walking else 0.0), quantized_doppler=True)
    side = disappears == 'bearing'
    start = np.array((2.6, 0.0) if side else (3.6, 0.4))
    velocity = np.array((0.0, 1.2) if side else (1.2, 0.0))
    for k in range(125):
        t = k / HZ
        person = start + t * velocity
        radar, _ = scene.radar_pose(t)
        x, y = person - radar
        visible = ((not side or abs(math.atan2(y, x)) <= math.radians(55))
                   and (disappears != 'occluded' or t < 1.8))
        people = ((person, velocity, 8),) if visible else ()
        scene.step(*people)
        if not visible:
            assert all(tr.life != 'static' for tr in scene.det.confirmed_tracks())

    assert len(scene.alerts) == 1
    assert not scene.det.confirmed_tracks()


def test_person_keeps_id_when_parked_b2_starts_walking():
    # Arrange: the radar begins parked with one walker in front of static walls.
    scene = SpeedChangeScene(76, STILL, WALKING, 1.8, pose_lag=POSE_LAG,
                             velocity_window=0.2, quantized_doppler=True)
    start, velocity = np.array((3.65, 0.65)), np.array((0.58, 0.0))
    walls = ((4.60, -0.45), (4.60, -0.10), (4.60, 0.25), *SIDE_WALL)
    for k in range(18):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 10), clutter=walls)
    ids = scene.assert_people(person)
    [original] = scene.det.confirmed_tracks()

    # Act: the B2 starts walking at 0.5 m/s, before the lagged velocity estimate catches up.
    for k in range(18, 38):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 10), clutter=walls)
        assert original in scene.det.confirmed_tracks()

    # Assert: the existing walker is tracked again, and the walls never alert.
    assert scene.assert_people(person) == ids


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='After ego compensation the 0.3 m/s static Doppler filter removes <0.1 m/s '
           'micro-motion as clutter; without a known background or other cues, '
           'a previously unseen stationary person cannot seed a track.',
)
@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_person_standing_still_from_first_sighting(radar_velocity):
    # Arrange: the person stands beside the B2's walking line, with small postural sway.
    scene = Scene(57, radar_velocity)
    stance = np.array((2.35, 0.95))
    beam_half_angle = math.radians(55)

    # Act: the person is only visible in the forward beam, until the walking B2 passes.
    for k in range(55):
        phase = 2.0 * math.pi * k / HZ
        person = stance + (0.012 * math.sin(phase), 0.0)
        velocity = (0.024 * math.pi * math.cos(phase), 0.0)   # peak ground speed < 0.08 m/s
        radar, _ = scene.radar_pose(k / HZ)
        ray = person - radar
        if abs(math.atan2(ray[1], ray[0])) <= beam_half_angle:
            scene.step((person, velocity, 10))
        else:
            scene.step()

    # Assert: one alert locates the stationary person while they are in view.
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert pos == pytest.approx(stance, abs=0.35)
    radar, _ = scene.radar_pose(t)
    ray = stance - radar
    assert abs(math.atan2(ray[1], ray[0])) <= beam_half_angle


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('seed', [81, (81, 6), (81, 18)],
                         ids=['seed-81', 'seed-81.6', 'seed-81.18'])
def test_person_gesturing_in_place_alerts(radar_velocity, seed):
    # Arrange: the torso is still; a hand sweeps forward and back about 25 cm each cycle.
    scene = Scene(seed, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    stance = np.array((3.75, 0.6))
    reach = 0.125

    # Act: only three hand/forearm returns have appreciable ground Doppler (peak 0.79 m/s).
    for k in range(35):
        phase = 2 * math.pi * k / HZ
        hand = stance + (reach * math.sin(phase), 0.10)
        hand_velocity = (2 * math.pi * reach * math.cos(phase), 0.0)
        scene.step((stance, STILL, 6), (hand, hand_velocity, 3, 19.0), clutter=SIDE_WALL)

    # Assert: an alert locates the gesturing person without them ever taking a step.
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert t <= 3.0
    assert pos == pytest.approx(stance, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_person_sits_for_ten_seconds_then_resumes_walking(radar_velocity):
    # Arrange: the person walks ahead; the following B2 stops short of passing them.
    scene = SpeedChangeScene(82, radar_velocity, STILL, 6.0, quantized_doppler=True)
    velocity = np.array((0.82, 0.10))
    start = np.array((3.55, 0.95))
    for k in range(22):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 10), clutter=SIDE_WALL)
    ids = scene.assert_people(person)

    # Act: the person sits, with only three weak, almost stationary upper-body returns.
    seated = person + (0.14, 0.02)
    for k in range(100):
        sway = 0.008 * math.sin(2 * math.pi * k / HZ)
        sway_speed = 0.016 * math.pi * math.cos(2 * math.pi * k / HZ)
        scene.step((seated + (sway, 0.0), (sway_speed, 0.0), 3, 16.0), clutter=SIDE_WALL)
        tracks = scene.det.confirmed_tracks()
        assert len(tracks) == 1
        [held] = tracks
        assert held.id == ids[0]
        assert held.pos == pytest.approx(seated, abs=0.35)
    returning = np.array((-0.65, 0.10))
    for k in range(15):
        person = seated + returning * k / HZ
        scene.step((person, returning, 10), clutter=SIDE_WALL)
        assert [tr.id for tr in scene.det.confirmed_tracks()] == list(ids)

    # Assert: both phases of walking are observed and there is only one ever-alerted ID.
    assert scene.assert_people(person) == ids


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Mirrors can fall beyond the same-range/near-bearing ghost gates; their '
           'weaker but coherent motion also fits real parallel walkers without a wall map.',
)
@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_person_alerts_without_either_corridor_echo(radar_velocity):
    # Arrange: a 2.4 m corridor, with a walker just off the centerline.
    scene = Scene(83, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    start, velocity = np.array((5.65, 0.23)), np.array((-0.62, 0.0))
    walls = tuple((x, y) for x in np.arange(2.0, 6.1, 0.5) for y in (-1.2, 1.2))

    # Act: both walls reflect motion at the walker's Doppler, with fewer and weaker returns.
    walker_id = None
    for k in range(30):
        person = start + velocity * k / HZ
        radar, speed = scene.radar_pose(k / HZ)
        ray = person - radar
        doppler = ray @ (velocity - speed) / np.linalg.norm(ray)
        views = [(person, velocity, 12)]
        for y, count in ((-1.2, 5), (1.2, 6)):
            mirror = (person[0], 2 * y - person[1])
            if abs(math.atan2(mirror[1] - radar[1], mirror[0] - radar[0])) <= math.pi / 3:
                views.append((mirror, velocity, count, 17.0, doppler))
        clutter = [(x, y) for x, y in walls
                   if abs(math.atan2(y - radar[1], x - radar[0])) <= math.pi / 3]
        scene.step(*views, clutter=clutter)
        if k >= 12:
            [track] = [tr for tr in scene.det.confirmed_tracks()
                       if np.linalg.norm(tr.pos - person) < 0.35]
            assert k / HZ - track.last < 0.3
            if walker_id is None:
                walker_id = track.id
            assert track.id == walker_id

    # Assert: the direct track alerted and neither of its wall reflections did.
    [(t, _, pos)] = [alert for alert in scene.alerts if alert[1] == walker_id]
    assert pos == pytest.approx(start + velocity * t, abs=0.35)
    assert len(scene.alerts) == 1


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('seed', [84, (84, 4), (84, 15), (84, 22)],
                         ids=['seed-84', 'seed-84.4', 'seed-84.15', 'seed-84.22'])
def test_walker_with_three_or_four_returns_alerts(radar_velocity, seed):
    # Arrange: a low-RCS child at 3–4 m; only a few body/limb reflections clear the SNR cut.
    scene = Scene(seed, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    start, velocity = np.array((3.85, 0.72)), np.array((-0.45, 0.0))

    # Act: observe 3–4 marginal returns per frame as they walk toward the radar.
    for k in range(11):
        person = start + velocity * k / HZ
        scene.step((person, velocity, 3 + k % 2, 15.0), clutter=SIDE_WALL)

    # Assert: the sparse walker alerts and is still being observed inside the 3–4 m band.
    scene.assert_people(person)
    [(t, _, pos)] = scene.alerts
    radar, _ = scene.radar_pose(t)
    assert 3.0 <= np.linalg.norm(start + velocity * t - radar) <= 4.0
    assert pos == pytest.approx(start + velocity * t, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
def test_three_close_walkers_get_distinct_alerts_after_splitting(radar_velocity):
    # Arrange: three people approach shoulder-to-shoulder, 0.75 m apart.
    scene = SpeedChangeScene(85, radar_velocity, STILL, 3.0, pose_lag=POSE_LAG,
                             quantized_doppler=True)
    people = np.array(((6.12, -0.72), (6.12, 0.03), (6.12, 0.78)))
    counts = (8, 10, 9)
    velocity = np.array((-0.46, 0.0))
    for _ in range(50):
        scene.step(*[(pos, velocity, n) for pos, n in zip(people, counts)])
        people += velocity / HZ
    initial_ids = {tr.id for tr in scene.det.confirmed_tracks()}
    assert initial_ids
    assert all(min(np.linalg.norm(tr.pos - pos) for pos in people) < 0.45
               for tr in scene.det.confirmed_tracks())

    # Act: the center person continues forward; the others peel left and right.
    departing = np.array(((0.46, -0.66), (-0.46, 0.0), (0.49, 0.65)))
    for _ in range(24):
        scene.step(*[(pos, vel, n) for pos, vel, n in zip(people, departing, counts)])
        people += departing / HZ
        assert initial_ids <= {tr.id for tr in scene.det.confirmed_tracks()}

    # Assert: even if initially unresolved, all three separating people get distinct alerts.
    final_ids = scene.assert_people(*(people - departing / HZ))
    assert initial_ids <= set(final_ids)


class PatrolDash(AcceleratingScene):
    accel_at, brake_at, ramp_s, peak_speed = 0.3, 1.9, 0.35, 1.5


PATROLS = (
    ('straight-1.0', 1.0, 0.0, 22, (((4.5, 0.15), (-0.85, 0.0), 0.0),)),
    ('straight-1.5', 1.5, 0.0, 22, (((5.6, -0.32), (-0.85, 0.18), 0.0),)),
    ('straight-2.0', 2.0, 0.0, 19, (((6.5, 0.18), (-1.0, 0.0), 0.0),)),
    ('arc-crossing', 1.5, 0.8, 24, (((3.9, 2.4), (-0.52, -0.88), 0.0),
                                    ((4.7, 0.4), (-0.5, 0.74), 0.0))),
    ('turn-1.0', 0.0, 1.0, 25, (((2.3, 2.6), (-0.49, -0.78), 0.0),)),
    ('turn-1.5', 0.0, 1.5, 24, (((1.7, 2.6), (-0.42, -0.77), 0.0),)),
    ('dash-stop-walk', 0.0, 0.0, 28, (((4.9, 0.15), (-0.85, 0.0), 0.95),)),
    ('dash-jogger', 0.0, 0.0, 26, (((6.0, -0.1), (-1.65, 0.0), 0.25),)),
)
PATROL_CLUTTER = tuple(
    [(x, y) for x in np.arange(2.0, 7.0, 0.6) for y in (-2.1, 2.8)]
    + [(x, 5.2) for x in np.arange(-3.0, 4.0, 0.6)]
    + [(6.6, y) for y in np.arange(-1.3, 1.5, 0.38)]
    + [(3.5, -0.80), (4.72, 1.7), (0.25, 3.80), (-1.4, 3.1)]
)


def patrol_outcome(patrol, seed=113, *, direct_velocity=False, appears=0.0, **options):
    """Count clutter alerts, missed walkers and identity switches."""
    name, speed, yaw_rate, frames, actors = patrol
    cls = PatrolDash if name.startswith('dash') else Scene
    scene = cls(seed, (speed, 0.0), yaw_rate=yaw_rate, mount_x=0.34, pose_lag=POSE_LAG,
                velocity_window=0.2, quantized_doppler=True, direct_velocity=direct_velocity,
                azimuth_bin_deg=15.0, **options)
    wall_alerts = switches = 0
    alerts_at = 0
    last_id, last_seen = [None] * len(actors), [-math.inf] * len(actors)

    def visible(pos, radar, yaw):
        delta = pos - radar
        side = math.remainder(math.atan2(delta[1], delta[0]) - yaw, 2 * math.pi)
        return abs(side) < math.radians(60) and 0.6 <= math.hypot(*delta) < 7.0

    observed_until = [0.0] * len(actors)
    for k in range(frames):
        t = k / HZ
        radar, _ = scene.radar_pose(t)
        yaw = yaw_rate * t
        truth = {}
        people = []
        for i, (start, velocity, begins) in enumerate(actors):
            pos = np.asarray(start) + np.asarray(velocity) * max(0.0, t - begins)
            if t >= appears and visible(pos, radar, yaw):
                people.append((pos, velocity if t >= begins else STILL, 11))
                truth[i] = pos
                observed_until[i] = t
        clutter = [pos for pos in PATROL_CLUTTER if visible(pos, radar, yaw)]
        scene.step(*people, clutter=clutter)
        for _, _, pos in scene.alerts[alerts_at:]:
            wall_alerts += not any(math.dist(pos, person) < 0.70 for person in truth.values())
        alerts_at = len(scene.alerts)

        # One-to-one nearest matches of fresh tracks only. Retained or stale IDs do not
        # count as seeing someone, and a replaced or swapped track counts as a switch.
        candidates = sorted((math.dist(tr.pos, pos), i, tr.id)
                            for i, pos in truth.items() for tr in scene.det.confirmed_tracks()
                            if t - tr.last < 0.25)
        matched_people, matched_tracks = set(), set()
        for distance, i, tid in candidates:
            if distance >= 0.70:
                break
            if i in matched_people or tid in matched_tracks:
                continue
            matched_people.add(i)
            matched_tracks.add(tid)
            switches += last_id[i] is not None and tid != last_id[i]
            last_id[i], last_seen[i] = tid, t

    missed = sum(end - seen > 0.35 for end, seen in zip(observed_until, last_seen))
    return wall_alerts, missed, switches


@pytest.mark.parametrize('patrol', PATROLS, ids=[patrol[0] for patrol in PATROLS])
def test_fast_patrol_retains_people_without_alerting_on_clutter(patrol):
    assert patrol_outcome(patrol, direct_velocity=True, adaptive_static_doppler=True,
                          wrap_static_doppler=True) == (0, 0, 0)


@pytest.mark.parametrize('seed', [113, (113, 10), (113, 15), (113, 18), (113, 25)],
                         ids=['seed-113', 'seed-113.10', 'seed-113.15', 'seed-113.18',
                              'seed-113.25'])
def test_fast_patrol_confirms_crossing_walker_first_seen_one_frame_late(seed):
    # Both walkers reach the beam 0.1 s in, so each track's fifth hit comes after only 0.4 s of
    # motion. The second walker's Doppler wraps and cannot be told from a wall that early, but
    # it must keep those hits: a fresh set of five confirms it only once the two have merged.
    [patrol] = [patrol for patrol in PATROLS if patrol[0] == 'arc-crossing']
    assert patrol_outcome(patrol, seed, appears=0.1, direct_velocity=True,
                          adaptive_static_doppler=True, wrap_static_doppler=True) == (0, 0, 0)


class CountingScene(Scene):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.returned = []

    def returns(self, *args, **kwargs):
        points = super().returns(*args, **kwargs)
        self.returned.append(len(points))
        return points


@pytest.mark.parametrize('direction', [-1, 1])
def test_fast_patrol_rejects_aliased_static_doppler_but_keeps_approaching_person(direction):
    scene = CountingScene(1, (direction * 2.125, 0.0), quantized_doppler=True,
                          wrap_static_doppler=True)
    wall = (5.0, 0.0)
    person = (3.0, 0.0)
    scene.step((person, (-direction, 0), 8), clutter=[wall])
    foreground = scene.det.frames[-1].points
    person_returns, wall_returns = scene.returned
    assert wall_returns > 0
    assert len(foreground) == person_returns
    assert np.max(foreground[:, 0]) < 3.3
    assert np.all(foreground[:, 4] * direction > 0)


def test_adaptive_static_gate_rejects_the_same_projection_error_only_at_speed():
    detector = Detector(None, height_band=False, static_doppler=0.3,
                        adaptive_static_doppler=True)
    static = np.array([[4.0, 0.0, 0.0, 24.0, 0.32]])
    slow = detector.filter(static - (0, 0, 0, 0, 1.0), (0.0, 0.0), (1.0, 0.0))
    fast = detector.filter(static - (0, 0, 0, 0, 2.0), (0.0, 0.0), (2.0, 0.0))
    assert len(slow.points) == 1
    assert len(fast.points) == 0


def test_adaptive_static_gate_relaxes_after_a_short_velocity_ramp():
    detector = Detector(None, height_band=False, static_doppler=0.3,
                        adaptive_static_doppler=True)
    wall = np.array([[4.0, 0.0, 0.0, 24.0, -0.67]])
    detector.filter(wall, (0.0, 0.0), (0.2, 0.0), t=0.0)
    rising = detector.filter(wall, (0.0, 0.0), (1.0, 0.0), t=0.1)
    settled = detector.filter(wall, (0.0, 0.0), (1.0, 0.0), t=0.2)
    assert len(rising.points) == 0
    assert len(settled.points) == 1


def test_adaptive_static_gate_ignores_velocity_steps_between_clouds_of_one_burst():
    # The operator link can deliver clouds 0.4 ms apart. If their velocity samples differ by the
    # 0.05 m/s that real B2 odometry shows between samples, dividing by that gap would claim an
    # acceleration of 125 m/s^2 and widen the static cutoff to 5 m/s, hiding every mover.
    detector = Detector(None, height_band=False, static_doppler=0.3,
                        adaptive_static_doppler=True)
    walker = np.array([[4.0, 0.0, 0.0, 24.0, 0.3]])   # 0.55 m/s away from a robot at 0.25 m/s
    detector.filter(walker, (0.0, 0.0), (0.2, 0.0), t=10.0)
    burst = detector.filter(walker, (0.0, 0.0), (0.25, 0.0), t=10.0004)
    assert len(burst.points) == 1


def test_adaptive_static_gate_keeps_the_acceleration_seen_across_a_burst():
    detector = Detector(None, height_band=False, static_doppler=0.3,
                        adaptive_static_doppler=True)
    wall = np.array([[4.0, 0.0, 0.0, 24.0, -0.67]])
    detector.filter(wall, (0.0, 0.0), (0.2, 0.0), t=0.0)
    detector.filter(wall, (0.0, 0.0), (1.0, 0.0), t=0.1)        # a real 8 m/s^2 ramp
    burst = detector.filter(wall, (0.0, 0.0), (1.0, 0.0), t=0.1003)
    assert len(burst.points) == 0


def fan_returns(stand, t):
    # The head sweeps every 10 s, reaching about 0.3 m/s at the middle of its arc.
    # A dominant blade glint aliases in both time and Doppler.
    sweep_rate = 2 * math.pi * 0.1
    sweep = sweep_rate * t
    turn = math.tanh(2.5 * math.sin(sweep))
    angle = 0.95 * turn
    angular_speed = 0.95 * 2.5 * sweep_rate * math.cos(sweep) * (1 - turn ** 2)
    head = stand + (0.20 * math.sin(angle), 0.20 * (math.cos(angle) - 1))
    head_velocity = 0.20 * angular_speed * np.array((math.cos(angle), -math.sin(angle)))
    spin = 2 * math.pi * 11.1
    phase = spin * t
    # Mostly cross-range blade rotation: about 2 m/s radial from the parked view,
    # with a changing projection as the B2 walks past.
    projection = np.array((0.004, 0.14))
    tip = head + projection * math.sin(phase)
    tip_velocity = head_velocity + spin * projection * math.cos(phase)
    return ((stand, STILL, 6), (head, head_velocity, 2, 19.0), (tip, tip_velocity, 3, 19.0))


def door_returns(hinge, t):
    # A rigid 0.9 m panel swings through 90 degrees in 1.6 s, after a quiet start.
    progress = min(1.0, max(0.0, (t - 0.3) / 1.6))
    angle = math.pi / 4 * (1 - math.cos(math.pi * progress))
    angular_speed = math.pi ** 2 / (4 * 1.6) * math.sin(math.pi * progress)
    panel = np.array((-math.sin(angle), math.cos(angle)))
    tangent = np.array((-panel[1], panel[0]))
    return tuple((hinge + r * panel, r * angular_speed * tangent, 2, 18.0)
                 for r in (0.10, 0.29, 0.48, 0.67, 0.86))


def curtain_returns(anchor, t):
    # Three weak reflecting folds sway at slightly different phases in the same draft.
    omega = 2 * math.pi * 0.5
    return tuple((anchor + (amplitude * math.sin(omega * t + phase), y),
                  (omega * amplitude * math.cos(omega * t + phase), 0.0), 1, 16.0)
                 for y, amplitude, phase in ((-0.18, 0.06, 0.4), (0.0, 0.12, 0.0),
                                             (0.18, 0.09, -0.5)))


def ventilation_returns(hub, t, sector_returns):
    # Simultaneous glints come from the approaching and receding sides of a
    # rotor. Their XY extent is unresolved and the Doppler spread stays constant.
    # A fractional rate alternates whole counts, so four frames hold 4 * sector_returns.
    phase = 2 * math.pi * 1.2 * t
    frame = round(t * HZ)
    count = math.floor(sector_returns * (frame + 1)) - math.floor(sector_returns * frame)
    return ((hub, STILL, 4),
            (hub + (0.02 * math.sin(phase), 0.04), (1.1, 0.0), count, 18.0),
            (hub + (-0.02 * math.sin(phase), -0.04), (-1.1, 0.0), count, 18.0))


FAN_ALERTS = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Aliased blade glints reverse beside a still stand, like a hand beside a torso')
DOOR_ALERTS = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='A single swing looks like a short walk and stop before the panel settles')
# Each sign of a rotor seeds its own cluster; 2.5 and 2.75 returns per frame straddle the
# ten points that start a track, as random sparse counts do.
NUISANCES = [
    # name, source, seconds, parked marks, walking marks
    ('fan', fan_returns, 20, FAN_ALERTS, FAN_ALERTS),
    ('door', door_returns, 8, DOOR_ALERTS, DOOR_ALERTS),
    ('curtain', curtain_returns, 8, (), ()),
    ('ventilation-sparse', partial(ventilation_returns, sector_returns=2), 120, (), ()),
    ('ventilation-seed-gate', partial(ventilation_returns, sector_returns=2.5), 120, (), ()),
    ('ventilation-above-seed-gate', partial(ventilation_returns, sector_returns=2.75), 120,
     (), ()),
    ('ventilation-dense', partial(ventilation_returns, sector_returns=3), 120, (), ()),
]


@pytest.mark.parametrize('source,seconds,radar_velocity', [
    pytest.param(source, seconds, velocity, id=f'{name}-{label}', marks=marks)
    for name, source, seconds, parked, walking in NUISANCES
    for label, velocity, marks in (('parked', STILL, parked), ('walking', WALKING, walking))
])
def test_non_human_motion_does_not_alert(source, seconds, radar_velocity):
    # Arrange: each fixture sits 3.8 m ahead, off the B2's line of travel.
    scene = Scene(86, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    anchor = np.array((3.75, 0.7))

    # Act: watch the source continuously when parked, or until the B2 walks past it.
    for k in range(seconds * HZ):
        t = k / HZ
        radar, _ = scene.radar_pose(t)
        x, y = anchor - radar
        if abs(math.atan2(y, x)) > math.radians(55):
            break
        scene.step(*source(anchor, t), clutter=SIDE_WALL)

    # Assert: the source should not be reported as a person.
    assert not scene.alerts, f'{len(scene.alerts)} nuisance alert(s): {scene.alerts}'


@pytest.mark.parametrize('motion,curtain', [
    pytest.param(0.20, False, id='approach-0.20'),
    pytest.param(0.25, True, id='approach-0.25-curtain'),
    pytest.param(0.30, False, id='approach-0.30'),
    pytest.param('tangential', True, id='tangential-curtain'),
    pytest.param('shuffle', True, id='shuffle-curtain'),
])
def test_slow_person_alerts_while_b2_is_parked(motion, curtain):
    scene = Scene(46, STILL, pose_lag=POSE_LAG, velocity_window=0.2, quantized_doppler=True,
                  parked_slow_mover=True)
    wall_and_furniture = (*SIDE_WALL, (3.3, 1.65), (3.6, 1.65))
    anchor = np.array((3.75, 0.92) if motion != 'tangential' else (2.90, -1.32))
    warmup = 2 * HZ

    def returns(t):
        if motion == 'tangential':
            # 0.28 m/s across the beam, including an interval of zero measured Doppler.
            velocity = np.array((-0.04, 0.28))
            pos = np.array((2.3, -2.0)) + velocity * t
        elif motion == 'shuffle':
            omega = 2 * math.pi * 1.5
            phase = omega * t
            pos = np.array((3.75 - 0.17 * t - 0.014 * math.sin(phase), 0.4))
            speed = -0.17 - 0.014 * omega * math.cos(phase)
            toe_reach = 0.025
            foot = pos + (toe_reach * math.sin(phase), 0.10)
            return pos, ((pos, (speed, 0.0), 6),
                         (foot, (speed + toe_reach * omega * math.cos(phase), 0.0), 2, 19.0))
        else:
            velocity = np.array((-motion, 0.0))
            pos = np.array((4.25, 0.25)) + velocity * t
        return pos, ((pos, velocity, 8),)

    for k in range(warmup + 10 * HZ):
        background = curtain_returns(anchor, k / HZ) if curtain else ()
        person = returns((k - warmup) / HZ)[1] if k >= warmup else ()
        scene.step(*background, *person, clutter=wall_and_furniture)

    assert len(scene.alerts) == 1
    t, _, xy = scene.alerts[0]
    elapsed = t - warmup / HZ
    assert 0.0 <= elapsed <= 5.0  # a proof needs 3 s of steady motion, then confirmation
    assert math.dist(xy, returns(elapsed)[0]) < 0.5
    scene.assert_people(returns(10 - 1 / HZ)[0])


@pytest.mark.parametrize('held_pace,passing_pace', [
    pytest.param(0.20, 0.20, id='slow-passes-slow'),
    pytest.param(0.20, 0.70, id='ordinary-passes-slow'),
    pytest.param(0.70, 0.20, id='slow-passes-ordinary'),
])
def test_parked_passer_alerts_without_taking_held_id(held_pace, passing_pace):
    scene = Scene(72, STILL, quantized_doppler=True, parked_slow_mover=True)
    first, first_velocity = np.array((3.55, 0.20)), np.array((-held_pace, 0.0))
    # Slow down before stopping, as the ordinary tracker expects for a hold.
    brake = 0.5 if held_pace >= 0.30 else 0.0
    slowing = np.array((-0.25, 0.0))
    for k in range(13 * HZ):
        t = k / HZ
        people = ()
        if t >= 2:
            remaining = max(8 - t, 0.0)
            pos = first - first_velocity * max(remaining - brake, 0.0)
            pos -= slowing * min(remaining, brake)
            speed = first_velocity if remaining > brake else slowing if remaining else STILL
            people = ((pos, speed, 8),)
        scene.step(*people, clutter=SIDE_WALL)

    [held] = scene.det.confirmed_tracks()
    [(_, first_id, _)] = scene.alerts
    assert held.id == first_id and held.life == 'static'
    held_pos = held.pos.copy()
    assert math.dist(held_pos, first) < 0.25

    # B passes 1 m away without stopping; A continues to supply stationary returns.
    start, velocity = np.array((4.8, 1.2)), np.array((-passing_pace, 0.0))
    entry = scene.frame / HZ
    for k in range(round((8.5 if passing_pace < 0.30 else 3.1) * HZ)):
        second = start + velocity * (k / HZ)
        scene.step((first, STILL, 8), (second, velocity, 8), clutter=SIDE_WALL)
        [current] = [tr for tr in scene.det.confirmed_tracks() if tr.id == first_id]
        assert current.life == 'static'
        assert math.dist(current.pos, held_pos) < 0.05

    assert len(scene.alerts) == 2
    t, second_id, alert_pos = scene.alerts[1]
    assert second_id != first_id
    assert math.dist(alert_pos, start + velocity * (t - entry)) < 0.35
    [passing] = [tr for tr in scene.det.confirmed_tracks() if tr.id == second_id]
    assert math.dist(passing.pos, second) < 0.35


@pytest.mark.parametrize('echo', [False, True], ids=['two-people', 'angular-echo'])
def test_parked_slow_paths_distinguish_a_walker_from_an_echo(echo):
    scene = Scene(72, STILL, quantized_doppler=True, parked_slow_mover=True)
    velocity = np.array((-0.20, 0.0))
    starts = np.array(((4.65, 0.20), (4.15, 1.55)))  # 1.44 m apart, with 8 vs 15 returns
    velocities = np.stack((velocity, velocity))
    if echo:
        # A sidelobe moves on its own straight path too, but rotates the direct return's
        # position and velocity by the same angle and shares its radial Doppler.
        angle = math.radians(-18)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, -s), (s, c)))
        starts[0], velocities[0] = rotation @ starts[1], rotation @ velocity

    for k in range(12 * HZ):
        elapsed = k / HZ - 2
        positions = starts + velocities * elapsed
        people = list(zip(positions, velocities, (8, 15))) if elapsed >= 0 else ()
        scene.step(*people, clutter=SIDE_WALL)

    expected = (1,) if echo else (0, 1)
    assert len(scene.alerts) == len(expected)
    identified = set()
    for t, _, pos in scene.alerts:
        [person] = [i for i in expected
                    if math.dist(pos, starts[i] + velocities[i] * (t - 2)) < 0.35]
        identified.add(person)
    assert identified == set(expected)
    scene.assert_people(*(positions[i] for i in expected))


def parked_cr_person(motion, pace, tag):
    """Same trajectories with/without hardware filtering for latency comparisons."""
    scene = Scene(104, STILL, velocity_window=0.2, quantized_doppler=True)
    stance = np.array((3.75, 0.4))
    entry = 2.0
    for k in range(90):
        elapsed = k / HZ - entry
        people = ()
        if elapsed >= 0:
            if motion == 'approach':
                velocity = np.array((-pace, 0.0))
                people = ((stance + velocity * elapsed, velocity, 8),)
            elif motion == 'tangential':
                # The torso crosses a Doppler null; opposite leg glints remain visible
                # even at broadside. A rigid perfectly tangential reflector would be lost.
                pos = stance + (0.0, pace * (elapsed - 1.5))
                omega = 2 * math.pi * (1.0 + pace)
                stride = 0.025 * math.sin(omega * elapsed)
                speed = 0.025 * omega * math.cos(omega * elapsed)
                people = ((pos, (0.0, pace), 4),
                          (pos + (stride, -0.07), (speed, pace), 5, 21.0),
                          (pos + (-stride, 0.07), (-speed, pace), 5, 21.0))
            elif motion == 'shuffle':
                omega = 2 * math.pi * 1.5
                phase = omega * elapsed
                pos = stance - (0.17 * elapsed + 0.014 * math.sin(phase), 0.0)
                speed = -0.17 - 0.014 * omega * math.cos(phase)
                people = ((pos, (speed, 0.0), 6),
                          (pos + (0.025 * math.sin(phase), 0.10),
                           (speed + 0.025 * omega * math.cos(phase), 0.0), 3, 19.0))
            else:
                # Small weight shifts, not enough radial speed to cross the old cutoff.
                people = swaying_returns(stance, elapsed, 8, rate=0.6, reach=0.065)
        scene.step(*people, clutter=SIDE_WALL, clutter_tag=tag)
    return scene, entry


@pytest.mark.parametrize('motion,pace', [
    pytest.param(motion, pace, id=f'{motion}-{pace:.1f}')
    for motion in ('approach', 'tangential') for pace in (0.1, 0.2, 0.3)
] + [('shuffle', 0.0), ('fidget', 0.0)])
def test_cr_on_detects_slow_people_at_normal_latency(motion, pace):
    scene, entry = parked_cr_person(motion, pace, 1.0)
    [(t, tid, pos)] = scene.alerts
    assert 0.0 <= t - entry <= 1.5
    x, y = 3.75, 0.4
    if motion == 'approach':
        x -= pace * (t - entry)
    elif motion == 'tangential':
        y += pace * (t - entry - 1.5)
    elif motion == 'shuffle':
        x -= 0.17 * (t - entry)
    assert math.dist(pos, (x, y)) < 0.35
    assert [track.id for track in scene.det.confirmed_tracks()] == [tid]


def test_cr_on_keeps_id_when_a_slow_walker_stops_and_resumes():
    scene = Scene(106, STILL, quantized_doppler=True)
    start, velocity = np.array((4.3, 0.3)), np.array((-0.2, 0.0))
    for k in range(25):
        pos = start + velocity * (k / HZ)
        scene.step((pos, velocity, 8), clutter=SIDE_WALL, clutter_tag=1.0)
    stopped = start + 2.5 * velocity
    (tid,) = scene.assert_people(pos)

    # The hardware removes the person's stopped body while it stays put past lost_after.
    for k in range(85):
        scene.step((stopped, STILL, 8), clutter=SIDE_WALL, clutter_tag=1.0)
    [held] = scene.det.confirmed_tracks()
    assert (held.id, held.life) == (tid, 'static')
    assert math.dist(held.pos, stopped) < 0.2

    for k in range(22):
        pos = stopped + velocity * (k / HZ)
        scene.step((pos, velocity, 8), clutter=SIDE_WALL, clutter_tag=1.0)
    assert scene.assert_people(pos) == (tid,)


@pytest.mark.parametrize('echo', [False, True], ids=['two-people', 'angular-echo'])
def test_cr_on_keeps_slow_people_distinct_from_echoes(echo):
    scene = Scene(105, STILL, quantized_doppler=True)
    vel = np.array((-0.2, 0.0))
    left, right = np.array((4.25, 0.2)), np.array((3.9, 1.7))
    angle = math.radians(-23)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array(((c, -s), (s, c)))
    for k in range(50):
        t = k / HZ
        a, b = left + vel * t, right + vel * t
        if echo:
            # A weaker, coherently rotating angular copy shares the direct return's Doppler.
            a = rotation @ b
        scene.step((a, rotation @ vel if echo else vel, 4 if echo else 8), (b, vel, 12),
                   clutter=SIDE_WALL, clutter_tag=1.0)
    scene.assert_people(*((b,) if echo else (a, b)))
    assert max(t for t, _, _ in scene.alerts) <= 1.5


@pytest.mark.parametrize('source,seconds,allowed', [
    # These two already cause one false alert on every parked CR-off trial.
    pytest.param(source, seconds, int(name in ('fan', 'door')), id=name)
    for name, source, seconds, _, _ in NUISANCES
])
def test_cr_on_nuisance_does_not_increase_alerts(source, seconds, allowed):
    scene = Scene(86, STILL, velocity_window=0.2, quantized_doppler=True)
    anchor = np.array((3.75, 0.7))
    for k in range(seconds * HZ):
        scene.step(*source(anchor, k / HZ), clutter=SIDE_WALL, clutter_tag=1.0)
    assert len(scene.alerts) <= allowed, f'{len(scene.alerts)} nuisance alert(s): {scene.alerts}'


@pytest.mark.parametrize('switch', ['start', 'stop', 'flicker'])
@pytest.mark.parametrize('delay', [1, 2, 3, 4, 5])
def test_cr_transition_preserves_held_and_passing_ids(switch, delay):
    change = 6.0
    speed = (0.5, 0.0)
    if switch == 'start':
        before, after = STILL, speed
    elif switch == 'stop':
        before, after = speed, STILL
    else:
        before = after = STILL
    scene = SpeedChangeScene(107, before, after, change, velocity_window=0.2,
                             quantized_doppler=True)
    held_pos, held_vel = np.array((3.75, 1.0)), np.array((-0.35, 0.0))
    passer_vel = np.array((-0.70, 0.10))
    passer_start = np.array((5.7 if switch == 'stop' else 5.2, -1.3))
    # In the stop case, the passer enters as the antenna stops (rather than while still
    # walking). The first confirmed-on cloud can arrive as late as the fifth parked frame.
    entry = change if switch == 'stop' else change - 0.2
    held_id = None
    for k in range(103):
        t = k / HZ
        hold = held_pos + held_vel * min(t - 3.0, 0.0)
        since_switch = k - round(change * HZ)
        if switch == 'start':
            tag = 1.0 if since_switch < delay else (0.5 if since_switch == delay else 0.0)
        elif switch == 'stop':
            tag = 0.0 if since_switch < 0 else (0.5 if since_switch < delay else 1.0)
        else:
            tag = (1.0, 0.5, 0.0)[since_switch % 3] if 0 <= since_switch < delay else 1.0
        people = [(hold, held_vel if t < 3.0 else STILL, 8)]
        if t >= entry:
            passer = passer_start + passer_vel * (t - entry)
            people.append((passer, passer_vel, 9))
        scene.step(*people, clutter=SIDE_WALL, clutter_tag=tag,
                   hardware_clutter=True if switch == 'flicker' else None)
        if since_switch == -3:
            [held] = scene.det.confirmed_tracks()
            held_id = held.id
            assert held.life == 'static'
        if held_id is not None:
            [held] = [tr for tr in scene.det.confirmed_tracks() if tr.id == held_id]
            # A returning stationary echo can correct the held position. The ID must stay
            # with the stationary person, not jump to the passer across the scene.
            assert math.dist(held.pos, held_pos) < 0.50
    assert held.life == 'static'
    assert len(scene.alerts) == 2
    [(_, first, _), (t, passing, pos)] = scene.alerts
    assert first == held_id and passing != held_id and t <= change + 1.2
    assert math.dist(pos, passer_start + passer_vel * (t - entry)) < 0.35
    assert {tr.id for tr in scene.det.confirmed_tracks()} == {held_id, passing}


BELOW_WALKING_CUTOFF = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Below-cutoff returns cannot seed a person while the B2 walks; '
           'position-only motion also admits moving wall reflections',
)


@pytest.mark.parametrize('b2_speed,pace,motion', [
    pytest.param(
        b2_speed, pace, motion, id=f'b2-{b2_speed:g}-person-{pace:g}-{motion}',
        # Quantization can put the 0.3 m/s cases above the cutoff, even at patrol speed.
        marks=() if pace == 0.3 and (motion == 'approaching'
                                     or (motion == 'following' and b2_speed >= 0.6))
        else BELOW_WALKING_CUTOFF,
    )
    for b2_speed in (0.3, 0.6, 1.0, 1.9)
    for pace in (0.2, 0.3)
    for motion in ('approaching', 'tangential', 'following')
])
def test_slow_person_alerts_while_b2_walks(b2_speed, pace, motion):
    scene, start, velocity = slow_person_with_walking_b2(113, b2_speed, pace, motion)
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert math.dist(pos, start + velocity * t) < 0.50


def _slow_walking_b2_scene(seed, b2_speed):
    return Scene(seed, (b2_speed, 0.0), pose_lag=POSE_LAG, quantized_doppler=True,
                 direct_velocity=True, azimuth_bin_deg=15.0, pose_jitter=(0.025, 0.018, 0.012))


def slow_person_with_walking_b2(seed, b2_speed, pace, motion):
    scene = _slow_walking_b2_scene(seed, b2_speed)
    # At 1.9 m/s, even steady motion raises the adaptive cutoff above 0.3 m/s.
    seconds = 4.8 if b2_speed <= 1.0 else 3.8
    heading, end_relative = {
        'approaching': ((-1.0, 0.0), (0.60, 0.42)),
        'tangential': ((0.0, 1.0), (1.05, 0.75)),
        'following': ((1.0, 0.0), (1.20, 0.80)),
    }[motion]
    velocity = pace * np.array(heading)
    start = end_relative + (scene.radar_velocity - velocity) * seconds
    walls = ((2.6, -1.6), (3.4, -1.6), (4.4, -1.6), (5.8, 1.65), (6.2, 1.65))
    for k in range(round(seconds * HZ) + 1):
        t = k / HZ
        pos = start + velocity * t
        radar, _ = scene.radar_pose(t)
        if math.dist(pos, radar) <= 6.45:
            scene.step((pos, velocity, 9), clutter=walls)
        else:
            scene.step(clutter=walls)
    return scene, start, velocity


def test_first_alert_pin_for_slow_walker_stays_near_person_after_angle_bin_jump():
    # A few above-cutoff returns switch angle bins while the walker is approaching,
    # not stepping sideways. Don't project the apparent step into their first pin.
    scene, start, velocity = slow_person_with_walking_b2(
        np.random.SeedSequence([113, 25]), 1.0, 0.2, 'approaching')
    [(t, _, pin)] = scene.alerts
    assert math.dist(pin, start + velocity * t) <= 0.33


def test_first_alert_pin_for_slow_walker_stays_near_person_after_angle_bin_jump_without_clutter():
    # The angle-bin boundary can also create the false step without other objects in view.
    scene = _slow_walking_b2_scene(29, 0.3)
    start, velocity = np.array((3.56, 0.49)), np.array((-0.3, 0.0))
    for k in range(24):
        scene.step((start + velocity * (k / HZ), velocity, 9))

    [(t, _, pin)] = scene.alerts
    assert math.dist(pin, start + velocity * t) <= 0.33


def test_slow_person_does_not_alert_after_b2_starts_walking():
    # The person takes a few short steps before the B2 moves, not enough to confirm while parked.
    scene = SpeedChangeScene(47, STILL, WALKING, 2.5, quantized_doppler=True,
                             parked_slow_mover=True)
    start, pace = np.array((4.25, 0.25)), np.array((-0.20, 0.0))
    for k in range(55):
        person = ((start + pace * (k / HZ - 1.1), pace, 8),) if k >= 11 else ()
        scene.step(*person, clutter=SIDE_WALL)
    assert not scene.alerts


@pytest.mark.parametrize('amplitude,period,axis,from_turn', [
    pytest.param(amplitude, period, axis, from_turn,
                 id=f'{axis}-{amplitude}m-{period}s' + ('-from-turn' if from_turn else ''))
    for amplitude, period, axis, from_turn in (
        (0.25, 5, 'y', False), (0.25, 5, 'x', False),
        (0.3, 6, 'y', False), (0.3, 6, 'x', False),
        (0.4, 6, 'y', False), (0.4, 6, 'x', False),
        (0.3, 6, 'y', True), (0.4, 6, 'y', True))
])
def test_parked_slow_mover_adds_no_alert_to_a_swaying_blob(amplitude, period, axis, from_turn):
    # A person rocking in place moves like a slow walker for half a swing (0.25-0.4 m
    # amplitude, 5-6 s period), mostly across the beam where the Doppler cutoff cannot help.
    # The extra path may not alert beyond what the ordinary path does (along the beam, the
    # peak speed can pass the cutoff, so a baseline alert is possible).
    anchor = np.array((3.75, 0.7))
    direction = np.array((1.0, 0.0) if axis == 'x' else (0.0, 1.0))
    omega = 2 * math.pi / period
    # The blob appears at 2 s; from_turn starts its first swing at the end of the stroke.
    phase = math.pi / 2 - 2 * omega if from_turn else 0.0

    def alerts(parked_slow_mover):
        scene = Scene(48, STILL, pose_lag=POSE_LAG, velocity_window=0.2, quantized_doppler=True,
                      parked_slow_mover=parked_slow_mover)
        for k in range(40 * HZ):
            t = k / HZ
            sway = amplitude * math.sin(omega * t + phase)
            speed = amplitude * omega * math.cos(omega * t + phase)
            blob = ((anchor + direction * sway, direction * speed, 8, 20.0),) if t >= 2 else ()
            scene.step(*blob, clutter=SIDE_WALL)
        return len(scene.alerts)

    baseline = alerts(False)
    assert alerts(True) <= baseline


PARKED_WALLS = (*SIDE_WALL, (3.3, 1.65), (3.6, 1.65))
SLOW_PACE = np.array((-0.20, 0.0))
# A proof needs 3 s of motion after the slow-mover path has been armed for a second.
SLOW_PROOF_S = 3.9


class ParkedWalk:
    """A 0.2 m/s walker seen from a parked B2 whose clock and pose messages can be disturbed.

    The walker starts at `start` s and keeps walking when the radar clock jumps or frames drop.
    """

    def __init__(self, seed, start=2.0, walls=PARKED_WALLS):
        self.scene = Scene(seed, STILL, pose_lag=POSE_LAG, velocity_window=0.2,
                           quantized_doppler=True, parked_slow_mover=True)
        self.walls = walls
        self.slow = self.scene.det._parked_slow
        self.walked = -start
        self.shift = np.zeros(2)
        self.armed = []

    def position(self, walked):
        return np.array((4.25, 0.25)) + SLOW_PACE * walked + self.shift

    @property
    def now(self):
        return self.scene.frame / HZ

    @property
    def history_empty(self):
        return not (self.slow.frames or self.slow.trajectories or self.slow.quiet_cells)

    def advance(self, frames):
        for _ in range(frames):
            person = ((self.position(self.walked), SLOW_PACE, 8),) if self.walked >= 0 else ()
            self.scene.step(*person, clutter=self.walls)
            self.armed.append(self.slow.parked)
            self.walked += 1 / HZ

    def skip(self, seconds):
        """The radar delivers nothing for a while; the walker keeps walking."""
        self.scene.frame += round(seconds * HZ)
        self.walked += seconds

    def drop_pose(self, first, count, missing):
        """Report no antenna position or velocity in frames first .. first + count - 1."""
        update = self.scene.det.update

        def wrapped(points, t, sensor_xy, sensor_vel, **kwargs):
            if first <= self.scene.frame < first + count:
                if missing == 'sensor_xy':
                    return update(points, t, None, sensor_vel, **kwargs)
                if missing == 'sensor_vel':
                    return update(points, t, sensor_xy, None, **kwargs)
                return update(points, t, sensor_xy, **kwargs)   # position-only caller
            return update(points, t, sensor_xy, sensor_vel, **kwargs)

        self.scene.det.update = wrapped

    def assert_one_alert_on_the_walker(self, earliest):
        # The walker's clock runs ahead of the scene's by a constant since the last jump.
        [(t, _, xy)] = self.scene.alerts
        assert t >= earliest
        assert math.dist(xy, self.position(t + self.walked - self.now)) < 0.5


def test_slow_walker_alerts_after_a_bag_replay_restarts_the_clock():
    # Arrange: a replay that is 2.8 s into a walker's proof when the bag loops to its start.
    walk = ParkedWalk(60)
    walk.advance(48)
    assert walk.slow.trajectories and not walk.scene.alerts

    # Act: the stamps jump back 4.8 s, and the walker carries on.
    walk.scene.frame = 0
    walk.advance(1)

    # Assert: the history is dropped at once and the proof starts over once re-armed.
    assert not walk.armed[-1] and walk.history_empty
    walk.advance(79)
    walk.assert_one_alert_on_the_walker(SLOW_PROOF_S)


@pytest.mark.parametrize('shift', [(0.0, 0.0), (-0.35, 0.0)],
                         ids=['same-blob', 'blob-half-a-metre-on'])
def test_slow_walker_proof_starts_over_after_a_gap_between_clouds(shift):
    # Arrange: 2.8 s of walking, nearly the 3 s a proof needs, then no clouds for 0.6 s.
    walk = ParkedWalk(61)
    walk.advance(48)
    assert walk.slow.trajectories and not walk.scene.alerts
    resumed = walk.now + 0.6
    walk.skip(0.6)

    # Act: the walker (or a new blob 0.5 m from where the old trajectory ended) reappears.
    walk.shift = np.array(shift)
    walk.advance(1)

    # Assert: the old trajectory is not extended; the alert waits for a fresh proof.
    assert not walk.armed[-1] and walk.history_empty
    walk.advance(69)
    walk.assert_one_alert_on_the_walker(resumed + SLOW_PROOF_S)
    assert not any(walk.armed[48:58])   # frames 54-63: a second of valid frames to re-arm


@pytest.mark.parametrize('missing,earliest', [
    # Without a position the static filter is off, and so it is for a caller that omits the
    # velocity: the ordinary path alerts on the slow walker (and on walls) with no proof.
    pytest.param('sensor_xy', 0.0, id='no-position'),
    pytest.param('omitted_vel', 0.0, id='position-only-caller'),
    pytest.param('sensor_vel', 5.1 + SLOW_PROOF_S, id='velocity-not-yet-known'),
])
def test_slow_walker_alerts_after_pose_or_velocity_returns_for_a_second(missing, earliest):
    # Arrange: three frames (4.8-5.0 s) lose the antenna position or its velocity.
    walk = ParkedWalk(62, walls=())
    walk.drop_pose(48, 3, missing)
    walk.advance(48)
    assert walk.armed[-1] and walk.slow.trajectories

    # Act
    walk.advance(3)
    walk.advance(1)

    # Assert: it disarms with its history and re-arms after a second of valid frames.
    assert walk.armed[48:52] == [False] * 4 and walk.history_empty
    walk.advance(8)
    assert not any(walk.armed[52:60])
    walk.advance(70)
    assert all(walk.armed[64:])
    walk.assert_one_alert_on_the_walker(earliest)


class TurnStartScene(Scene):
    """Parked until `start`, then turning about the base with the antenna mounted ahead."""

    def __init__(self, seed, start, **kwargs):
        super().__init__(seed, STILL, **kwargs)
        self.start = start

    def radar_pose(self, t):
        turning = max(t - self.start, 0.0)
        yaw = self.yaw_rate * turning
        heading = np.array((math.cos(yaw), math.sin(yaw)))
        tangent = np.array((-heading[1], heading[0]))
        velocity = self.yaw_rate * self.mount_x * tangent if turning else np.zeros(2)
        return self.mount_x * heading, velocity


@pytest.mark.parametrize('start', [0.0, 3.0], ids=['turning-from-rest', 'turn-after-parking'])
@pytest.mark.parametrize('yaw_rate', [0.5, 1.0, 1.5])
def test_slow_path_stays_disarmed_while_b2_turns_in_place(yaw_rate, start):
    # Arrange: only walls around a base that rotates with the antenna 0.34 m ahead of the axis.
    scene = TurnStartScene(63, start, yaw_rate=yaw_rate, mount_x=0.34, pose_lag=POSE_LAG,
                           velocity_window=0.2, quantized_doppler=True, parked_slow_mover=True)
    walls = (*PARKED_WALLS, (-3.0, 2.0), (-2.5, -3.0), (0.5, 4.5), (-4.0, -0.5))
    slow = scene.det._parked_slow
    armed = []

    # Act
    for _ in range(90):
        scene.step(clutter=walls)
        armed.append(slow.parked)

    # Assert: the antenna sweeps 0.17-0.51 m/s, so the slow path never watches the smeared walls.
    first = round(start * HZ)
    assert start == 0.0 or armed[first - 1]   # parked before the turn
    assert not any(armed[first + 5:])
    assert not (slow.frames or slow.trajectories or slow.quiet_cells)
    assert not scene.alerts


def test_parked_slow_motion_buffers_stay_bounded_over_ten_minutes():
    # Arrange: walls, slow hot spots hopping about the room and a blob that jumps every 1.5 s:
    # ten minutes of the radar sitting still, with fresh cells and trajectories all along.
    scene = Scene(64, STILL, pose_lag=POSE_LAG, velocity_window=0.2, quantized_doppler=True,
                  parked_slow_mover=True)
    slow = scene.det._parked_slow
    rng = np.random.default_rng(64)
    corners = np.array(((2.0, -4.0), (6.0, 4.0)))
    peak = dict(frames=0, trajectories=0, quiet_cells=0, observations=0)
    blob_at = corners[0]

    # Act
    for k in range(600 * HZ):
        if k % 15 == 0:
            blob_at = rng.uniform(*corners)
        hot = tuple((rng.uniform(*corners), rng.uniform(-0.2, 0.2, 2), 2, 18.0)
                    for _ in range(2))
        scene.step(*hot, (blob_at, STILL, 8), clutter=PARKED_WALLS)
        peak['frames'] = max(peak['frames'], len(slow.frames))
        peak['trajectories'] = max(peak['trajectories'], len(slow.trajectories))
        peak['quiet_cells'] = max(peak['quiet_cells'], len(slow.quiet_cells))
        peak['observations'] = max([peak['observations'],
                                    *(len(tr.observations) for tr in slow.trajectories)])

    # Assert: the slow path watched all along, and what it keeps covers a few seconds only.
    assert slow.parked
    assert peak['frames'] <= 5
    assert peak['trajectories'] <= 10    # the walls before they are learned, plus the blobs
    assert peak['observations'] <= 17    # 4 s of 0.27 s snapshots
    assert peak['quiet_cells'] <= 120    # about 3 s of cells, not the 512 in the room
    assert not scene.alerts


def swinging_arm_returns(stance, t, count, *, reach=0.18, rate=1.0):
    # The torso is still; the arms swing in antiphase beside it, so the radar sees fast
    # approaching and receding limb returns at once (peak 1.1 m/s at the default reach).
    omega = 2 * math.pi * rate
    swing = reach * math.sin(omega * t)
    speed = reach * omega * math.cos(omega * t)
    return ((stance, STILL, 6),
            (stance + (swing, 0.12), (speed, 0.0), count, 19.0),
            (stance + (-swing, -0.12), (-speed, 0.0), count, 19.0))


@pytest.mark.parametrize('two_people', [False, True], ids=['walking-in-place', 'close-pair'])
def test_spatially_moving_limbs_in_narrow_doppler_bins_alert(two_people):
    scene = Scene(0, STILL, quantized_doppler=True)
    stance = np.array((3.75, 0.0))
    for k in range(24):
        # Returns from the fast parts of alternating strokes occupy just one bin
        # per sign. The slow return stroke is hidden, but the glints sweep in XY.
        offset = (k % 4 - 1.5) * 0.09
        torsos = ((stance + (0.0, -0.32), STILL, 6), (stance + (0.0, 0.32), STILL, 6)
                  ) if two_people else ((stance, STILL, 6),)
        scene.step(*torsos,
                   (stance + (offset, -0.08), STILL, 4, 22, 1.0),
                   (stance + (-offset, 0.08), STILL, 4, 22, -1.125 if two_people else -1.0))

    # Limbs overlap in range and bearing, so the pair may only produce a joint alert.
    assert any(t <= 2.0 and math.dist(stance, pos) < 0.35 for t, _, pos in scene.alerts)


def test_transverse_walker_alerts_without_doppler_unwrapping():
    scene = Scene(0, STILL, quantized_doppler=True, doppler_period=0.0)
    # The limb Doppler signs coexist and stay in the same bins, but the
    # walker's centroid translates sideways in the map.
    for k in range(24):
        pos = np.array((3.75, 0.45 * k / HZ))
        scene.step((pos, STILL, 6),
                   (pos + (0.0, -0.08), STILL, 4, 22, 1.0),
                   (pos + (0.0, 0.08), STILL, 4, 22, -1.0))

    scene.assert_people(pos)


def swaying_returns(stance, t, count, *, reach=0.15, rate=1.0):
    # The whole body rocks along the line of sight: no still torso, every return shares one
    # sign at a time.
    omega = 2 * math.pi * rate
    return ((stance + (reach * math.sin(omega * t), 0.0),
             (reach * omega * math.cos(omega * t), 0.0), count, 21.0),)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('count', [3, 4], ids=['24-points', '32-points'])
@pytest.mark.parametrize('rate,reach', [(1.0, 0.18), (0.6, 0.2)], ids=['brisk', 'gentle'])
def test_strong_person_swinging_both_arms_alerts(radar_velocity, count, rate, reach):
    # Arrange: a standing person whose antiphase arm swing gives many returns of both signs.
    scene = Scene(91, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    stance = np.array((3.75, 0.6))

    # Act: they never take a step.
    for k in range(40):
        scene.step(*swinging_arm_returns(stance, k / HZ, count, reach=reach, rate=rate),
                   clutter=SIDE_WALL)

    # Assert: one alert locates them within a few seconds.
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert t <= 3.0
    assert pos == pytest.approx(stance, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('rate,reach', [(0.7, 0.15), (1.0, 0.15)], ids=['slow-sway', 'fast-sway'])
def test_person_swaying_in_place_alerts(radar_velocity, rate, reach):
    # Arrange: a person shifting their weight back and forth without stepping.
    scene = Scene(92, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    stance = np.array((3.75, 0.6))

    # Act
    for k in range(40):
        scene.step(*swaying_returns(stance, k / HZ, 4, reach=reach, rate=rate),
                   clutter=SIDE_WALL)

    # Assert
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert t <= 3.0
    assert pos == pytest.approx(stance, abs=0.35)


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('arms', [False, True], ids=['one-hand', 'both-arms'])
def test_person_gesturing_beside_a_vent_alerts(radar_velocity, arms):
    # Arrange: a vent has run at its hub for 3 s when a person stops 0.3 m beside it.
    scene = Scene(93, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    hub, stance = np.array((3.75, 0.7)), np.array((3.75, 1.0))

    # Act: they gesture strongly, without ever stepping.
    for k in range(80):
        t = k / HZ
        person = ()
        if t >= 3.0:
            if arms:
                person = swinging_arm_returns(stance, t - 3.0, 3)
            else:
                omega = 2 * math.pi
                person = ((stance, STILL, 6),
                          (stance + (0.125 * math.sin(omega * (t - 3.0)), 0.10),
                           (0.125 * omega * math.cos(omega * (t - 3.0)), 0.0), 6, 19.0))
        scene.step(*ventilation_returns(hub, t, 2.5), *person, clutter=SIDE_WALL)

    # Assert: the person alerts within a few seconds. Their returns join the vent's track at
    # this distance, so the alert may sit between the two; the vent alone never alerts.
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert 3.0 <= t <= 6.5
    assert pos == pytest.approx(stance, abs=0.45)


def _walking_vent_person_scene(activity, distance, speed, yaw_rate, *, seed=93):
    """Run the same moving-antenna scene with or without the walking-rotor veto."""
    beside = activity in ('gesture-beside', 'stop-beside')
    turning_beside = bool(yaw_rate and beside)
    bearing = math.radians(44 if activity == 'edge' else 32 if turning_beside
                           else 20 if yaw_rate else 8)
    radial = np.array((math.cos(bearing), math.sin(bearing)))
    across = np.array((-radial[1], radial[0]))
    stance = distance * radial
    # In the turning cases with a running vent, separate the targets in range so an
    # angle-bin transition alone cannot change which target an alert is closest to.
    scene = Scene(seed, (speed, 0.0), yaw_rate=yaw_rate, pose_lag=POSE_LAG,
                  mount_x=0.2, direct_velocity=True, quantized_doppler=True,
                  azimuth_bin_deg=0.0 if turning_beside else 15.0)
    spacing = 0.50 if activity == 'gesture-beside' else 1.0
    toward_hub = -across
    if turning_beside:
        toward_hub = radial if activity == 'gesture-beside' else -radial
    hub = stance + spacing * toward_hub
    onset = (0.8 if turning_beside else 1.5) if beside else 0.0
    location_slack = 0.55 if beside else max(0.45, distance * (0.16 + yaw_rate * POSE_LAG))

    def human(t):
        if activity in ('march', 'edge'):
            # Dominant glints from the fast strokes of opposite feet/arms. Each sign can
            # stay in one bin while scattering points swap positions. The planar cloud
            # deliberately provides no separate elevation cue for the feet and arms.
            offset = 0.08 * (2 * ((2 * t) % 1) - 1)
            return ((stance, STILL, 6),
                    (stance + offset * radial + 0.10 * across, 1.05 * radial, 4, 19.0),
                    (stance - offset * radial - 0.10 * across, -1.05 * radial, 4, 19.0))
        if activity in ('arms', 'gesture-beside'):
            return swinging_arm_returns(stance, t + 0.12, 4)
        if activity == 'sway':
            return swaying_returns(stance, t + 0.12, 9)
        if activity == 'jacks':
            omega = 2 * math.pi * 0.9
            excursion = math.sin(omega * t)
            speed = math.cos(omega * t)
            # Limbs spread laterally while their swing and the torso's lean project onto
            # the radar ray. Vertical bouncing is not needed to separate this from a rotor.
            limbs = ((stance + side * (0.22 + 0.18 * excursion) * across
                      + sign * 0.15 * excursion * radial,
                      omega * speed * (side * 0.18 * across + sign * 0.15 * radial),
                      3, 19.0) for side in (-1, 1) for sign in (-1, 1))
            return ((stance + 0.10 * excursion * radial, 0.10 * omega * speed * radial, 6),
                    *limbs)
        if activity == 'stop-beside':
            remaining = max(1.35 - t, 0)
            return ((stance + 0.7 * remaining * radial,
                     -0.7 * radial if remaining else STILL, 8),)
        assert activity == 'opposite'
        # Bodies pass in opposite radial directions, closer than one azimuth bin.
        # A swinging limb can also have near-zero net radial speed as it swings back.
        people = []
        for sign in (-1, 1):
            pos = stance + sign * (0.22 * across + 0.58 * (t - 1.0) * radial)
            people.extend(((pos, sign * 0.58 * radial, 8),
                           (pos + sign * 0.08 * across, STILL, 3, 19.0)))
        return people

    person_alerts, matched_ids = {}, set()
    for k in range(50):
        t = k / HZ
        radar, _ = scene.radar_pose(t)
        x, y = stance - radar
        if abs(math.atan2(y, x) - yaw_rate * t) > math.radians(55):
            break
        background = ventilation_returns(hub, t, 2.75) if beside else ()
        person = human(t - onset) if t >= onset else ()
        scene.step(*background, *person, clutter=SIDE_WALL)
        if person:
            for stamp, identity, xy in reversed(scene.alerts):
                if stamp != t:
                    break
                closest, body = min((math.dist(xy, part[0]), index)
                                    for index, part in enumerate(person) if part[2] >= 6)
                if body in person_alerts or identity in matched_ids:
                    continue
                if closest < location_slack and (not beside or closest < math.dist(xy, hub)):
                    matched_ids.add(identity)
                    person_alerts[body] = stamp - onset
    return scene, list(person_alerts.values())


_WALKING_VENT_PEOPLE = [
    pytest.param('march', 1.5, 0.3, id='march-near'),
    pytest.param('march', 3.5, 0.5, id='march-middle'),
    pytest.param('march', 5.0, 1.0, id='march-far'),
    pytest.param('arms', 3.75, 0.5, id='both-arms'),
    pytest.param('sway', 3.75, 0.5, id='sway'),
    pytest.param('jacks', 4.25, 0.7, id='jumping-jacks'),
    pytest.param('gesture-beside', 4.5, 0.5, id='gesture-next-to-vent'),
    pytest.param('stop-beside', 4.5, 0.6, id='walk-stop-next-to-vent'),
    pytest.param('opposite', 4.5, 0.6, id='opposite-directions'),
    pytest.param('edge', 5.0, 0.55, id='long-range-fov-edge'),
]


@pytest.mark.parametrize('activity,distance,speed', _WALKING_VENT_PEOPLE)
@pytest.mark.parametrize('yaw_rate', [0.0, 0.5], ids=['straight', 'turning'])
def test_walking_vent_veto_preserves_person_alert(activity, distance, speed, yaw_rate):
    _, alerts = _walking_vent_person_scene(activity, distance, speed, yaw_rate)
    deadline = 1.2 if activity == 'edge' and not yaw_rate else 3.5
    assert len(alerts) == (2 if activity == 'opposite' else 1)
    assert max(alerts) <= deadline


@pytest.mark.parametrize('seed', [51539607645, (93, 2), (93, 22)],
                         ids=['seed-51539607645', 'seed-93.2', 'seed-93.22'])
def test_walking_vent_veto_preserves_person_alert_at_close_range_during_a_turn(seed):
    # The signed limb returns separate sideways even when their range hardly changes.
    scene, alerts = _walking_vent_person_scene('march', 1.5, 0.3, 0.5, seed=seed)
    assert len(scene.alerts) == len(alerts) == 1
    assert alerts[0] <= 1.2


@pytest.mark.parametrize('seed', [
    pytest.param((93, 2), id='seed-93.2'),
    pytest.param((93, 27), id='seed-93.27'),
    pytest.param((93, 17), id='seed-93.17'),
])
def test_walking_vent_veto_preserves_person_alert_beside_rotor_without_alerting_on_it(seed):
    scene, alerts = _walking_vent_person_scene('gesture-beside', 4.5, 0.5, 0.0, seed=seed)
    assert len(scene.alerts) == len(alerts) == 1
    assert alerts[0] <= 1.0


def test_compact_rotor_at_close_range_stays_quiet_during_a_turn():
    # The rotor crosses a 15-degree angle-bin edge as the antenna turns past it.
    yaw_rate = 0.5
    scene = Scene((93, 3), (0.3, 0.0), yaw_rate=yaw_rate, mount_x=0.34, pose_lag=POSE_LAG,
                  direct_velocity=True, quantized_doppler=True, azimuth_bin_deg=15.0)
    bearing = math.radians(20)
    hub = 1.5 * np.array((math.cos(bearing), math.sin(bearing)))
    for k in range(50):
        t = k / HZ
        radar, _ = scene.radar_pose(t)
        x, y = hub - radar
        if abs(math.atan2(y, x) - yaw_rate * t) > math.radians(55):
            break
        scene.step(*ventilation_returns(hub, t, 2.5), clutter=SIDE_WALL)
    assert not scene.alerts


def test_walking_rotor_veto_uses_recent_clouds_after_a_pose_gap():
    det = Detector(None, **field_params())
    hub, velocity = np.array((3.75, 0.0)), np.asarray(WALKING)
    points = np.repeat([[3.75, 0.0, 1.0, 25.0, -velocity[0]]], 12, axis=0)
    points[:4, 4] += 1.0
    points[4:8, 4] -= 1.0

    # No clouds reach the detector during the pose gap. The stale foreground
    # cloud must not disable the veto once the new clouds independently show
    # the two bands and housing.
    for stamp in (0.0, 0.6, 0.7, 0.8):
        det.update(points, stamp, stamp * velocity, velocity)
    candidate = Track(None, hub, 0.6)
    assert det._walking_oscillator(candidate, 0.8 * velocity)


def _unresolved_person_scene():
    # An extreme planar observation: the only visible glints from a person match the
    # compact rotor and its housing exactly. There is no separate extent or velocity cue.
    scene = Scene(86, WALKING, pose_lag=POSE_LAG, quantized_doppler=True)
    stance = np.array((3.75, 0.7))
    for k in range(50):
        scene.step(*ventilation_returns(stance, k / HZ, 3), clutter=SIDE_WALL)
    return scene, [t for t, _, xy in scene.alerts if math.dist(xy, stance) < 0.45]


@pytest.mark.parametrize('veto', [
    pytest.param(True, id='veto-on', marks=pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason='The planar ranges, bearings and Dopplers match a compact rotor exactly')),
    pytest.param(False, id='veto-off'),
])
def test_unresolved_symmetric_person_looks_like_a_rotor(veto):
    with pytest.MonkeyPatch.context() as patch:
        if not veto:
            patch.setattr(Detector, '_walking_oscillator', lambda *args: False)
        _, alerts = _unresolved_person_scene()
    assert alerts


def test_person_can_start_walking_beside_a_running_vent():
    scene = Scene(86, WALKING, pose_lag=POSE_LAG, azimuth_bin_deg=15.0, quantized_doppler=True)
    hub, stance = np.array((3.75, 0.7)), np.array((3.75, 1.01))
    velocity = np.array((-0.35, 0.0))

    # The B2 has already passed through several confirmation windows on the vent alone
    # when the person becomes visible. They stand still briefly, then walk toward the B2.
    for k in range(48):
        t = k / HZ
        pos = stance + max(t - 3.0, 0.0) * velocity
        person = () if t < 2.5 else ((pos, velocity if t >= 3.0 else STILL, 7),)
        scene.step(*ventilation_returns(hub, t, 2.5), *person, clutter=SIDE_WALL)

    [(t, _, pos)] = scene.alerts
    assert 3.0 <= t <= 4.0
    assert math.dist(pos, stance + (t - 3.0) * velocity) < 0.3


@pytest.mark.parametrize('seed', [0, 3, 8])
def test_person_walking_through_a_walking_vent_alerts_without_waiting_for_another_window(seed):
    # Arrange: a vent has run for a second when a person starts walking toward the B2 through its
    # place. Their merged cluster is vetoed with the vent's hits, but the person's own returns
    # are in it and must start a track at once.
    scene = Scene(seed, WALKING, pose_lag=POSE_LAG, direct_velocity=True, quantized_doppler=True,
                  azimuth_bin_deg=15.0)
    hub, velocity = np.array((3.75, 0.6)), np.array((-0.68, 0.0))

    def person_at(t):
        return hub + velocity * (t - 2.45)

    # Act
    for k in range(25):
        t = k / HZ
        person = () if t < 1.0 else ((person_at(t), velocity, 8),)
        scene.step(*ventilation_returns(hub, t, 3), *person, clutter=SIDE_WALL)

    # Assert: one alert on the person, within the five hits of the first frames they appear in.
    [(t, _, pos)] = scene.alerts
    assert t <= 1.5 + 1e-9
    assert math.dist(pos, person_at(t)) < 0.5


class _StartingScene(Scene):
    """The B2 stands still until 6 s, then accelerates to walking pace in half a second."""

    def radar_pose(self, t):
        u = max(t - 6.0, 0.0)
        ramp = min(u, 0.55)
        return (np.array((ramp * ramp * 0.65 + 0.715 * (u - ramp), 0.0)),
                np.array((1.3 * ramp, 0.0)))


@pytest.mark.parametrize('seed', [0, 3, 7, (0, 2), (0, 6), (0, 17)])
def test_held_person_stays_put_when_a_vent_runs_beside_them_as_the_b2_starts_walking(seed):
    # Arrange: a person walks up and stops beside the hub of a vent that is not yet running; the
    # radar's static filter hides them and the tracker holds their place.
    scene = _StartingScene(seed, WALKING, pose_lag=POSE_LAG, quantized_doppler=True,
                           direct_velocity=True, azimuth_bin_deg=15.0)
    hub = np.array((3.75, 0.6))
    stance = hub + (0.0, 0.32)
    errors = []

    # Act: the vent comes on as the B2 starts to move, and runs while it walks past.
    for k in range(90):
        t = k / HZ
        walking = np.array((-1.3, 0.0)) if t < 1.2 else np.array((-0.27, 0.0))
        pos = stance + (max(0.0, 1.2 - t) * 1.3 + max(0.0, 1.9 - max(t, 1.2)) * 0.27, 0.0)
        person = ((pos, walking if t < 1.9 else STILL, 8),)
        vent = ventilation_returns(hub, t, 3) if t >= 6.0 else ()
        scene.step(*vent, *person, clutter=SIDE_WALL)
        if t >= 6.0:
            errors.append([(tr.id, tr.life, math.dist(tr.pos, pos))
                           for tr in scene.det.confirmed_tracks()])

    # Assert: the same held identity marks the person throughout, and nobody else alerted.
    assert len(scene.alerts) == 1
    assert all(len(frame) == 1 for frame in errors)
    assert {(tid, life) for frame in errors for tid, life, _ in frame} == {('P1', 'static')}
    assert max(error for frame in errors for _, _, error in frame) < 0.2


def _held_person_scene(seed):
    """A person stops beside a vent hub and is held there; the B2 starts walking at 6 s."""
    scene = _StartingScene(seed, WALKING, pose_lag=POSE_LAG, quantized_doppler=True,
                           direct_velocity=True, azimuth_bin_deg=15.0)
    hub = np.array((3.75, 0.6))
    stance = hub + (0.0, 0.32)

    def person_at(t):
        approach = max(0.0, 1.2 - t) * 1.3 + max(0.0, 2.0 - max(t, 1.2)) * 0.5
        walking = np.array((-1.3, 0.0)) if t < 1.2 else np.array((-0.5, 0.0))
        return stance + (approach, 0.0), walking if t < 2.0 else np.zeros(2)

    def vent_at(t):
        return ventilation_returns(hub, t, 3) if t >= 6.0 else ()

    return scene, stance, person_at, vent_at


@pytest.mark.parametrize('seed', [0, 3, 7])
def test_held_person_keeps_their_id_when_wall_sidelobes_appear_across_the_room(seed):
    # Arrange: a held person, and a wall 3.7 m away whose weak Doppler sidelobes pass the
    # radar's ground filter only once the B2 walks.
    scene, stance, person_at, vent_at = _held_person_scene(seed)
    frames = []

    # Act
    for k in range(90):
        t = k / HZ
        pos, velocity = person_at(t)
        scene.step(*vent_at(t), (pos, velocity, 8), clutter=SIDE_WALL, clutter_tag=0.0)
        if t >= 6.0:
            frames.append([(tr.id, math.dist(tr.pos, stance))
                           for tr in scene.det.confirmed_tracks()])

    # Assert: the person's ID stays on them, the wall never wears it, and whatever alerts for
    # the wall is a separate ID at the wall.
    assert all(any(tid == 'P1' and error < 1.0 for tid, error in frame) for frame in frames)
    assert all(error < 1.0 for frame in frames for tid, error in frame if tid == 'P1')
    assert scene.alerts[0][1] == 'P1'
    assert all(tid != 'P1' and min(math.dist(xy, wall) for wall in SIDE_WALL) < 1.0
               for _, tid, xy in scene.alerts[1:])


@pytest.mark.parametrize('direction', [(0.0, 1.0), (0.0, -1.0)], ids=['north', 'south'])
@pytest.mark.parametrize('seed', [0, 3, 7])
def test_held_person_who_walks_away_unseen_keeps_their_id_3m_away(seed, direction):
    # Arrange: a held person leaves while something hides them, and is seen walking again
    # 3 m from the hold while the B2 is walking.
    scene, stance, person_at, _ = _held_person_scene(seed)
    speed, leaves = 1.4, 6.5
    returns = leaves + 3.0 / speed
    walk = speed * np.array(direction)

    # Act
    for k in range(int((returns + 2.5) * HZ)):
        t = k / HZ
        pos, velocity = person_at(t)
        if t >= leaves:
            pos, velocity = stance + walk * (t - leaves), walk
        hidden = leaves + 0.1 < t < returns
        scene.step(*(() if hidden else ((pos, velocity, 8),)), clutter=SIDE_WALL)
        if k == int(leaves * HZ) - 1:
            held = [tr.life for tr in scene.det.confirmed_tracks()]

    # Assert: they were held when they left, the same ID follows them, and nobody else alerted.
    assert held == ['static']
    assert [tid for _, tid, _ in scene.alerts] == ['P1']
    [tr] = scene.det.confirmed_tracks()
    assert (tr.id, tr.life) == ('P1', 'moving')
    assert math.dist(tr.pos, pos) < 1.5


def _wall_sidelobe(scene, center, jumps, t):
    """Leak four Doppler bins from a fixed wall range, optionally hopping one angle bin."""
    radar, velocity = scene.radar_pose(t)
    ray = np.asarray(center) - radar
    radius = math.hypot(*ray)
    pos = center
    if jumps:
        bin_rad = math.radians(scene.azimuth_bin_deg)
        index = math.floor(math.atan2(ray[1], ray[0]) / bin_rad) + scene.frame % 2
        bearing = index * bin_rad
        pos = radar + radius * np.array((math.cos(bearing), math.sin(bearing)))
    return pos, STILL, 11, 22.0, 0.50 - (ray @ velocity) / radius


@pytest.mark.parametrize('seed', [0, 7], ids=['seed-0', 'seed-7'])
@pytest.mark.parametrize('radar_velocity', [(0.5, 0.0), STILL], ids=['walking', 'parked'])
@pytest.mark.parametrize('jumps', [False, True], ids=['static', 'alternating-bins'])
@pytest.mark.parametrize('on_path', [True, False], ids=['on-path', 'elsewhere'])
def test_lost_walker_does_not_lend_their_id_to_a_wall(seed, radar_velocity, jumps, on_path):
    # Expire the original track within the occlusion so this exercises reacquisition,
    # not Kalman association. The wall arrives before the person's return to view.
    scene = Scene(seed, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True,
                  direct_velocity=True, azimuth_bin_deg=15.0, lost_after=1.5)
    origin = np.array((3.0, 0.15))
    walk = np.array((2.75 / 3.0, 0.0))
    wall = origin + (0.20, -scene.rng.uniform(1.7, 3.2))
    for k in range(53):
        t = k / HZ
        pos, vel = origin + (t - 1.5) * walk, walk
        if t >= 4.5 and not on_path:
            vel = np.array((0.95, 0.60))
            pos = origin + (0.85, 2.40) + (t - 4.5) * vel
        if k == 35:
            [lost] = [tr for tr, _ in scene.det.lost if tr.id == 'P1']
            assert lost.life == 'moving'
        if k < 16 or k >= 45:
            scene.step((pos, vel, 12))
        elif k >= 35:
            scene.step(_wall_sidelobe(scene, wall, jumps, t))
            assert all(tr.id != 'P1' for tr in scene.det.confirmed_tracks())
        else:
            scene.step()
    [returning] = [tr for tr in scene.det.confirmed_tracks() if math.dist(tr.pos, pos) < 1.0]
    if on_path:
        assert returning.id == 'P1'
    else:
        assert returning.id != 'P1'
    assert any(tid != 'P1' and math.dist(xy, wall) < 1.0 for _, tid, xy in scene.alerts)


@pytest.mark.parametrize('seed', [0], ids=['seed-0'])
@pytest.mark.parametrize('radar_velocity', [(0.5, 0.0), STILL], ids=['walking', 'parked'])
@pytest.mark.parametrize('gap', [1, 2, 3], ids=['1-second', '2-seconds', '3-seconds'])
def test_walker_retains_id_when_reappearing_along_their_heading(seed, radar_velocity, gap):
    scene = Scene(seed, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True,
                  direct_velocity=True, azimuth_bin_deg=15.0, lost_after=1.5)
    walk = np.array((1.0, 0.0))
    for k in range(15 + (gap * HZ) + 6):
        t = k / HZ
        pos = (1.4 + t, 0.12)
        scene.step(*(((pos, walk, 12),) if k <= 15 or k >= 15 + gap * HZ else ()))
    [tr] = scene.det.confirmed_tracks()
    assert [tid for _, tid, _ in scene.alerts] == [tr.id]
    assert math.dist(tr.pos, pos) < 0.65 and (scene.frame - 1) / HZ - tr.last < 0.2


@pytest.mark.parametrize('seed', [0, 7], ids=['seed-0', 'seed-7'])
@pytest.mark.parametrize('jumps', [False, True], ids=['static', 'alternating-bins'])
def test_held_id_stays_at_the_hold_when_a_wall_sidelobe_appears(seed, jumps):
    scene, stance, person_at, _ = _held_person_scene(seed)
    radar, _ = scene.radar_pose(7.0)
    radius = scene.rng.uniform(2.0, 5.0)
    bearing = math.radians(-38.0)
    wall = radar + radius * np.array((math.cos(bearing), math.sin(bearing)))
    for k in range(88):
        t = k / HZ
        if k < 70:
            pos, velocity = person_at(t)
            scene.step((pos, velocity, 8))
        else:
            scene.step(_wall_sidelobe(scene, wall, jumps, t))
            [person] = [tr for tr in scene.det.confirmed_tracks() if tr.id == 'P1']
            assert person.life == 'static'
            assert math.dist(person.pos, stance) < 1.0
    assert any(tid != 'P1' and math.dist(xy, wall) < 1.1 for _, tid, xy in scene.alerts)


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('spacing', [0.18, 0.35, 0.55, 0.8])
def test_two_walking_vents_side_by_side_stay_quiet(spacing, seed):
    # Arrange: two identical vents, so close that their returns can share a cluster, run 3.75 m
    # ahead while the B2 walks toward them. A track can hop between them or settle between them.
    scene = Scene(seed, WALKING, quantized_doppler=True)
    hub = np.array((3.75, 0.0))
    left, right = hub + (0.0, -spacing / 2), hub + (0.0, spacing / 2)

    # Act
    for k in range(50):
        t = k / HZ
        scene.step(*ventilation_returns(left, t, 3), *ventilation_returns(right, t, 3))

    # Assert: neither is a person, wherever the cluster centroid falls between them.
    assert not scene.alerts


def test_person_walking_between_two_walking_vents_alerts():
    # Arrange: the vents bracket the person's path; the cluster they share with the person
    # must not be read as two rotors.
    scene = Scene(0, WALKING, quantized_doppler=True)
    hub, velocity = np.array((3.75, 0.0)), np.array((-0.6, 0.0))

    # Act
    for k in range(40):
        t = k / HZ
        person = () if t < 1.0 else ((hub + velocity * (t - 2.0), velocity, 8),)
        scene.step(*ventilation_returns(hub + (0.0, -0.4), t, 3),
                   *ventilation_returns(hub + (0.0, 0.4), t, 3), *person)

    # Assert
    [(t, _, pos)] = scene.alerts
    assert 1.0 < t <= 2.5
    assert abs(pos[1]) < 0.3


@pytest.mark.parametrize('radar_velocity', [STILL, WALKING], ids=['parked', 'walking'])
@pytest.mark.parametrize('count', [4, 6], ids=['16-points', '24-points'])
def test_strong_person_gesturing_one_hand_alerts(radar_velocity, count):
    # Arrange: a still torso and a hand sweeping 25 cm each second with many returns, so the
    # clusters of both Doppler signs can seed tracks without the weak-cluster gesture rule.
    scene = Scene(94, radar_velocity, pose_lag=POSE_LAG, quantized_doppler=True)
    stance = np.array((3.75, 0.6))
    omega = 2 * math.pi

    # Act: the hand alternates direction; it never moves both ways at once.
    for k in range(40):
        t = k / HZ
        scene.step((stance, STILL, 6),
                   (stance + (0.125 * math.sin(omega * t), 0.10),
                    (0.125 * omega * math.cos(omega * t), 0.0), count, 19.0),
                   clutter=SIDE_WALL)

    # Assert
    assert len(scene.alerts) == 1
    [(t, _, pos)] = scene.alerts
    assert t <= 3.0
    assert pos == pytest.approx(stance, abs=0.35)


@pytest.mark.parametrize('start,radial_speed,points', [(6.05, -0.62, 6), (5.4, -1.0, 5)],
                         ids=['empty-walk-like', 'turning-passerby'])
def test_distant_approaching_walker_alerts_after_the_b2_turns(start, radial_speed, points):
    class TurningScene(Scene):
        def radar_pose(self, t):
            yaw = 0.6 * min(t - 1.0, 0.0)
            omega = 0.6 if t < 1.0 else 0.0
            return (0.34 * np.array((math.cos(yaw), math.sin(yaw))),
                    0.34 * omega * np.array((-math.sin(yaw), math.cos(yaw))))

    scene = TurningScene(180, STILL, quantized_doppler=True)
    ray = np.array((math.cos(math.pi / 5), math.sin(math.pi / 5)))
    origin = np.array((0.34, 0.0)) + start * ray
    velocity = radial_speed * ray
    walls = ((4.4, 1.0), (5.1, 2.0))
    for _ in range(HZ):
        scene.step(clutter=walls)
    for k in range(14):
        person = origin + velocity * k / HZ
        scene.step((person, velocity, points, 17.0), clutter=walls)

    scene.assert_people(person)
    [(alert_t, _, alert_pos)] = scene.alerts
    assert 1.0 <= alert_t < 2.0
    truth_at_alert = origin + velocity * (alert_t - 1.0)
    assert math.dist(alert_pos, truth_at_alert) < 0.35


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='An isolated approaching reflection can alert before its direct walker is visible',
)
def test_direct_walker_alerts_without_the_earlier_opposite_doppler_mirror():
    scene = Scene(179, STILL, quantized_doppler=True)
    start, velocity = np.array((0.25, 0.12)), np.array((0.70, 0.0))
    for k in range(30):
        person = start + k / HZ * velocity
        # A transverse reflector at x=3.06 m reverses the echo's radial motion.
        mirror = (6.12 - person[0], person[1])
        views = [(mirror, -velocity, 6, 17.0)] if k < 20 else []
        if k >= 15:
            views.append((person, velocity, 10))
        scene.step(*views)

    direct = [(t, pos) for t, _, pos in scene.alerts
              if math.dist(pos, start + t * velocity) < 0.35]
    assert len(direct) == 1
    assert len(scene.alerts) == 1


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='A sparse side echo keeps the original ID too fresh for the direct return to reuse',
)
def test_returning_walkers_direct_path_keeps_id_after_a_sparse_side_echo():
    scene = Scene(177, (-0.20, 0.0), quantized_doppler=True)
    start, outward = np.array((3.0, 0.20)), np.array((0.80, 0.0))
    for k in range(14):
        person = start + k / HZ * outward
        scene.step((person, outward, 12))
    (original_id,) = scene.assert_people(person)
    for _ in range(6):
        scene.step()

    turn = person + 0.60 * outward
    for k in range(17):
        person = turn - k / HZ * outward
        # The weaker image is visible before the direct turn-back path clears the occluder.
        mirror = person - (0.15, 1.35)
        views = [(mirror, -outward, 2, 17.0)]
        if k >= 5:
            views.append((person, -outward, 12))
        scene.step(*views)

    direct = [tr for tr in scene.det.confirmed_tracks() if math.dist(tr.pos, person) < 0.35]
    assert [tr.id for tr in direct] == [original_id]
    assert len(scene.alerts) == 1


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Overlapping windows can confirm stale far-clutter returns with one Doppler sign',
)
def test_far_learned_wall_does_not_confirm_without_a_fresh_return():
    scene = Scene(178, (0.25, 0.0), quantized_doppler=True)
    wall = (5.625, -0.125)
    for _ in range(6):
        scene.step(clutter=(wall,))

    # A short burst of spurious Doppler at one map position, then no fresh foreground.
    for points in (6, 5, 10):
        scene.step((wall, STILL, points, 17.0, -0.875))
    for _ in range(3):
        scene.step()

    assert not scene.alerts
