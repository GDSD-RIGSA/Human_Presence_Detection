"""Live person paths for the operator map (no ROS or Qt needed)."""
import pytest

from rigsa_alpha.track_paths import (FADE_S, MIN_STEP_M, STORE_KEEP_S, STORE_MAX_POINTS,
                                     PathRecorder, TrackPaths)

STALE_S = 3.0


def walk(paths, track, xs, t0, event=1, dt=0.1):
    for k, x in enumerate(xs):
        paths.update([(x, 0.0, track, event, 'new', 2.0)], t0 + k * dt)
    return t0 + (len(xs) - 1) * dt


def test_path_follows_the_person_and_skips_jitter_but_keeps_the_head_current():
    # Arrange
    paths = TrackPaths()
    # Act: 1 m walk in 0.25 m steps, then a 3 cm wobble in place
    t = walk(paths, 'P1', [0.0, 0.25, 0.5, 0.75, 1.0, 1.03], 0.0)
    # Assert: the wobble is not a new path point, but the path ends where the person is now
    [(track, event, state, distance, path, age)] = paths.snapshot(t, STALE_S)
    assert (track, event, distance, age) == ('P1', 1, 2.0, 0.0)
    assert [x for x, _ in path] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.03])
    assert MIN_STEP_M > 0.03


def test_slow_walk_in_small_steps_still_builds_the_whole_path():
    # Arrange: 0.4 m/s at 10 Hz is 4 cm per /tracks message, under MIN_STEP_M
    paths = TrackPaths()
    # Act
    t = walk(paths, 'P1', [0.04 * k for k in range(31)], 0.0)
    # Assert: about one point per MIN_STEP_M over the 1.2 m walked, ending at the person
    [row] = paths.snapshot(t, STALE_S)
    xs = [x for x, _ in row[4]]
    assert len(xs) >= 1.2 / MIN_STEP_M - 2
    assert (xs[0], xs[-1]) == pytest.approx((0.0, 1.2))


def test_lost_person_fades_then_disappears():
    # Arrange: P1 walks, then only P2 is reported
    paths = TrackPaths()
    t = walk(paths, 'P1', [0.0, 0.5, 1.0], 0.0)
    paths.update([(5.0, 5.0, 'P2', 2, 'new', 7.0)], t + 1.0)
    # Act
    soon = {row[0]: row for row in paths.snapshot(t + 1.0, STALE_S)}
    later = {row[0] for row in paths.snapshot(t + FADE_S + 0.5, STALE_S)}
    # Assert: P1 still drawn with its path but marked lost; gone after FADE_S
    assert soon['P1'][5] == pytest.approx(1.0) and len(soon['P1'][4]) == 3
    assert soon['P2'][5] == 0.0
    assert 'P1' not in later


@pytest.mark.parametrize('xs, dt, broken', [
    ([0.0, 0.5, 0.6, 5.0, 5.1], 0.1, True),      # 4.4 m between two reports
    ([0.0, 0.5, 1.0, 1.5, 2.0], 0.1, False),     # 5 m/s but every report only 0.5 m apart
    ([0.0, 1.0, 2.0, 3.0, 4.0], 0.2, True),      # 1 m steps at 0.2 s: 5 m/s, a jump
    ([0.0, 1.0, 2.0, 3.0, 4.0], 0.5, False),     # 1 m steps at 0.5 s: 2 m/s walking
    ([0.0, 0.6, 1.2, 3.0], 1.0, True),           # 1.8 m in a second: farther than 1.5 m
])
def test_path_breaks_where_the_track_jumps_instead_of_drawing_a_straight_line(xs, dt, broken):
    # Arrange / Act
    paths = TrackPaths()
    t = walk(paths, 'P1', xs, 0.0, dt=dt)
    # Assert: a None in the path separates the walks before and after the jump
    [row] = paths.snapshot(t, STALE_S)
    assert (None in row[4]) is broken
    if broken:
        i = row[4].index(None)
        assert row[4][i - 1] is not None and row[4][i + 1] is not None
        assert abs(row[4][i + 1][0] - row[4][i - 1][0]) > 0.5


def test_returning_id_continues_the_path_when_it_could_have_walked_there():
    # Arrange
    paths = TrackPaths()
    t = walk(paths, 'P1', [0.0, 0.5], 0.0)
    # Act: the same ID is reported again 2 s later, a little further on
    t = walk(paths, 'P1', [1.5, 2.0], t + 2.0)
    # Assert
    [row] = paths.snapshot(t, STALE_S)
    assert [x for x, _ in row[4]] == pytest.approx([0.0, 0.5, 1.5, 2.0])


def test_an_old_id_reused_after_the_fade_time_starts_a_new_path():
    # Arrange
    paths = TrackPaths()
    t = walk(paths, 'P1', [0.0, 0.5], 0.0)
    # Act: detector restarted, P1 is someone else far away
    t = walk(paths, 'P1', [9.0], t + FADE_S + 1.0)
    # Assert
    [row] = paths.snapshot(t, STALE_S)
    assert [x for x, _ in row[4]] == pytest.approx([9.0])


def test_stale_track_messages_mark_every_person_lost():
    # Arrange
    paths = TrackPaths()
    t = walk(paths, 'P1', [0.0, 0.5], 0.0)
    # Act: no /tracks for longer than STALE_S, but less than FADE_S
    [row] = paths.snapshot(t + STALE_S + 0.5, STALE_S)
    # Assert: kept as a fading path, not drawn as a live person
    assert row[5] > 0


# ------------------------------------------------------------- PathRecorder (stored paths)

def record(recorder, xs, t0, event=1, dt=0.1, y=0.0):
    for k, x in enumerate(xs):
        recorder.update([(event, x, y)], t0 + k * dt)
    return t0 + (len(xs) - 1) * dt


def test_recorded_path_is_decimated_and_ends_at_the_latest_report():
    # Arrange: a person is alerted at x=0 and walks 2 m at 1 m/s, reported at 10 Hz
    rec = PathRecorder()
    rec.begin(1, 0.0, 0.0, 100.0)
    # Act
    t = record(rec, [0.1 * k for k in range(1, 21)], 100.0)
    # Assert: about one point per 0.2 m instead of one per report, and the last report is kept
    points = rec.take_dirty()[1]
    assert 8 <= len(points) <= 12
    assert (points[0][:2], points[-1][:2]) == ((0.0, 0.0), pytest.approx((2.0, 0.0)))
    assert points[-1][2] == pytest.approx(t)


def test_standing_still_adds_no_points_but_the_end_time_moves_on():
    # Arrange
    rec = PathRecorder()
    rec.begin(1, 1.0, 0.0, 100.0)
    # Act: 30 s of jitter under 5 cm
    record(rec, [1.0 + 0.01 * (k % 3) for k in range(300)], 100.0)
    # Assert: the path is the start plus the final report, which says when the person was last seen
    points = rec.take_dirty()[1]
    assert len(points) == 2 and points[-1][2] == pytest.approx(129.9)


def test_the_recorded_path_breaks_where_the_track_jumped():
    # Arrange
    rec = PathRecorder()
    rec.begin(1, 0.0, 0.0, 100.0)
    # Act: 0.1 s later the ID is 4 m away (another person took the track)
    rec.update([(1, 4.0, 0.0)], 100.1)
    rec.update([(1, 4.3, 0.0)], 100.2)
    # Assert
    points = rec.take_dirty()[1]
    assert points[1] is None and [p[:2] for p in points if p] == [(0.0, 0.0), (4.0, 0.0),
                                                                  (4.3, 0.0)]


def test_only_alerted_people_are_recorded_and_only_changed_paths_are_taken():
    # Arrange
    rec = PathRecorder()
    rec.begin(1, 0.0, 0.0, 100.0)
    # Act
    rec.update([(1, 0.5, 0.0), (2, 3.0, 3.0)], 100.5)
    first = rec.take_dirty()
    again = rec.take_dirty()
    # Assert: the stranger has no path; nothing is rewritten until the person is reported again
    assert list(first) == [1] and again == {}
    rec.update([(1, 0.9, 0.0)], 101.0)
    assert list(rec.take_dirty()) == [1]


def test_recorded_path_keeps_the_newest_points_beyond_the_cap_and_forgets_old_people():
    # Arrange
    rec = PathRecorder()
    rec.begin(1, 0.0, 0.0, 0.0)
    # Act: far more 1 m steps than the cap
    record(rec, [float(k) for k in range(1, STORE_MAX_POINTS + 50)], 1.0, dt=1.0)
    points = rec.take_dirty()[1]
    # Assert
    assert len(points) == STORE_MAX_POINTS
    assert points[-1][0] == STORE_MAX_POINTS + 49
    # Act: much later someone else is reported
    rec.begin(2, 0.0, 0.0, STORE_KEEP_S + 10_000.0)
    rec.prune()
    # Assert: person 1 is forgotten, and a late report of them starts nothing new
    rec.update([(1, 1.0, 1.0)], STORE_KEEP_S + 10_001.0)
    assert list(rec.take_dirty()) == [2]
