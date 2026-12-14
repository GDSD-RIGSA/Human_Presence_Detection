"""B2 motion states for the operator map: classification, hysteresis, texts."""
import math

import pytest
from rigsa_alpha.motion_state import (HINT_MOVING, HINT_PARKED, HINT_STANDING, HINT_UNKNOWN,
                                      MOVING, PARKED, PIVOTING, ROTATING, UNKNOWN, MotionReading,
                                      MotionTracker, describe, direction_name)

HZ = 20
STEP_NS = 1_000_000_000 // HZ


def drive(tracker, seconds, vx=0.0, vy=0.0, yaw_rate=0.0, start=0):
    """Feed velocity samples for the given seconds; returns (last reading, end stamp)."""
    stamp = start
    reading = None
    for _ in range(round(seconds * HZ)):
        stamp += STEP_NS
        tracker.on_velocity(stamp, vx, vy, yaw_rate)
        reading = tracker.update(stamp)
    return reading, stamp


def parked_tracker():
    tracker = MotionTracker()
    reading, stamp = drive(tracker, 2.0)
    assert reading.state == PARKED
    return tracker, stamp


@pytest.mark.parametrize('vx, yaw_rate, state', [
    (0.0, 0.0, PARKED),
    (0.4, 0.0, MOVING),
    (-0.4, 0.0, MOVING),
    (0.0, 0.5, ROTATING),
    (0.05, -0.5, ROTATING),   # turning on the spot, a little drift
    (0.4, 0.5, PIVOTING),
    (0.4, -0.3, PIVOTING),
])
def test_each_state_from_the_velocity_feed(vx, yaw_rate, state):
    tracker = MotionTracker()
    reading, _ = drive(tracker, 2.5, vx=vx, yaw_rate=yaw_rate)
    assert reading.state == state


def test_parked_needs_a_full_second_below_the_thresholds():
    tracker = MotionTracker()
    reading, stamp = drive(tracker, 2.0, vx=0.5)
    assert reading.state == MOVING
    reading, stamp = drive(tracker, 0.9, start=stamp)
    assert reading.state == MOVING and reading.stopping
    # a blip above 0.05 m/s restarts the second
    reading, stamp = drive(tracker, 0.5, vx=0.2, start=stamp)
    reading, stamp = drive(tracker, 0.8, start=stamp)
    assert reading.state != PARKED
    reading, stamp = drive(tracker, 1.5, start=stamp)
    assert reading.state == PARKED and not reading.stopping


def test_a_fresh_start_is_unknown_until_it_has_been_still_for_a_second():
    tracker = MotionTracker()
    reading, stamp = drive(tracker, 0.5)
    assert reading.state == UNKNOWN and reading.source == 'velocity'
    reading, _ = drive(tracker, 1.0, start=stamp)
    assert reading.state == PARKED


def test_parked_ignores_noise_between_the_thresholds():
    tracker, stamp = parked_tracker()
    # 0.07 m/s and 0.07 rad/s are above the parked thresholds but below the moving ones
    reading, stamp = drive(tracker, 3.0, vx=0.07, yaw_rate=0.07, start=stamp)
    assert reading.state == PARKED
    reading, stamp = drive(tracker, 2.0, vx=0.15, start=stamp)
    assert reading.state == MOVING


def test_moving_holds_through_a_slowdown_and_does_not_flicker():
    tracker = MotionTracker()
    states = []
    stamp = 0
    for speed in [0.5] * 40 + [0.09, 0.11] * 20 + [0.08] * 20:
        reading, stamp = drive(tracker, 0.05, vx=speed, start=stamp)
        states.append(reading.state)
    assert set(states[-60:]) == {MOVING}


def test_rotation_becomes_a_pivot_when_the_b2_starts_walking_and_back():
    tracker = MotionTracker()
    reading, stamp = drive(tracker, 2.0, yaw_rate=0.6)
    assert reading.state == ROTATING
    reading, stamp = drive(tracker, 1.5, vx=0.3, yaw_rate=0.6, start=stamp)
    assert reading.state == PIVOTING
    reading, stamp = drive(tracker, 1.5, yaw_rate=0.6, start=stamp)
    assert reading.state == ROTATING
    reading, stamp = drive(tracker, 1.5, vx=0.3, start=stamp)
    assert reading.state == MOVING


def test_a_brief_change_between_moving_states_does_not_show():
    # gait wobble while walking slowly must not flicker the label
    tracker = MotionTracker()
    reading, stamp = drive(tracker, 2.0, vx=0.3)
    assert reading.state == MOVING
    for _ in range(4):
        reading, stamp = drive(tracker, 0.1, vx=0.3, yaw_rate=0.5, start=stamp)
        assert reading.state == MOVING
        reading, stamp = drive(tracker, 1.0, vx=0.3, start=stamp)
        assert reading.state == MOVING
    reading, stamp = drive(tracker, 1.0, vx=0.3, yaw_rate=0.5, start=stamp)
    assert reading.state == PIVOTING


def test_a_drifting_yaw_rate_while_walking_is_not_a_pivot():
    tracker = MotionTracker()
    reading, _ = drive(tracker, 3.0, vx=0.8, yaw_rate=0.04)
    assert reading.state == MOVING


def test_stale_velocity_is_unknown_and_restarts_the_parked_dwell():
    tracker, stamp = parked_tracker()
    assert tracker.update(stamp + 700_000_000).state == UNKNOWN
    reading, stamp = drive(tracker, 0.6, start=stamp + 700_000_000)
    assert reading.state == UNKNOWN
    reading, _ = drive(tracker, 1.0, start=stamp)
    assert reading.state == PARKED


def test_a_fresh_sample_after_a_feed_gap_restarts_the_parked_dwell():
    tracker, stamp = parked_tracker()
    # Refresh the UI only after the new velocity has already arrived.
    stamp += 900_000_000
    tracker.on_velocity(stamp, 0.0, 0.0, 0.0)
    assert tracker.update(stamp).state == UNKNOWN
    reading, _ = drive(tracker, 1.0, start=stamp)
    assert reading.state == PARKED


def test_a_stop_breaks_the_switch_dwell_between_moving_states():
    tracker = MotionTracker()
    _, stamp = drive(tracker, 1.0, vx=0.11)
    _, stamp = drive(tracker, 0.20, start=stamp)
    # Start to rotate, stop briefly, then resume. Neither rotation before
    # the stop nor the pause itself should count towards the switch.
    _, stamp = drive(tracker, 0.35, yaw_rate=0.15, start=stamp)
    reading, stamp = drive(tracker, 0.30, start=stamp)
    assert reading.state == MOVING and reading.stopping
    reading, stamp = drive(tracker, 0.35, yaw_rate=0.15, start=stamp)
    assert reading.state == MOVING
    reading, _ = drive(tracker, 0.65, yaw_rate=0.15, start=stamp)
    assert reading.state == ROTATING


def test_no_data_is_unknown_without_a_source():
    reading = MotionTracker().update(5_000_000_000)
    assert reading == MotionReading(UNKNOWN)


def test_speed_and_turn_rate_are_smoothed_not_raw():
    tracker = MotionTracker()
    _, stamp = drive(tracker, 1.0, vx=1.0)
    tracker.on_velocity(stamp + STEP_NS, 0.0, 0.0, 0.0)
    reading = tracker.update(stamp + STEP_NS)
    assert 0.8 < reading.speed < 1.0


def feed_odometry(tracker, seconds, vx=0.0, yaw_rate=0.0, start=0, pose=(0.0, 0.0, 0.0), hz=20):
    x, y, yaw = pose
    stamp = start
    reading = None
    for _ in range(round(seconds * hz)):
        stamp += 1_000_000_000 // hz
        dt = 1 / hz
        x += vx * math.cos(yaw) * dt
        y += vx * math.sin(yaw) * dt
        yaw = math.remainder(yaw + yaw_rate * dt, math.tau)
        tracker.on_pose(stamp, x, y, yaw)
        reading = tracker.update(stamp)
    return reading, stamp, (x, y, yaw)


@pytest.mark.parametrize('vx, yaw_rate, state', [
    (0.0, 0.0, PARKED), (0.4, 0.0, MOVING), (0.0, 0.5, ROTATING), (0.4, 0.5, PIVOTING)])
def test_odometry_differentiation_gives_the_same_states(vx, yaw_rate, state):
    tracker = MotionTracker()
    reading, _, _ = feed_odometry(tracker, 3.0, vx=vx, yaw_rate=yaw_rate)
    assert reading.state == state
    assert reading.source == 'odometry'
    assert reading.speed == pytest.approx(vx, abs=0.03)
    assert reading.yaw_rate == pytest.approx(yaw_rate, abs=0.03)


def test_odometry_yaw_rate_survives_the_angle_wrapping_through_pi():
    tracker = MotionTracker()
    reading, _, _ = feed_odometry(tracker, 4.0, yaw_rate=0.8, pose=(0, 0, 3.0))
    assert reading.state == ROTATING
    assert reading.yaw_rate == pytest.approx(0.8, abs=0.05)


def test_velocity_feed_wins_over_odometry_and_odometry_takes_over_when_it_stops():
    tracker = MotionTracker()
    _, stamp = drive(tracker, 1.0, vx=0.5)
    # odometry that says "parked" is ignored while the velocity feed is fresh
    for i in range(10):
        tracker.on_pose(stamp + i * STEP_NS, 1.0, 1.0, 0.0)
    assert tracker.source == 'velocity'
    reading, stamp, _ = feed_odometry(tracker, 3.0, vx=0.4, start=stamp, pose=(0.0, 0.0, 0.0))
    assert reading.source == 'odometry'
    assert reading.state == MOVING


def test_losing_pose_invalidates_odometry_but_a_late_velocity_cannot_replace_it():
    tracker = MotionTracker()
    reading, stamp, _ = feed_odometry(tracker, 1.0, vx=0.7)
    assert reading.state == MOVING and reading.source == 'odometry'
    tracker.on_velocity(stamp - STEP_NS, 0.0, 0.0, 1.0)
    assert tracker.update(stamp).source == 'odometry'
    tracker.on_pose_lost()
    assert tracker.update(stamp + STEP_NS).state == UNKNOWN


def test_pose_history_stays_bounded():
    tracker = MotionTracker()
    feed_odometry(tracker, 60.0, vx=0.3, hz=100)
    assert len(tracker.poses) <= 61


# ------------------------------------------------------------------------------ texts

def reading(state, vx=0.0, vy=0.0, yaw_rate=0.0, **kw):
    return MotionReading(state, math.hypot(vx, vy), yaw_rate, vx, vy, **kw)


@pytest.mark.parametrize('forward, left, name', [
    (1, 0, 'forward'), (1, 1, 'forward-left'), (0, 1, 'left'), (-1, 1, 'backward-left'),
    (-1, 0, 'backward'), (-1, -1, 'backward-right'), (0, -1, 'right'), (1, -1, 'forward-right')])
def test_direction_names_are_relative_to_the_b2(forward, left, name):
    assert direction_name(math.atan2(left, forward)) == name


def test_direction_uses_the_b2_heading_in_the_map_frame():
    # facing +y (90 degrees) and moving along +y is forward; along -x is to the left
    ahead = describe(reading(MOVING, vy=0.5), math.pi / 2, False)
    assert ahead.direction_text == 'forward'
    left = describe(reading(MOVING, vx=-0.5), math.pi / 2, False)
    assert left.direction_text == 'left'
    back = describe(reading(MOVING, vy=-0.5), math.pi / 2, False)
    assert back.direction_text == 'backward'


def test_texts_per_state():
    parked = describe(reading(PARKED), 0.0, False)
    assert (parked.title, parked.direction_text, parked.hint) == ('PARKED', 'stationary',
                                                                  HINT_PARKED)
    assert describe(reading(PARKED), 0.0, True).hint == HINT_STANDING
    moving = describe(reading(MOVING, vx=0.62), 0.0, True)
    assert (moving.title, moving.speed_text, moving.direction_text, moving.hint) == (
        'MOVING', '0.62 m/s · 0 °/s', 'forward', HINT_MOVING)
    rotating = describe(reading(ROTATING, yaw_rate=math.radians(30)), 0.0, True)
    assert (rotating.title, rotating.speed_text, rotating.direction_text, rotating.hint) == (
        'ROTATING', '0.00 m/s · 30 °/s left', 'turning left', HINT_MOVING)
    pivoting = describe(reading(PIVOTING, vx=0.3, vy=0.3, yaw_rate=-math.radians(20)),
                        math.pi / 4, False)
    assert (pivoting.title, pivoting.direction_text, pivoting.hint) == (
        'PIVOTING', 'forward · turning right', HINT_MOVING)
    assert pivoting.speed_text == '0.42 m/s · 20 °/s right'


def test_unknown_and_unpositioned_texts():
    nothing = describe(MotionReading(UNKNOWN), None, True)
    assert (nothing.title, nothing.hint, nothing.speed_text) == (
        'Motion unknown', HINT_UNKNOWN, '')
    assert nothing.color == '#8a96a3'
    settling = describe(MotionReading(UNKNOWN, 0.0, 0.0, 0.0, 0.0, source='velocity'), 0.0, False)
    assert settling.title == 'Motion unknown' and settling.hint == ''
    no_pose = describe(reading(MOVING, vx=0.5), None, False)
    assert no_pose.direction_text == 'direction unknown' and no_pose.heading is None


def test_held_pivot_label_does_not_invent_a_turn_or_direction():
    straight = describe(reading(PIVOTING, vx=0.4), 0.0, False)
    assert straight.direction_text == 'forward'
    turning = describe(reading(PIVOTING, yaw_rate=0.4), 0.0, False)
    assert turning.direction_text == 'turning left' and turning.heading is None


def test_a_stopping_b2_is_not_given_a_direction():
    stopping = describe(reading(MOVING, vx=0.02, stopping=True), 0.0, False)
    assert stopping.direction_text == 'stopping' and stopping.heading is None
    assert stopping.hint == HINT_MOVING
