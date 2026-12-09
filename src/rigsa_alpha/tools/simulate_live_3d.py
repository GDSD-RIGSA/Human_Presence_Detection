#!/usr/bin/env python3
"""Headless MuJoCo acceptance check through the real-B2 ROS and Qt preview path."""
import argparse
import math
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from python_qt_binding.QtWidgets import QApplication
from sensor_msgs.msg import PointCloud2
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster, TransformListener

from simulate_motion import WALL_X, correct, radar_pose
from replay_room import room_mask
from rigsa_alpha.common import make_cloud, make_tf
from rigsa_alpha.detection import Detector
from rigsa_alpha.event_store import EventStore
from rigsa_alpha.mujoco_world import World
from rigsa_alpha.operator_panel import OperatorPanel
from rigsa_alpha.scenario import SIM_PERSON_SNR_DB

MOUNT = np.array([.35, 0., .25])
PERSON = (4.4, .75, 0.)
OUTAGE = (30, 50)
BASE_NS = 100_000_000_000
STEP_NS = 100_000_000


def pose(t):
    base, yaw, *_ = radar_pose(t)
    pitch = math.radians(16) * math.sin(t * math.pi / 2)
    roll = math.radians(9) * math.sin(t * math.pi / 3)
    base[2] += .12 * math.sin(t * math.pi / 4)
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, np.array([yaw, pitch, roll]), 'ZYX')
    rot = np.empty((3, 3))
    mujoco.mju_quat2Mat(rot.ravel(), q)
    return base, q, base + rot @ MOUNT, rot


def samples(person):
    world = World([(WALL_X, -5., WALL_X, 5.)], [(3.2, -1.6, .5, .5)], int(person), seed=17)
    if person:
        world.set_people([PERSON], [[0., 0., 0.]])
    for tick in range(75):
        t = tick / 10
        base, q, origin, rot = pose(t)
        velocity = (pose(t + .001)[2] - origin) / .001
        world.set_robot(base, q, {})
        world.forward()
        cloud = world.radar_scan(origin, rot, velocity)
        yield base, q, origin, cloud, correct(cloud, origin, rot, velocity)


def ros_stamp(ns):
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def run(app, out, scenario, scene, person, delay, missing):
    import time

    node = rclpy.create_node('rigsa_3d_panel', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', value=True)])
    playback = rclpy.create_node('rigsa_3d_playback')
    clock = node.get_clock()
    clock.set_ros_time_override(rclpy.time.Time(nanoseconds=BASE_NS))
    store = EventStore('host=127.0.0.1 port=1 connect_timeout=1', ':memory:', create=False)
    panel = OperatorPanel(node, store, 'simulation', real_b2=True)
    listener = TransformListener(panel.tf_buffer, node)
    static_tf = StaticTransformBroadcaster(playback)
    dynamic_tf = TransformBroadcaster(playback)
    pub = playback.create_publisher(PointCloud2, '/radar/live_points', 10)
    detector = Detector(room_mask(), snr_db=SIM_PERSON_SNR_DB)  # No wall geometry.
    static_tf.sendTransform(make_tf(ros_stamp(BASE_NS), 'base_link', 'radar_link', MOUNT))
    panel.show()
    queued = deque()
    errors, wall_counts, consumed = [], [], set()
    false_alerts = person_frames = 0
    saw_stale = recovered = False
    captured = []
    playback.create_subscription(PointCloud2, '/radar/points', captured.append, 10)

    def pump(until):
        while time.monotonic() < until:
            app.processEvents()
            rclpy.spin_once(node, timeout_sec=0)
            rclpy.spin_once(playback, timeout_sec=0)
            time.sleep(.001)

    try:
        pump(time.monotonic() + .5)
        for tick in range(len(scene) + delay):
            stamp = BASE_NS + tick * STEP_NS
            clock.set_ros_time_override(rclpy.time.Time(nanoseconds=stamp))
            if tick < len(scene):
                base, quat, _, raw, _ = scene[tick]
                pub.publish(make_cloud(raw, ros_stamp(stamp)))
                if not missing or not OUTAGE[0] <= tick < OUTAGE[1]:
                    transform = make_tf(ros_stamp(stamp), 'map', 'base_link', base,
                                        quat[[1, 2, 3, 0]])
                    queued.append((tick + delay, transform))
            while queued and queued[0][0] <= tick:
                dynamic_tf.sendTransform(queued.popleft()[1])
            pump(time.monotonic() + .035)
            panel.refresh_live_view()
            panel.refresh_obstacles(stamp)
            if tick == 6 and missing:
                panel.scan_button.click()
                assert panel.capture_start, 'could not start capture before the pose outage'
            if missing and 40 <= tick < 50:
                saw_stale = True
                assert panel.route_plot.robot is None and not len(panel.route_plot.returns)
                assert not panel.scan_button.isEnabled() and not panel.capture_start
                assert 'waiting for fresh radar and pose' in panel.obstacle_status.text()
            used = panel.obstacle_grid.last_stamp
            if not used or not len(panel.route_plot.returns) or used in consumed:
                continue
            ix = (used - BASE_NS) // STEP_NS
            if missing and ix >= OUTAGE[1]:
                recovered = True
            consumed.add(used)
            _, _, origin, _, expected = scene[ix]
            error = np.linalg.norm(panel.route_plot.returns - expected[:, :2], axis=1)
            errors.append(float(error.max()))
            assert not missing or not OUTAGE[0] <= ix < OUTAGE[1], ix
            wall_counts.append(int(np.count_nonzero(np.abs(expected[:, 0] - (WALL_X - .05)) < .2)))
            alerts = detector.update(expected, ix / 10, sensor_xy=origin[:2])
            false_alerts += sum(not person or np.linalg.norm(tr.pos - PERSON[:2]) > .75
                                for tr in alerts)
            person_frames += person and any(tr.last == ix / 10 and
                                            np.linalg.norm(tr.pos - PERSON[:2]) <= .75
                                            for tr in detector.confirmed_tracks())
        assert len(consumed) >= len(scene) - (25 if missing else 5), (scenario, len(consumed))
        assert max(errors) < .001, (scenario, max(errors))
        assert sum(wall_counts) > 0 and panel.route_plot.obstacles
        assert not false_alerts, (scenario, false_alerts)
        if person:
            assert person_frames >= (34 if missing else 54), (scenario, person_frames)
        if missing:
            assert saw_stale and recovered
            assert captured
            assert not any(m.header.stamp.sec * 10**9 + m.header.stamp.nanosec >=
                           BASE_NS + (OUTAGE[0] + 5) * STEP_NS for m in captured)
        assert panel.grab().save(str(out / f'{scenario}.png'))
        print(f'{scenario}: {len(consumed)} aligned frames; max XY projection error '
              f'{max(errors)*1000:.3f} mm vs exact TF; {sum(wall_counts)} wall-near returns; '
              f'person matched {person_frames}/{len(consumed)}; false alerts {false_alerts}')
        if missing:
            print('  Pose outage: stale status shown, capture stopped, preview recovered')
    finally:
        panel.close()
        listener.unregister()
        store.close()
        node.destroy_node()
        playback.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    app = QApplication([])
    try:
        empty, occupied = list(samples(False)), list(samples(True))
        run(app, args.out, 'empty_clean', empty, False, 0, False)
        run(app, args.out, 'person_clean', occupied, True, 0, False)
        run(app, args.out, 'person_delayed', occupied, True, 2, False)
        run(app, args.out, 'person_pose_outage', occupied, True, 0, True)
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
