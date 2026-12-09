#!/usr/bin/env python3
"""Compare radar motion compensation on a straight drive and turn in MuJoCo."""
import argparse
import math
from pathlib import Path

import numpy as np

from replay_room import room_mask
from rigsa_alpha.detection import Detector
from rigsa_alpha.mujoco_world import RADAR_HZ, World

WALL_X = 6.0
MOUNT_X = 0.35
BASE_Z = 0.60
MOUNT_Z = 0.25


def radar_pose(t):
    """Follow +X for 3 s, then turn left at constant speed and turn rate."""
    speed, rate = 0.7, math.pi / 12
    yaw = max(0., t - 3.) * rate
    if t < 3.:
        x, y, omega = speed * t, 0., 0.
    else:
        radius = speed / rate
        x = speed * 3. + radius * math.sin(yaw)
        y = radius * (1. - math.cos(yaw))
        omega = rate
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    base = np.array([x, y, BASE_Z])
    mount = rot @ [MOUNT_X, 0., MOUNT_Z]
    origin = base + mount
    vel = np.array([speed * c - omega * mount[1], speed * s + omega * mount[0], 0.])
    return base, yaw, origin, rot, vel


def correct(points, origin, rot, vel):
    offsets = points[:, :3] @ rot.T
    aligned = points.copy()
    aligned[:, :3] = offsets + origin
    ranges = np.linalg.norm(offsets, axis=1)
    correction = np.divide(offsets @ vel, ranges, out=np.zeros_like(ranges), where=ranges > 0)
    aligned[:, 4] += correction
    return aligned


def experiment(path, crossing):
    world = World([(WALL_X, -5., WALL_X, 5.)], (), int(crossing), seed=17)
    # Same detector and same returns in both cases; only pose and Doppler differ.
    detectors = [Detector(room_mask(), doppler_k=.5) for _ in range(2)]
    false_alerts, matched = [0, 0], [0, 0]
    wall_errors, wall_speeds = [[], []], [[], []]
    stamps = np.arange(int(6 * RADAR_HZ)) / RADAR_HZ
    radar_positions, rotations, velocities, people = [], [], [], []
    raw_frames, aligned_frames, counts = [], [], []
    for t in stamps:
        base, yaw, origin, rot, vel = radar_pose(t)
        person = np.array([4.7, -1.6 + .75 * t]) if crossing else None
        world.set_robot(base, (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)), {})
        if crossing:
            world.set_people([(*person, math.pi / 2)], [[0., .75, 0.]])
        world.forward()
        raw = world.radar_scan(origin, rot, vel)
        aligned = correct(raw, origin, rot, vel)
        radar_positions.append(origin)
        rotations.append(rot)
        velocities.append(vel)
        people.append(person if crossing else (np.nan, np.nan))
        raw_frames.append(raw)
        aligned_frames.append(aligned)
        counts.append(len(raw))
        # Evaluation only: select wall candidates by known wall proximity in the world frame.
        wall = (np.abs(aligned[:, 0] - (WALL_X - .05)) < .20) & (aligned[:, 2] > .25)
        unaligned = raw.copy()
        unaligned[:, 0] += MOUNT_X
        unaligned[:, 2] += BASE_Z + MOUNT_Z
        for i, frame in enumerate((unaligned, aligned)):
            wall_errors[i].extend(abs(frame[wall, 0] - (WALL_X - .05)))
            wall_speeds[i].extend(abs(frame[wall, 4]))
            sensor = origin[:2] if i else (MOUNT_X, 0.)
            alerts = detectors[i].update(frame, t, sensor_xy=sensor)
            if crossing and not i:
                person_frame = (person - origin[:2]) @ rot[:2, :2] + sensor
            else:
                person_frame = person

            def near_person(track):
                return crossing and np.linalg.norm(track.pos - person_frame) < .75

            false_alerts[i] += sum(not near_person(track) for track in alerts)
            if crossing:
                matched[i] += any(track.last == t and near_person(track)
                                  for track in detectors[i].confirmed_tracks())
    np.savez_compressed(path, stamp_s=stamps, radar_xyz_m=radar_positions,
                        radar_to_world_rotation=rotations, radar_velocity_world_mps=velocities,
                        person_xy_m=people, frame_offsets=np.r_[0, np.cumsum(counts)],
                        raw_radar_points=np.concatenate(raw_frames),
                        aligned_points=np.concatenate(aligned_frames))
    print(f'{path.name}: {len(stamps)} moving frames, {sum(counts)} radar points')
    for label, errors, speeds, false, hits in zip(
            ('  off', '  on '), wall_errors, wall_speeds, false_alerts, matched):
        track = f'; person matched in {hits}/{len(stamps)} frames' if crossing else ''
        print(f'{label}: median wall-candidate error {np.median(errors):.3f} m; '
              f'median |radial speed| {np.median(speeds):.3f} m/s; false alerts {false}{track}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='output directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    experiment(args.out / 'empty.npz', crossing=False)
    experiment(args.out / 'crossing.npz', crossing=True)


if __name__ == '__main__':
    main()
