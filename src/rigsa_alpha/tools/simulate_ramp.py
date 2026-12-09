#!/usr/bin/env python3
"""Score radar alignment and obstacle coverage on level, uphill, and downhill routes."""
import argparse
import csv
import math
from itertools import groupby
from pathlib import Path

import mujoco
import numpy as np

from simulate_motion import BASE_Z, MOUNT_X, MOUNT_Z
from rigsa_alpha.mujoco_world import RADAR_HZ, World
from rigsa_alpha.obstacle_grid import CELL_M, ObstacleGrid

LANDING_X, LANDING_Z = 3.5, 1.1
RAMP_START = -1.5
WALL_X = 6.
OBSTACLE_X, OBSTACLE_Y, OBSTACLE_H = 4.5, -.8, .30
SPEED = .5
FRAMES = 50
ROUTES = (('level', 0), ('uphill', 12), ('downhill', -12))
PITCHES = (5, 0, -5, -10, -15, -20)
SEEDS = range(17, 25)


def ground(x, slope):
    return LANDING_Z + (np.clip(x, RAMP_START, LANDING_X) - LANDING_X) * slope


def scene(angle, seed):
    slope = math.tan(angle)
    # Use MuJoCo box geometry for the ramp, landing and obstacle. The ramp and landing
    # use the existing floor reflectivity; the raised block uses furniture reflectivity.
    start = np.array([RAMP_START, 0., ground(RAMP_START, slope)])
    end = np.array([LANDING_X, 0., LANDING_Z])
    normal = np.array([-math.sin(angle), 0., math.cos(angle)])
    q = np.array([math.cos(angle / 2), 0., -math.sin(angle / 2), 0.])
    boxes = (
        ((start + end) / 2 - .12 * normal, (np.linalg.norm(end - start) / 2, 3., .12), q),
        ((5., 0., LANDING_Z - .12), (1.5, 3., .12), (1., 0., 0., 0.)),
        ((OBSTACLE_X, OBSTACLE_Y, LANDING_Z + OBSTACLE_H / 2),
         (.25, .30, OBSTACLE_H / 2), (1., 0., 0., 0.)),
    )
    geoms = []
    for name, (pos, size, quat) in zip(('floor_ramp', 'floor_landing', 'furniture_low'), boxes):
        attrs = ' '.join('{}="{}"'.format(key, ' '.join(map(str, values)))
                         for key, values in (('pos', pos), ('size', size), ('quat', quat)))
        geoms.append(f'<geom name=\"{name}\" type=\"box\" {attrs}/>')
    world = World([(WALL_X, -3., WALL_X, 3.)], (), 0, seed=seed, extra_geoms=geoms)
    world.forward()
    hit = np.empty(1, dtype=np.int32)
    for x in (0., 2.):
        distance = mujoco.mj_ray(world.model, world.data, np.array([x, 0., 4.]),
                                 np.array([0., 0., -1.]), world.geomgroup, 1, -1, hit)
        if hit[0] != world.model.geom('floor_ramp').id or not math.isclose(
                4. - distance, ground(x, slope), abs_tol=1e-6):
            raise RuntimeError(f'MuJoCo ramp surface differs from reference at x={x}')
    return world, slope, q


def obstacle_area(x, y):
    return (np.abs(x - OBSTACLE_X) <= .45) & (np.abs(y - OBSTACLE_Y) <= .50)


def run(out, name, degrees, mount_pitch=0, seed=17):
    world, slope, quat = scene(math.radians(degrees), seed)
    body_rot = np.empty((3, 3))
    mujoco.mju_quat2Mat(body_rot.ravel(), quat)
    mount = body_rot @ [MOUNT_X, 0., MOUNT_Z]
    c, s = math.cos(math.radians(mount_pitch)), math.sin(math.radians(mount_pitch))
    rot = body_rot @ [[c, 0., -s], [0., 1., 0.], [s, 0., c]]
    wall_id = world.model.geom('wall0').id
    low_id = world.model.geom('furniture_low').id
    floor_id = world.model.geom('floor_ramp').id
    velocity = np.array([SPEED, 0., SPEED * slope])
    grid, ground_grid = ObstacleGrid(), ObstacleGrid()
    wall_before, wall_after = [], []
    rows = []
    for i in range(FRAMES):
        x = i * SPEED / RADAR_HZ
        base = np.array([x, 0., ground(x, slope) + BASE_Z])
        origin = base + mount
        world.set_robot(base, quat, {})
        world.forward()
        cloud, ids = world.radar_scan(origin, rot, velocity, with_ids=True)
        raw = cloud[:, :3]
        points = raw @ rot.T + origin
        # Retain exact translation, omit body rotation for the comparison.
        unrotated = raw + origin
        wall = ids == wall_id
        wall_before.extend(np.abs(unrotated[wall, 0] - (WALL_X - .05)))
        wall_after.extend(np.abs(points[wall, 0] - (WALL_X - .05)))
        relative = points.copy()
        relative[:, 2] -= ground(points[:, 0], slope)
        low = ids == low_id
        terrain = ids == floor_id
        stamp = round((1 + i / RADAR_HZ) * 1e9)
        grid.add(points, stamp)
        ground_grid.add(relative, stamp)
        fixed, oracle = grid.occupied(stamp), ground_grid.occupied(stamp)
        rows.append((i / RADAR_HZ, int(wall.sum()), int(low.sum()), int(terrain.sum()),
                     *terrain_cells(fixed, oracle), *low_cells(fixed, oracle)))
    wall_error = (np.median(wall_before), np.median(wall_after)) if wall_after else (None, None)
    with (out / f'{name}.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('time_s', 'wall_returns', 'low_obstacle_returns', 'ramp_returns',
                         'fixed_z_terrain_cells', 'ground_z_terrain_cells',
                         'fixed_z_low_cells', 'ground_z_low_cells'))
        writer.writerows(rows)
    return (sum(r[1] > 0 for r in rows), sum(r[2] > 0 for r in rows),
            *wall_error,
            max(r[4] for r in rows), max(r[5] for r in rows),
            sum(r[6] > 0 for r in rows), sum(r[7] > 0 for r in rows),
            max((sum(1 for _ in frames) for hit, frames in
                 groupby((r[2] > 0 for r in rows)) if not hit), default=0) / RADAR_HZ)


def terrain_cells(*grids):
    return (sum(0.5 < (x + .5) * CELL_M < LANDING_X - .4 and abs((y + .5) * CELL_M) < 2.6
                for x, y in cells) for cells in grids)


def low_cells(*grids):
    return (sum(obstacle_area((x + .5) * CELL_M, (y + .5) * CELL_M)
                for x, y in cells) for cells in grids)


def sweep(out):
    with (out / 'mount_sweep.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('mount_deg', 'route', 'seed', 'wall_frames', 'low_frames',
                         'wall_error_raw_m', 'wall_error_aligned_m', 'peak_map_z_terrain_cells',
                         'peak_ground_z_terrain_cells', 'map_z_low_frames', 'ground_z_low_frames',
                         'max_low_gap_s'))
        for pitch in PITCHES:
            for name, angle in ROUTES:
                results = [run(out, f'{name}_pitch{pitch:+d}_seed{seed}', angle, pitch, seed)
                           for seed in SEEDS]
                writer.writerows((pitch, name, seed, *row) for seed, row in zip(SEEDS, results))
                wall, low, _, aligned, terrain, _, _, _, gap = zip(*results)
                aligned = [v for v in aligned if v is not None]
                error = f'{np.median(aligned):.3f} m' if aligned else 'n/a'
                print(f'{pitch:+3d}° {name:8s} low {sum(low):3d}/{FRAMES * len(results)}; '
                      f'wall {sum(wall):3d}/{FRAMES * len(results)}; '
                      f'longest low gap {max(gap):.1f} s; '
                      f'wall error {error}; peak terrain cells {max(terrain)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--mount-sweep', action='store_true', help='sweep mount pitch and seeds')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mount_sweep:
        sweep(args.out)
        return
    for name, angle in ROUTES:
        wall, low, before, after, fixed, oracle, fixed_low, oracle_low, _ = run(
            args.out, name, angle)
        error = 'n/a' if before is None else f'{before:.3f} → {after:.3f} m'
        print(f'{name} ({angle:+d}°): wall {wall}/{FRAMES} frames; low obstacle {low}/{FRAMES}; '
              f'wall median error {error}')
        print(f'  Peak occupied terrain cells {fixed} → {oracle}; '
              f'low region occupied in {fixed_low} → {oracle_low}/{FRAMES} frames '
              '(map height → exact ground-relative height)')


if __name__ == '__main__':
    main()
