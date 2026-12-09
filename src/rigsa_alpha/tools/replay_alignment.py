#!/usr/bin/env python3
"""Compare stationary radar takes before and after applying measured planar poses."""
import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from replay_room import read_bag

COLORS = ('#0072b2', '#d55e00', '#009e73', '#cc79a7', '#6b5b95', '#967100')


def load_poses(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = csv.DictReader(file)
        poses = {}
        for row in rows:
            name = row['take'].strip()
            if not name or Path(name).name != name or name in ('.', '..') or name in poses:
                raise ValueError(f'Invalid or duplicate take name: {name!r}')
            pose = tuple(float(row[k]) for k in ('radar_x_m', 'radar_y_m', 'yaw_deg'))
            if not all(map(math.isfinite, pose)):
                raise ValueError(f'{name}: pose must contain finite values')
            poses[name] = pose
    if len(poses) < 2:
        raise ValueError('Provide at least two takes; the first is the comparison reference')
    return poses


def transform(xy, pose):
    x, y, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return xy @ np.array([[c, s], [-s, c]]) + [x, y]


def recurring(frames, cell_size, fraction):
    """Mean return position per cell, counting at most one hit per frame."""
    cells = {}
    for xy in frames:
        ids, inverse = np.unique(np.floor(xy / cell_size).astype(int), axis=0,
                                 return_inverse=True)
        populations = np.bincount(inverse)
        cx = np.bincount(inverse, weights=xy[:, 0]) / populations
        cy = np.bincount(inverse, weights=xy[:, 1]) / populations
        for key, x, y in zip(map(tuple, ids), cx, cy):
            record = cells.setdefault(key, [0, 0., 0.])
            record[0] += 1
            record[1] += x
            record[2] += y
    return np.array([(x / n, y / n) for n, x, y in cells.values()
                     if n >= fraction * len(frames)]).reshape(-1, 2)


def nearest_median(reference, sample):
    if not len(reference) or not len(sample):
        return None
    # Symmetric proximity, not a feature correspondence or absolute position error.
    squared = ((reference[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2)
    return float(np.median(np.sqrt(np.r_[squared.min(axis=0), squared.min(axis=1)])))


def render(raw, aligned, poses, target):
    data = [*raw, *aligned, np.array(list(poses.values()))[:, :2], np.zeros((1, 2))]
    if target is not None:
        data.append(np.array([target]))
    all_xy = np.vstack(data)
    lo, hi = all_xy.min(axis=0) - 0.4, all_xy.max(axis=0) + 0.4
    scale = min(405 / (hi[0] - lo[0]), 295 / (hi[1] - lo[1]))
    tick = max(1, math.ceil(max(hi - lo) / 8))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="460" '
             'viewBox="0 0 960 460">',
             '<rect width="960" height="460" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#263238">']

    def text(x, y, value):
        parts.append(f'<text x="{x}" y="{y}">{escape(value)}</text>')

    views = ((45, 'Raw: each take in its own radar frame', raw, False),
             (520, 'Aligned: takes in a shared floor frame', aligned, True))
    for left, title, clouds, corrected in views:
        text(left, 29, title)
        text(left, 377, 'Forward +X →   ·   Left +Y ↑   ·   metres')

        def pixel(x, y):
            return left + (x - lo[0]) * scale, 198 - (y - (lo[1] + hi[1]) / 2) * scale

        def line(x1, y1, x2, y2, color):
            parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
                         f'y2="{y2:.2f}" stroke="{color}"/>')

        for x in range(math.ceil(lo[0] / tick) * tick, math.floor(hi[0]) + 1, tick):
            a, b = pixel(x, lo[1])
            line(a, b, *pixel(x, hi[1]), '#ddd')
            text(round(a), round(b + 15), str(x))
        for y in range(math.ceil(lo[1] / tick) * tick, math.floor(hi[1]) + 1, tick):
            a, b = pixel(lo[0], y)
            line(a, b, *pixel(hi[0], y), '#ddd')
            text(left - 24, round(b), str(y))
        for i, ((x, y, yaw), points) in enumerate(zip(poses.values(), clouds)):
            color = COLORS[i % len(COLORS)]
            for px, py in points:
                a, b = pixel(px, py)
                parts.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" '
                             f'fill="{color}" fill-opacity="0.55"/>')
            if corrected:
                a, b = pixel(x, y)
                angle = math.radians(yaw)
                line(a, b, *pixel(x + .22 * math.cos(angle), y + .22 * math.sin(angle)), color)
        if target is not None and corrected:
            a, b = pixel(*target)
            line(a - 6, b - 6, a + 6, b + 6, '#222')
            line(a - 6, b + 6, a + 6, b - 6, '#222')
            text(round(a + 9), round(b - 7), 'Measured target')

    for i, name in enumerate(poses):
        a, b = 45 + (i % 4) * 225, 398 + (i // 4) * 20
        parts.append(f'<circle cx="{a}" cy="{b - 4}" r="4" fill="{COLORS[i % len(COLORS)]}"/>')
        text(a + 9, b, name)
    height = max(460, 412 + math.ceil(len(poses) / 4) * 20)
    parts[0] = parts[0].replace('460', str(height))
    parts[1] = parts[1].replace('460', str(height))
    return '\n'.join([*parts, '</g></svg>']) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='directory containing the take bags')
    parser.add_argument('--poses', type=Path, required=True, help='CSV of measured radar poses')
    parser.add_argument('--out', type=Path, required=True, help='output SVG path')
    parser.add_argument('--cell', type=float, default=.2, help='recurrence cell width in metres')
    parser.add_argument('--min-fraction', type=float, default=.25,
                        help='minimum fraction of frames that contain a return in a cell')
    parser.add_argument('--target', type=float, nargs=2, metavar=('X', 'Y'),
                        help='optional measured target position in metres')
    args = parser.parse_args()
    if not math.isfinite(args.cell) or args.cell <= 0 or not 0 < args.min_fraction <= 1:
        parser.error('cell must be positive and min-fraction must be in (0, 1]')
    if args.target is not None and not all(map(math.isfinite, args.target)):
        parser.error('target coordinates must be finite')
    try:
        poses = load_poses(args.poses)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    raw, aligned = [], []
    print(f'Recurring cells: {args.cell:g} m, present in at least '
          f'{args.min_fraction:.0%} of frames')
    for name, pose in poses.items():
        bag = args.run / name
        if not (bag / 'metadata.yaml').is_file():
            parser.error(f'No bag metadata at {bag}')
        frames = [points[:, :2] for _, points in read_bag(str(bag))]
        if not frames:
            parser.error(f'{name}: no /radar/points frames')
        world = [transform(xy, pose) for xy in frames]
        raw.append(recurring(frames, args.cell, args.min_fraction))
        aligned.append(recurring(world, args.cell, args.min_fraction))
        print(f'{name}: {len(frames)} frames, {len(raw[-1])} raw / '
              f'{len(aligned[-1])} aligned recurring cells')
        if args.target is not None:
            hits = sum(np.any(np.linalg.norm(xy - args.target, axis=1) <= .25) for xy in world)
            print(f'  Returns within 0.25 m of measured target: {hits}/{len(frames)} frames')
    print(f'Median nearest-cell separation vs {next(iter(poses))} (not position error):')
    for i, name in enumerate(poses):
        if i:
            distances = nearest_median(raw[0], raw[i]), nearest_median(aligned[0], aligned[i])
            before, after = ('n/a' if v is None else f'{v:.2f} m' for v in distances)
            print(f'  {name}: raw {before}; aligned {after}')
    args.out.write_text(render(raw, aligned, poses, args.target), encoding='utf-8')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
