"""Short-lived hit evidence in map coordinates; unobserved space stays unknown."""
from collections import deque

import numpy as np

CELL_M = 0.4
CONFIRM_HITS = 3
CONFIRM_NS = 2_000_000_000
KEEP_NS = 6_000_000_000


class ObstacleGrid:
    def __init__(self):
        self.clear()

    def clear(self):
        self.cells = {}
        self.last_stamp = 0

    def add(self, xyz, stamp):
        if stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        # Ignore likely floor and overhead returns. Multiple points in one frame count once.
        points = xyz[(xyz[:, 2] >= .20) & (xyz[:, 2] <= 1.8), :2]
        for cell in map(tuple, np.unique(np.floor(points / CELL_M).astype(int), axis=0)):
            hits, confirmed = self.cells.get(cell, (None, 0))
            if hits is None:
                hits = deque(maxlen=CONFIRM_HITS)
            hits.append(stamp)
            if len(hits) == CONFIRM_HITS and stamp - hits[0] <= CONFIRM_NS:
                confirmed = stamp
            self.cells[cell] = hits, confirmed

    def occupied(self, now):
        occupied = []
        for cell, (hits, confirmed) in self.cells.items():
            if confirmed and now - confirmed < KEEP_NS:
                occupied.append(cell)
        for cell in [cell for cell, (hits, _) in self.cells.items() if now - hits[-1] >= KEEP_NS]:
            del self.cells[cell]
        return occupied
