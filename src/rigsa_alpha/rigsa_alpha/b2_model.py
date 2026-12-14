"""Unitree B2 preview geometry and forward kinematics (metres and radians)."""
from functools import cached_property, lru_cache
from importlib.resources import files

import numpy as np


class B2Model:
    def __init__(self, data):
        self.vertices, self.faces, self.owners = (data[k] for k in ('vertices', 'faces', 'owners'))
        self.parents, self.offsets, self.bases = (data[k] for k in ('parents', 'offsets', 'bases'))
        self.pivots, self.motors, self.stand = (data[k] for k in ('pivots', 'motors', 'stand'))
        self.foot_link, self.foot_pos = data['foot_link'], data['foot_pos']
        self.materials, self.face_material = np.unique(data['colors'], axis=0, return_inverse=True)
        self.contacts = data['contacts']
        axes = data['axes']
        self._outer = axes[:, :, None] * axes[:, None, :]
        x, y, z = axes.T
        self._skew = np.zeros_like(self._outer)
        self._skew[:, (0, 0, 1, 1, 2, 2), (1, 2, 0, 2, 0, 1)] = np.stack(
            (-z, y, z, -x, -y, x), axis=1)
        self._radial = np.eye(3, dtype='float32') - self._outer

    def forward_kinematics(self, q=None):
        """Return link rotations and translations in base_link coordinates.

        q is in Unitree motor order: FR, FL, RR, RL, each hip / thigh / calf. The
        free root's spawn position is not part of the link pose; the panel supplies it.
        """
        angles = np.asarray(self.stand if q is None else q, dtype='float32')
        angles = angles[self.motors, None, None]
        joints = self._outer + np.cos(angles) * self._radial + np.sin(angles) * self._skew
        local = self.bases @ joints
        delta = self.pivots - (joints @ self.pivots[..., None])[..., 0]
        offsets = self.offsets + (self.bases @ delta[..., None])[..., 0]
        rotations = np.empty_like(local)
        positions = np.empty_like(offsets)
        rotations[0], positions[0] = self.bases[0], 0.
        for link, parent in enumerate(self.parents[1:], 1):
            rot = rotations[parent]
            rotations[link] = rot @ local[link]
            positions[link] = rot @ offsets[link] + positions[parent]
        return rotations, positions

    def feet(self, q=None):
        """Foot centers, in Unitree FR, FL, RR, RL order and in base coordinates."""
        rotations, positions = self.forward_kinematics(q)
        local = (rotations[self.foot_link] @ self.foot_pos[..., None])[..., 0]
        return local + positions[self.foot_link]

    def _posed(self, q):
        rotations, positions = self.forward_kinematics(q)
        vertices = (rotations[self.owners] @ self.vertices[..., None])[..., 0]
        vertices += positions[self.owners]
        a, b, c = vertices[self.faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        length = np.linalg.norm(normals, axis=1)
        # Degenerate faces have zero normal and are discarded by the facing test.
        normals /= np.where(length > 0, length, 1)[:, None]
        return vertices, normals

    @cached_property
    def standing_mesh(self):
        return self._posed(None)

    def posed_mesh(self, q=None):
        """Return base-frame vertices and face normals for the given motor angles."""
        return self.standing_mesh if q is None else self._posed(q)


@lru_cache(maxsize=1)
def load_b2_model():
    """Load the compact mesh from the source tree or installed Python package."""
    with files(__package__).joinpath('assets', 'b2_lowpoly.npz').open('rb') as asset:
        with np.load(asset, allow_pickle=False) as data:
            return B2Model(data)
