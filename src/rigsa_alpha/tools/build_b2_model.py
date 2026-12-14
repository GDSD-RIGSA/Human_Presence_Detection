#!/usr/bin/env python3
"""Build the Live B2 preview from Unitree's BSD-3-Clause MuJoCo B2 model.

Source: https://github.com/unitreerobotics/unitree_mujoco
Revision: 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
Pass unitree_robots/b2/b2.xml and the output .npz path. Requires numpy, trimesh, Pillow
and fast-simplification at build time only. Asset redistribution must include Unitree's LICENSE.
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import fast_simplification
import numpy as np
import trimesh

LEGS = ('FR', 'FL', 'RR', 'RL')
PARTS = ('hip', 'thigh', 'calf')
MOTORS = tuple(f'{leg}_{part}_joint' for leg in LEGS for part in PARTS)
BUDGET = {'base_link': 750, 'unitree_ladar': 84, 'hip': 72, 'thigh': 96,
          'thigh_protect': 66, 'calf': 94, 'foot': 66}
# The MJCF's "home" key folds its legs (1.28/-2.84 rad); it is not a standing keyframe.
# Use UNITREE_B2_CFG's initial joint pose when the XML has no explicit standing keyframe:
# https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/
# unitree_rl_lab/assets/robots/unitree.py
B2_STAND = (-.1, .8, -1.5, .1, .8, -1.5, -.1, 1., -1.5, .1, 1., -1.5)


def vector(element, name, default):
    value = element.get(name)
    return np.fromstring(value, sep=' ') if value is not None else np.asarray(default)


def rotation(element):
    quat = vector(element, 'quat', (1., 0., 0., 0.))  # MJCF uses w, x, y, z
    return trimesh.transformations.quaternion_matrix(quat)[:3, :3]


def mesh_budget(name):
    part = name[3:] if name[:2] in LEGS and name[2:3] == '_' else name
    return BUDGET.get(part, 24)


def cluster(vertices, faces, spacing):
    """Weld nearly touching CAD patches that quadric edge collapse cannot bridge."""
    cell, inverse = np.unique(np.rint(vertices / spacing), axis=0, return_inverse=True)
    centers = np.zeros_like(cell)
    np.add.at(centers, inverse, vertices)
    centers /= np.bincount(inverse)[:, None]
    tri = inverse[faces]
    distinct = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = tri[distinct]
    _, first = np.unique(np.sort(tri, axis=1), return_index=True, axis=0)
    return centers, tri[np.sort(first)]


def simplify(geom, mesh_file, mesh_dir):
    vis = trimesh.load_mesh(mesh_dir / mesh_file.attrib['file'], process=True, skip_materials=True)
    vis.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
    vis.update_faces(vis.unique_faces() & vis.nondegenerate_faces())
    vertices = vis.vertices * vector(mesh_file, 'scale', (1., 1., 1.))
    faces = vis.faces
    target = mesh_budget(geom.attrib['mesh'])
    spacing = np.ptp(vertices, axis=0).max() / 256
    if len(faces) > target:
        reduced, tri = fast_simplification.simplify(vertices, faces, target_count=target, agg=10)
        while len(tri) > target + 2:
            welded, joined = cluster(vertices, faces, spacing)
            if len(joined) <= target:
                reduced, tri = welded, joined
                break
            reduced, tri = fast_simplification.simplify(
                welded, joined, target_count=target, agg=10)
            spacing *= 2
        vertices, faces = reduced, tri
    used, remap = np.unique(faces, return_inverse=True)
    points = vertices[used] @ rotation(geom).T + vector(geom, 'pos', (0., 0., 0.))
    return points, remap.reshape(faces.shape)


def build(xml, output):
    settings = ET.parse(xml).getroot()
    mesh_dir = xml.parent / settings.find('compiler').attrib['meshdir']
    mesh_files = {e.attrib['name']: e for e in settings.findall('asset/mesh')}
    parents, offsets, bases, axes, pivots, motors = [], [], [], [], [], []
    points, faces, colors, owners, contacts = [], [], [], [], []
    foot_link, foot_pos = [None] * 4, [None] * 4
    xml_joint_order = []
    vertex_start = 0

    def visit(body, parent):
        nonlocal vertex_start
        link = len(parents)
        parents.append(parent)
        offsets.append(vector(body, 'pos', (0., 0., 0.)))
        bases.append(rotation(body))
        joint = body.find('joint')
        if joint is not None and joint.get('type', 'hinge') == 'hinge':
            name = joint.attrib['name']
            axis = vector(joint, 'axis', (0., 0., 1.))
            motors.append(MOTORS.index(name))
            axes.append(axis / np.linalg.norm(axis))
            pivots.append(vector(joint, 'pos', (0., 0., 0.)))
            xml_joint_order.append(name)
        else:
            motors.append(-1)
            axes.append((0., 0., 1.))
            pivots.append((0., 0., 0.))
        for geom in body.findall('geom'):
            name = geom.get('mesh')
            if geom.get('group') != '1' or name is None or name.startswith('logo_'):
                continue
            vertex, tri = simplify(geom, mesh_files[name], mesh_dir)
            points.append(vertex)
            faces.append(tri + vertex_start)
            owners.extend([link] * len(vertex))
            rgba = vector(geom, 'rgba', (.5, .5, .5, 1.))
            colors.extend([np.rint(rgba * 255).astype('uint8')] * len(tri))
            if name.endswith('_foot'):
                leg = LEGS.index(name[:2])
                foot_link[leg] = link
                # The XML collision sphere supplies the foot reference point, not rendered mesh.
                foot_pos[leg] = vector(body.find("geom[@type='sphere']"), 'pos', (0., 0., 0.))
            else:
                leg = -1
            contacts.extend([leg] * len(tri))
            vertex_start += len(vertex)
        for child in body.findall('body'):
            visit(child, link)

    visit(settings.find('worldbody/body'), -1)
    standing = next((key for key in settings.findall('keyframe/key')
                     if key.get('name') in ('stand', 'standing')), None)
    if standing is not None:
        xml_angles = vector(standing, 'qpos', ())[7:]
        stand = [xml_angles[xml_joint_order.index(joint)] for joint in MOTORS]
    else:
        stand = B2_STAND
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, vertices=np.concatenate(points, dtype='float32'),
        faces=np.concatenate(faces, dtype='uint16', casting='unsafe'),
        owners=np.asarray(owners, dtype='uint8'), colors=np.asarray(colors, dtype='uint8'),
        contacts=np.asarray(contacts, dtype='int8'), parents=np.asarray(parents, dtype='int8'),
        offsets=np.asarray(offsets, dtype='float32'), bases=np.asarray(bases, dtype='float32'),
        axes=np.asarray(axes, dtype='float32'), pivots=np.asarray(pivots, dtype='float32'),
        motors=np.asarray(motors, dtype='int8'), stand=np.asarray(stand, dtype='float32'),
        foot_link=np.asarray(foot_link, dtype='uint8'),
        foot_pos=np.asarray(foot_pos, dtype='float32'))
    print(f'{output}: {sum(map(len, faces)):,} triangles, {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xml', type=Path, help='Unitree unitree_robots/b2/b2.xml')
    parser.add_argument('output', type=Path, help='Destination .npz file')
    options = parser.parse_args()
    build(options.xml, options.output)
