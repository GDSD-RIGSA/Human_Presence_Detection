"""Validate the distributed Unitree model and its motor convention without MuJoCo."""
import math

import numpy as np
import pytest

from rigsa_alpha.b2_model import load_b2_model


def test_packaged_b2_mesh_reaches_the_mjcf_foot_centers_at_stand():
    model = load_b2_model()
    expected = []
    # The source MJCF hip offsets are (+/-0.3285, +/-0.072, 0), with the thigh
    # 0.11973 m outward. The two pitch joints are 0.35 m apart, and the foot
    # sphere is 0.35 m below the calf. The right leg chains each have two small +y offsets.
    for longitudinal, side, thigh in ((.3285, -1, .8), (.3285, 1, .8),
                                      (-.3285, -1, 1.), (-.3285, 1, 1.)):
        x = longitudinal - .35 * (math.sin(thigh) + math.sin(thigh - 1.5))
        y = side * .11973 + (2 * .000086986 if side < 0 else 0.)
        z = -.35 * (math.cos(thigh) + math.cos(thigh - 1.5))
        c, s = math.cos(.1), math.sin(side * .1)
        expected.append((x, side * .072 + c * y - s * z, s * y + c * z))
    np.testing.assert_allclose(model.feet(), expected, atol=1e-6)


@pytest.mark.parametrize('leg', range(4))
def test_joint_angle_moves_the_intended_unitree_leg_only(leg):
    model = load_b2_model()
    before = model.feet()
    q = model.stand.copy()
    q[leg * 3 + 1] += .35    # increase one thigh pitch, tipping that foot backward
    after = model.feet(q)
    unchanged = [i for i in range(4) if i != leg]
    np.testing.assert_allclose(after[unchanged], before[unchanged], atol=1e-6)
    assert after[leg, 0] < before[leg, 0] - .12
    vertices, _ = model.posed_mesh(q)
    standing, _ = model.standing_mesh
    moved = np.linalg.norm(vertices - standing, axis=1) > .01
    assert moved[np.isin(model.owners, model.foot_link[leg])].any()
    assert not moved[np.isin(model.owners, model.foot_link[unchanged])].any()
