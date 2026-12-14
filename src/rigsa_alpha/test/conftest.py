"""Skip test files whose optional dependencies are not installed.

A module-level pytest.importorskip makes pytest 6 (Ubuntu 22.04 / ROS Humble) collect no tests at
all for the whole run, so files that need MuJoCo or Qt are excluded here instead.
"""
import importlib.util

import pytest


def _missing(module):
    return importlib.util.find_spec(module) is None


collect_ignore = []
if _missing('mujoco'):   # pip install mujoco
    collect_ignore += ['test_make_unitree_scene.py', 'test_mujoco_world.py',
                       'test_radar_sim_node.py', 'test_sim_demo.py']
if _missing('python_qt_binding'):   # apt install ros-humble-python-qt-binding
    collect_ignore += ['test_map_view.py', 'test_operator_panel.py', 'test_operator_tabs.py',
                       'test_recording_tab.py']


@pytest.fixture(autouse=True)
def no_field_session(monkeypatch, tmp_path):
    """Panels built with real_b2 must not run the repo scripts/b2, which probes pc4 by ssh."""
    monkeypatch.setenv('RIGSA_REPO', str(tmp_path / 'no-repo'))
