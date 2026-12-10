"""Real B2 operator side: person detector, event log and operator panel.

Start scripts/run_remote_b2.sh first, then this in a terminal with the environment it prints
(CycloneDDS on lo, ROS_DOMAIN_ID=7):

  ros2 launch rigsa_alpha real_b2.launch.py                    # detect on every live cloud
  ros2 launch rigsa_alpha real_b2.launch.py continuous:=false  # detect only on panel scans

continuous:=true (default): the detector reads /radar/live_points itself, also while the B2
  walks, and the panel hides its scan buttons.
continuous:=false: the detector reads /radar/points, which the panel fills only during
  Scan once (6 s) or Scan while parked.

No site map: the detector runs without a wall mask and without map bounds. Tracking uses the
real-radar settings (detection.REAL_RADAR_TRACKING + params/room_improved.yaml). Events go to
PostgreSQL (db_dsn) or, when it is unreachable, to the SQLite file sqlite_path, which the panel
reads too. Other options: panel:=false, operator:=<name>.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

from rigsa_alpha.detection import REAL_RADAR_TRACKING
from rigsa_alpha.event_store import DEFAULT_DSN


def setup(context):
    a = context.launch_configurations
    continuous = a['continuous'].lower() in ('true', '1', 'yes')
    sqlite_path = os.path.expanduser(a['sqlite_path'])
    params = os.path.join(get_package_share_directory('rigsa_alpha'), 'params',
                          'room_improved.yaml')
    actions = [
        Node(package='rigsa_alpha', executable='detector', output='screen',
             parameters=[REAL_RADAR_TRACKING, params, {'room': False, 'wall_mask': False}],
             remappings=[('/radar/points', '/radar/live_points')] if continuous else []),
        Node(package='rigsa_alpha', executable='event_logger', output='screen',
             parameters=[{'db_dsn': a['db_dsn'], 'sqlite_path': sqlite_path,
                          'source': 'real_b2'}]),
    ]
    if a['panel'].lower() in ('true', '1', 'yes'):
        actions.append(Node(package='rigsa_alpha', executable='operator_panel', output='screen',
                            parameters=[{'db_dsn': a['db_dsn'], 'sqlite_path': sqlite_path,
                                         'operator': a['operator'], 'real_b2': True,
                                         'continuous_detection': continuous}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('continuous', default_value='true',
                              description='detector reads every live cloud (true) or only '
                                          'panel scans (false)'),
        DeclareLaunchArgument('panel', default_value='true'),
        DeclareLaunchArgument('operator', default_value='operator'),
        DeclareLaunchArgument('db_dsn', default_value=DEFAULT_DSN),
        DeclareLaunchArgument('sqlite_path', default_value='~/.ros/rigsa_b2_live_events.db',
                              description='SQLite event log when PostgreSQL is unreachable'),
        OpaqueFunction(function=setup),
    ])
