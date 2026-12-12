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
real-radar settings (detection.REAL_RADAR_TRACKING + params/room_improved.yaml). Those were tuned
on recordings with the radar's clutter removal on, so the detector drops static returns itself:
static_doppler:=0.2 (default) removes points whose radial velocity, corrected for the B2's own
motion, is under 0.2 m/s (chairs, walls). The radar can then keep clutter removal off for the
obstacle map. static_doppler:=0.0 turns it off. Events go to PostgreSQL (db_dsn) or, when it is
unreachable, to the SQLite file sqlite_path, which the panel reads too. Other options:
panel:=false, operator:=<name>.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

from rigsa_alpha.detection import REAL_B2_STATIC_DOPPLER, REAL_RADAR_TRACKING
from rigsa_alpha.event_store import DEFAULT_DSN


def setup(context):
    a = context.launch_configurations
    continuous = a['continuous'].lower() in ('true', '1', 'yes')
    sqlite_path = os.path.expanduser(a['sqlite_path'])
    params = os.path.join(get_package_share_directory('rigsa_alpha'), 'params',
                          'room_improved.yaml')
    actions = [
        Node(package='rigsa_alpha', executable='detector', output='screen',
             parameters=[REAL_RADAR_TRACKING, params,
                         {'room': False, 'wall_mask': False,
                          'static_doppler': float(a['static_doppler']),
                          # planar radar + drifting odometry z: a height cut only loses people
                          'height_band': False,
                          'ghost_filter': a['ghost_filter'].lower() in ('true', '1', 'yes'),
                          # 2.0: keeps the room recordings' 2-4 people; 4.0 merged a close pair
                          'ghost_ratio': 2.0},
                         # empty = keep room_improved.yaml's value (10)
                         ({'new_track_min_points': int(a['new_track_min_points'])}
                          if a['new_track_min_points'] else {}),
                         {k: float(a[k]) for k in ('min_points_per_m', 'min_points_r0')
                          if a[k]}],
             remappings=[('/radar/points', '/radar/live_points')] if continuous else []),
        Node(package='rigsa_alpha', executable='event_logger', output='screen',
             parameters=[{'db_dsn': a['db_dsn'], 'sqlite_path': sqlite_path,
                          'source': 'real_b2'}]),
    ]
    if a['panel'].lower() in ('true', '1', 'yes'):
        actions.append(Node(package='rigsa_alpha', executable='operator_panel', output='screen',
                            parameters=[{'db_dsn': a['db_dsn'], 'sqlite_path': sqlite_path,
                                         'operator': a['operator'], 'real_b2': True,
                                         'continuous_detection': continuous,
                                         'alert_pin_ttl_s': float(a['alert_pin_ttl_s'])}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('continuous', default_value='true',
                              description='detector reads every live cloud (true) or only '
                                          'panel scans (false)'),
        DeclareLaunchArgument('static_doppler', default_value=str(REAL_B2_STATIC_DOPPLER),
                              description='m/s: drop points slower than this after removing '
                                          "the B2's own motion (static clutter); 0 = off"),
        DeclareLaunchArgument('new_track_min_points', default_value='',
                              description='radar points (over 4 frames) needed to start a '
                                          'person track; empty = tuning file (10). Lower '
                                          'detects sooner but splits one person into more IDs'),
        DeclareLaunchArgument('ghost_filter', default_value='true',
                              description='do not confirm weaker tracks behind or beside a '
                                          'confirmed person (wall reflections, angle ghosts)'),
        DeclareLaunchArgument('min_points_per_m', default_value='',
                              description='extra points a cluster needs per metre beyond '
                                          'min_points_r0 (weak far ghosts); empty = tuning file'),
        DeclareLaunchArgument('min_points_r0', default_value='',
                              description='m, where min_points_per_m starts; empty = 2.0'),
        DeclareLaunchArgument('alert_pin_ttl_s', default_value='30.0',
                              description='s: saved-alert pins leave the Live B2 map after this '
                                          '(the event table keeps them); 0 = keep all'),
        DeclareLaunchArgument('panel', default_value='true'),
        DeclareLaunchArgument('operator', default_value='operator'),
        DeclareLaunchArgument('db_dsn', default_value=DEFAULT_DSN),
        DeclareLaunchArgument('sqlite_path', default_value='~/.ros/rigsa_b2_live_events.db',
                              description='SQLite event log when PostgreSQL is unreachable'),
        OpaqueFunction(function=setup),
    ])
