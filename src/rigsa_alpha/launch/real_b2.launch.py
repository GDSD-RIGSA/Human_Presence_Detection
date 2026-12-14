"""Real B2 operator side: person detector, event log and operator panel.

Start scripts/run_remote_b2.sh first, then this in a terminal with the environment it prints
(CycloneDDS on lo, ROS_DOMAIN_ID=7):

  ros2 launch rigsa_alpha real_b2.launch.py                    # detect on every live cloud
  ros2 launch rigsa_alpha real_b2.launch.py continuous:=false  # detect only on panel scans

continuous:=true (default): the detector reads /radar/live_points itself, also while the B2
  walks, and the panel hides its scan buttons.
continuous:=false: the detector reads /radar/points, which the panel fills only during
  Scan once (6 s) or Scan while parked.
If detection falls a second behind, the panel shows Radar degraded and the detector can skip
older clouds to catch up.

No site map: the detector runs without a wall mask and without map bounds. Tracking uses the
real-radar settings (detection.REAL_RADAR_TRACKING + params/room_improved.yaml) plus the field
tuning detection.REAL_B2_FIELD (2026-12-11 session). For untagged, off or switching clouds,
static_doppler:=0.3 (default) removes returns below 0.3 m/s after correcting for antenna motion;
static_doppler:=0.0 disables that cutoff. A confirmed hardware clutter-removal tag bypasses it
only while the antenna is parked. Events go to PostgreSQL (db_dsn) or, when it is unreachable,
to the SQLite file sqlite_path, which the panel reads too. Other options: panel:=false,
operator:=<name>.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

from rigsa_alpha.detection import REAL_B2_FIELD, REAL_RADAR_TRACKING
from rigsa_alpha.event_store import DEFAULT_DSN


def setup(context):
    a = context.launch_configurations
    continuous = a['continuous'].lower() in ('true', '1', 'yes')
    sqlite_path = os.path.expanduser(a['sqlite_path'])
    params = os.path.join(get_package_share_directory('rigsa_alpha'), 'params',
                          'room_improved.yaml')
    actions = [
        Node(package='rigsa_alpha', executable='detector', output='screen',
             parameters=[REAL_RADAR_TRACKING, params, REAL_B2_FIELD,
                         {'room': False, 'wall_mask': False, 'live_cloud_stamps': True,
                          'pose_offset_s': float(a['pose_offset_s']),
                          'static_doppler': float(a['static_doppler']),
                          'parked_slow_mover':
                              a['parked_slow_mover'].lower() in ('true', '1', 'yes'),
                          'ego_doppler_fit':
                              a['ego_doppler_fit'].lower() in ('true', '1', 'yes'),
                          'b2_velocity': a['b2_velocity'].lower() in ('true', '1', 'yes'),
                          'adaptive_static_doppler':
                              a['adaptive_static_doppler'].lower() in ('true', '1', 'yes'),
                          'wrap_static_doppler':
                              a['wrap_static_doppler'].lower() in ('true', '1', 'yes'),
                          'track_refresh_doppler': float(a['track_refresh_doppler']),
                          'track_refresh_doppler_weak': float(a['track_refresh_doppler_weak']),
                          'kf_max_jump_m': float(a['kf_max_jump_m']),
                          'kf_tentative_jump_m': float(a['kf_tentative_jump_m']),
                          'clutter_confirm_m': float(a['clutter_confirm_m']),
                          'parked_echo_filter':
                              a['parked_echo_filter'].lower() in ('true', '1', 'yes'),
                          'radial_reacquire':
                              a['radial_reacquire'].lower() in ('true', '1', 'yes'),
                          'ghost_filter': a['ghost_filter'].lower() in ('true', '1', 'yes'),
                          'min_points_per_m': float(a['min_points_per_m']),
                          'min_points_r0': float(a['min_points_r0']),
                          'lost_after': float(a['lost_after']),
                          'reacquire_m': float(a['reacquire_m']),
                          'doppler_check_m': float(a['doppler_check_m']),
                          'doppler_period': float(a['doppler_period']),
                          'fresh_confirm': a['fresh_confirm'].lower() in ('true', '1', 'yes'),
                          'frame_doppler_comp':
                              a['frame_doppler_comp'].lower() in ('true', '1', 'yes'),
                          'doppler_assoc_weight': float(a['doppler_assoc_weight']),
                          'kf_doppler_update': float(a['kf_doppler_update']),
                          'report_doppler_sigma': float(a['report_doppler_sigma']),
                          'clutter_map_hits': float(a['clutter_map_hits']),
                          'ghost_doppler_match': float(a['ghost_doppler_match']),
                          'id_merge_m': float(a['id_merge_m']),
                          'id_merge_hits': int(a['id_merge_hits']),
                          'id_merge_strength': float(a['id_merge_strength']),
                          'ghost_behind_doppler': float(a['ghost_behind_doppler']),
                          'id_merge_angle_doppler': float(a['id_merge_angle_doppler'])},
                         # empty = keep room_improved.yaml's value (10)
                         ({'new_track_min_points': int(a['new_track_min_points'])}
                          if a['new_track_min_points'] else {})],
             remappings=[('/radar/points', '/radar/live_points')] if continuous else []),
        Node(package='rigsa_alpha', executable='event_logger', output='screen',
             parameters=[{'db_dsn': a['db_dsn'], 'sqlite_path': sqlite_path,
                          'source': 'real_b2'}]),
    ]
    if a['panel'].lower() in ('true', '1', 'yes'):
        actions.append(Node(package='rigsa_alpha', executable='operator_panel', output='screen',
                            # Leave time for the panel to close and label its recordings.
                            sigterm_timeout='23', sigkill_timeout='5',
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
        DeclareLaunchArgument('pose_offset_s', default_value='-0.06',
                              description='seconds added to the cloud stamp for TF lookups '
                                          '(negative = look up an earlier pose); -0.06 = the '
                                          'pose lag calibrated on the 2026-12-11 recordings'),
        DeclareLaunchArgument('static_doppler', default_value=str(REAL_B2_FIELD['static_doppler']),
                              description='m/s: drop points slower than this after removing '
                                          "the B2's own motion (static clutter); 0 = off"),
        DeclareLaunchArgument('parked_slow_mover',
                              default_value=str(REAL_B2_FIELD['parked_slow_mover']).lower(),
                              description='while parked, detect slow people from sustained map '
                                          'motion below the static Doppler cutoff'),
        DeclareLaunchArgument('ego_doppler_fit', default_value='false',
                              description='refine TF radar velocity from static returns '
                                          'when Doppler gives a well-conditioned fit'),
        DeclareLaunchArgument('b2_velocity',
                              default_value=str(REAL_B2_FIELD['b2_velocity']).lower(),
                              description='prefer fresh B2 odometry velocity plus yaw lever arm '
                                          'to the TF difference'),
        DeclareLaunchArgument('adaptive_static_doppler',
                              default_value=str(REAL_B2_FIELD['adaptive_static_doppler']).lower(),
                              description='widen the static cutoff when antenna speed or '
                                          'acceleration imply more compensation error'),
        DeclareLaunchArgument('wrap_static_doppler',
                              default_value=str(REAL_B2_FIELD['wrap_static_doppler']).lower(),
                              description='reject static returns aliased at the Doppler limit '
                                          'using doppler_period'),
        DeclareLaunchArgument('kf_max_jump_m', default_value='0.0',
                              description='m: a track without a cluster match for over 1 s '
                                          'cannot claim a cluster farther than this; 0 = off'),
        DeclareLaunchArgument('kf_tentative_jump_m',
                              default_value=str(REAL_B2_FIELD['kf_tentative_jump_m']),
                              description='m: max jump from a weak, coasting tentative track '
                                          'to a cluster strong enough to start a track; 0 = off'),
        DeclareLaunchArgument('clutter_confirm_m',
                              default_value=str(REAL_B2_FIELD['clutter_confirm_m']),
                              description='m: defer distant tracks with less map motion when '
                                          'static clutter and ego Doppler agree; 0 = off'),
        DeclareLaunchArgument('parked_echo_filter', default_value='false',
                              description='while parked, require longer evidence for a distant '
                                          'first alert and merge related Doppler echoes'),
        DeclareLaunchArgument('radial_reacquire',
                              default_value=str(REAL_B2_FIELD['radial_reacquire']).lower(),
                              description='reuse a briefly coasting ID for a stronger, closer '
                                          'return along the same radar bearing'),
        DeclareLaunchArgument('track_refresh_doppler',
                              default_value=str(REAL_B2_FIELD['track_refresh_doppler']),
                              description='m/s: slower ground Doppler floor for refreshing '
                                          'recently matched confirmed tracks; 0 = off'),
        DeclareLaunchArgument('track_refresh_doppler_weak',
                              default_value=str(REAL_B2_FIELD['track_refresh_doppler_weak']),
                              description='m/s: lower floor for refresh from three nearby '
                                          'returns in the same radial direction; 0 = off'),
        DeclareLaunchArgument('new_track_min_points', default_value='',
                              description='radar points (over 4 frames) needed to start a '
                                          'person track; empty = tuning file (10). Lower '
                                          'detects sooner but splits one person into more IDs'),
        DeclareLaunchArgument('ghost_filter',
                              default_value=str(REAL_B2_FIELD['ghost_filter']).lower(),
                              description='do not confirm weaker tracks behind or beside a '
                                          'confirmed person (wall reflections, angle ghosts)'),
        DeclareLaunchArgument('min_points_per_m',
                              default_value=str(REAL_B2_FIELD['min_points_per_m']),
                              description='extra points a cluster needs per metre beyond '
                                          'min_points_r0 (weak far ghosts); 0 = off'),
        DeclareLaunchArgument('min_points_r0', default_value=str(REAL_B2_FIELD['min_points_r0']),
                              description='m, where min_points_per_m starts'),
        DeclareLaunchArgument('lost_after', default_value=str(REAL_B2_FIELD['lost_after']),
                              description='s without a hit before a moving track is lost'),
        DeclareLaunchArgument('reacquire_m', default_value=str(REAL_B2_FIELD['reacquire_m']),
                              description='m, distance within which to reuse a recent track ID'),
        DeclareLaunchArgument('doppler_check_m',
                              default_value=str(REAL_B2_FIELD['doppler_check_m']),
                              description='m of radial motion against the measured Doppler '
                                          'before confirmation is deferred; 0 = off'),
        DeclareLaunchArgument('doppler_period',
                              default_value=str(REAL_B2_FIELD['doppler_period']),
                              description='m/s, twice the radar profile maximum unambiguous '
                                          'radial speed; 0 = do not check for wrapped Doppler'),
        DeclareLaunchArgument('fresh_confirm', default_value='false',
                              description='also require fresh radar points from 3 of the last '
                                          '6 frames before confirming a person'),
        DeclareLaunchArgument('frame_doppler_comp', default_value='false',
                              description='correct Doppler at each frame timestamp before '
                                          'clustering and confirmation'),
        DeclareLaunchArgument('doppler_assoc_weight', default_value='0.0',
                              description='weight of corrected Doppler in Kalman assignment; '
                                          '0 = position-only'),
        DeclareLaunchArgument('kf_doppler_update', default_value='0.0',
                              description='m/s std of the matched cluster\'s corrected Doppler '
                                          'as a Kalman velocity measurement (tracker kalman); '
                                          '0 = position-only'),
        DeclareLaunchArgument('report_doppler_sigma', default_value='0.0',
                              description='m/s std of the matched cluster\'s corrected Doppler '
                                          'in a report-only shadow filter that sets the reported '
                                          'position of moving tracks (tracker kalman); 0 = off'),
        DeclareLaunchArgument('clutter_map_hits',
                              default_value=str(REAL_B2_FIELD['clutter_map_hits']),
                              description='learned map-frame clutter: while the B2 walks, drop '
                                          'moving returns in cells seen static this often; '
                                          '0 = off'),
        DeclareLaunchArgument('ghost_doppler_match', default_value='0.0',
                              description='m/s: ghost_filter can also defer a weaker nearby '
                                          'track at another bearing if its corrected Doppler '
                                          'repeatedly matches within this tolerance; '
                                          '0 = off'),
        DeclareLaunchArgument('id_merge_m', default_value=str(REAL_B2_FIELD['id_merge_m']),
                              description='m: share the ID of a stronger nearby person when '
                                          'corrected Doppler matches repeatedly; 0 = off'),
        DeclareLaunchArgument('id_merge_hits', default_value=str(REAL_B2_FIELD['id_merge_hits']),
                              description='required matching updates out of the last 8 to '
                                          'share an ID'),
        DeclareLaunchArgument('id_merge_strength',
                              default_value=str(REAL_B2_FIELD.get('id_merge_strength', 0.0)),
                              description='incumbent-to-candidate point-count ratio for ID '
                                          'merging; 0 keeps the usual 1.5'),
        DeclareLaunchArgument('ghost_behind_doppler',
                              default_value=str(REAL_B2_FIELD.get('ghost_behind_doppler', 0.0)),
                              description='m/s: ghost_filter defers a persistent echo directly '
                                          'behind a person at matching corrected Doppler; '
                                          '0 = off'),
        DeclareLaunchArgument('id_merge_angle_doppler',
                              default_value=str(REAL_B2_FIELD.get('id_merge_angle_doppler', 0.0)),
                              description='m/s: persistent same-range returns at different '
                                          'bearings share an ID at matching corrected Doppler; '
                                          '0 = off'),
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
