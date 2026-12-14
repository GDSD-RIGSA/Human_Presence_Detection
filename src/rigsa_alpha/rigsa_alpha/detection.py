"""Radar-only person detection, independent of ROS so it can be unit-tested.

Pipeline per radar frame (points already in the map frame):
  1. static background removal: drop points on or near walls and furniture in the occupancy map
  2. height and range gates
  3. accumulate the last few frames (radar point clouds are sparse) and cluster them (DBSCAN)
  4. track cluster centroids (nearest neighbour + smoothing); a track is confirmed after enough
     hits

Room-mode options for the real radar (all off by default, see params/room_improved.yaml):
  max_range, snr_db / snr_db_per_m  drop points beyond a range, or weaker than a range-dependent
                                    threshold
  min_points_per_m                  the cluster size needed to count changes with the cluster's
                                    range
  doppler_k                         DBSCAN on (x, y, doppler_k * radial velocity): separates
                                    people who walk past each other in different directions
  tracker='kalman'                  constant-velocity Kalman filter per track, Mahalanobis
                                    gating, Hungarian matching (scipy, greedy fallback)
  absorb_m                          clusters closer than this are merged, and a leftover cluster
                                    this close to a confirmed track is part of that person, not
                                    a new one
  new_track_min_points              only clusters this strong start a new track (ghosts are weak)
  static_hold_s                     a confirmed person who stops (clutter removal hides them) is
                                    held in place with the same ID for this long, until points
                                    reappear within static_radius. While the radar moves, a
                                    held ID is not handed to a track that confirms farther than
                                    static_radius away unless it moves (a wall's sidelobes do not)
  static_doppler                    drop points whose radial velocity, corrected for the radar's
                                    own motion, is below this (m/s): static furniture and walls,
                                    for a radar running without clutter removal. A Doppler cloud
                                    is dropped if explicitly given an unknown sensor_vel
  ego_doppler_fit                   refine sensor_vel from static returns when they give a
                                    well-conditioned Doppler fit; otherwise keep sensor_vel
  b2_velocity                       live/replay request to use fresh B2 velocity rather than TF
  adaptive_static_doppler           widen the static cutoff to account for the estimated error
                                    from the antenna's speed and acceleration
  wrap_static_doppler               apply the static cutoff across the Doppler ambiguity boundary
                                    when doppler_period is positive
  track_refresh_doppler             ground Doppler floor (m/s) for refreshing a recently
                                    matched confirmed track with nearby slow returns that
                                    static_doppler removes; 0 = off
  track_refresh_doppler_weak        lower ground Doppler floor (m/s) for a three-return refresh
                                    within 2.5 s of the last cluster match; 0 = off
  reacquire_predict_s               a lost person is looked for where their last velocity takes
                                    them in up to this long (s), as well as where last seen, so
                                    someone who walked on during the gap keeps their ID
  doppler_check_m                   a track is not confirmed while it moved more than this (m)
                                    against its points' Doppler (approaching while the Doppler
                                    says receding, or the other way): an echo, not a person.
                                    Needs sensor_vel
  fresh_confirm                     also require returns from 3 of the last 6 radar frames
                                    before confirming; reused points can still update position
  frame_doppler_comp                use Doppler corrected at each frame's pose and velocity
                                    for clustering and accumulated-Doppler confirmation checks
  doppler_assoc_weight               soft Doppler cost for Kalman assignment, after its position
                                    gate; 0 = position-only
  kf_doppler_update                  Kalman only: std (m/s) of the ground Doppler of a matched
                                    cluster used as a second measurement of the track's radial
                                    velocity, after the position update (nearest alias for
                                    doppler_period). Only confirmed, moving tracks: a tentative
                                    track's own motion stays independent evidence for the echo
                                    and ghost checks. Needs sensor_vel; 0 = position-only
  report_doppler_sigma              Kalman only: report-only version of kf_doppler_update. Each
                                    track carries a shadow copy of its filter that also takes
                                    each matched cluster's ground Doppler (std in m/s) as a
                                    measurement of its speed along its heading. Once it has taken
                                    one, a moving track reports the shadow's position (Track.pos).
                                    The main filter, and so every detection decision, never reads
                                    the shadow, and a held (static) track reports as before.
                                    Needs sensor_vel; 0 = off
  clutter_map_hits                  learn a clutter map in the map frame from the returns the
                                    static_doppler filter drops (away from confirmed and recently
                                    lost tracks) and
                                    drop moving returns in cells seen static this often (decaying,
                                    CLUTTER_TAU_S) while the radar moves, unless they are next to
                                    a confirmed or recently lost person. Catches furniture whose
                                    Doppler is noisy while the B2 moves.
                                    Needs static_doppler and sensor_vel; 0 = off
  ghost_doppler_match                ghost_filter also defers weaker tracks near a confirmed
                                    person at another bearing when their mean corrected Doppler
                                    repeatedly matches within this tolerance (m/s).
                                    Needs sensor_vel; 0 = off
  id_merge_m / id_merge_hits         a weaker track can reuse an active person's ID after this
                                    many co-hits within the distance with matching corrected
                                    Doppler. Needs sensor_vel; id_merge_m = 0 turns it off
  id_merge_strength                 override the incumbent-to-candidate point-count ratio
                                    required by id_merge_m; 0 keeps the usual 1.5
  parked_echo_filter                defer short-lived distant first tracks while parked; after
                                    a deferral, let nearby weaker echoes reuse the person's ID
  parked_slow_mover                 while the radar is parked, also look for people slower than
                                    static_doppler: a compact blob of sub-cutoff returns that
                                    travels at least 0.4 m along a straight map path at a steady
                                    speed for 3 s becomes an ordinary cluster for the tracker.
                                    Discards its history when the radar moves or loses a pose.
                                    Needs static_doppler and sensor_vel; off by default
  ghost_behind_doppler               ghost_filter also defers a return directly behind a person
                                    after several co-hits with corrected Doppler within this
                                    tolerance (m/s), even if the return is stronger; 0 = off
  id_merge_angle_doppler             same-range returns at different bearings can share an ID
                                    after sustained co-hits with corrected Doppler within this
                                    tolerance (m/s), regardless of point count; 0 = off
"""
import math
from collections import Counter, OrderedDict, deque
from functools import lru_cache
from itertools import chain
from typing import NamedTuple, Optional
from weakref import ref

import numpy as np

from .ego_motion import refine_ego_velocity

try:
    from scipy.spatial.distance import cdist as _cdist
except ImportError:
    _cdist = None

# Tuning (metres, seconds). Documented in the README.
WALL_MARGIN = 0.35          # points closer than this to an occupied map cell are background
Z_MIN, Z_MAX = 0.15, 2.1    # person height band in the map frame
ACCUM_FRAMES = 4            # frames merged before clustering (0.4 s at 10 Hz)
REPORT_MAX_LEAD_S = 0.3     # cap position-only extrapolation at the normal accumulation span
REPORT_MAX_SPAN_M = 0.8     # avoid extrapolating a diffuse return (body extent + walking span)
# The first moving centroid spans are much shorter than the life of a confirmed track.
REPORT_START_MIN_S, REPORT_START_END_S = 0.18, 0.85
REPORT_START_FULL_S = 0.50
REPORT_START_MIN_SPEED = 0.20
REPORT_START_CROSS_M, REPORT_START_NEARBY_M = 0.10, 2.5
REPORT_START_BLEND = 0.75
REPORT_START_TRANSVERSE_COS = 0.25
_RADAR_DOPPLER_BIN_MPS = 0.125
MAX_DBSCAN_POINTS = 2048     # above recorded input sizes; bound the quadratic neighbor search
EPS = 0.5                   # DBSCAN neighbourhood
MIN_POINTS = 5              # DBSCAN core size, over the accumulated frames
GATE = 1.2                  # max jump between a track and a new cluster per update
CONFIRM_HITS, CONFIRM_WINDOW = 5, 8   # confirmed after 5 hits in the last 8 updates
FRESH_CONFIRM_HITS, FRESH_CONFIRM_WINDOW = 3, 6  # additional evidence from distinct radar frames
LOST_AFTER = 1.5            # track deleted when not seen for this long
# a new track near a just-lost confirmed one keeps its ID (no new alert)
REACQUIRE_S, REACQUIRE_M = 4.0, 2.0
# a confirmed track not updated for this long can hand its ID to a new nearby track
COAST_S = 0.5
# A stronger return in front of a briefly coasting track can continue the same ID.
RADIAL_REACQUIRE_MIN_S, RADIAL_REACQUIRE_MAX_S = 0.6, 1.5
RADIAL_REACQUIRE_DEG, RADIAL_REACQUIRE_SPEED = 8.0, 0.3
RADIAL_REACQUIRE_ALIGNMENT = math.cos(math.radians(RADIAL_REACQUIRE_DEG))
RADIAL_REACQUIRE_STRENGTH = 1.2
HELD_RETURN_MIN_S = 3.0     # a held ID without a hit is no longer evidence of a current echo
# While the radar moves, its static filter hides a person who stands still, so a held person
# who left unseen can only be a moving arrival beyond static_radius. A return that stays put
# in the map there is a sidelobe or reflector (seen against a wall across the room).
HELD_WALK_SPEED = 0.3       # m/s, slower than a walking person and above sidelobe jitter
REACQUIRE_RANGE_NOISE_M = 0.12  # near-range centroid jitter, not azimuth-bin displacement
LOST_REENTRY_NOISE_M = 1.0      # about one azimuth bin at typical indoor range
MAX_SPEED = 2.0             # m/s, cap on a track's velocity estimate
# predict pos + vel*dt only for gaps shorter than this; longer gaps use the last pos
PREDICT_S = 1.0
# Slow returns may refresh an existing track close to its prediction and last cluster match.
TRACK_REFRESH_M, TRACK_REFRESH_S = 0.6, 1.5
# A wider time window or one-bin Doppler needs more support, not a wider position gate.
WEAK_REFRESH_S, WEAK_REFRESH_POINTS = 2.5, 3
# A walker last seen leaving the range limit should not absorb a distant lateral arrival.
RANGE_REENTRY_GAP_S, RANGE_REENTRY_JUMP_M, RANGE_REENTRY_CROSS_M = 3.0, 2.0, 1.5
RANGE_EXIT_MARGIN_M = 0.30  # a few frames of lag from the four-frame foreground accumulator
# A fresh, tight stationary return anchors a held person without seeding a new track.
STATIC_ANCHOR_M, STATIC_ANCHOR_DOPPLER, STATIC_ANCHOR_SEP_M = 0.4, 0.12, 1.0
# A sparse seated body needs a tighter, longer stop observation than the usual slow cue.
SPARSE_STOP_M, SPARSE_STOP_POINTS, SPARSE_STOP_S = 0.25, 2, 1.0
SPARSE_STOP_LAG_S = 2.0
# A low-Doppler body can still translate, especially across the beam. Follow it only
# across a recent foreground dropout, then require a compact, settled position.
STOP_TAIL_START_S, STOP_TAIL_GAP_S, STOP_TAIL_S = 0.45, 0.25, 0.8
STOP_TAIL_RADIUS_M, STOP_TAIL_TRAVEL_M, STOP_TAIL_SETTLED_M = 0.45, 0.10, 0.15
STOP_TAIL_COMPACT_M = 0.23
STOP_TAIL_DOPPLER = 0.1875  # allow half a bin of ego compensation error around one bin
CR_STOP_TAIL_MIN_S, CR_STOP_TAIL_SPEED_S = 0.18, 0.3
CR_STOP_TAIL_NOISE_M = 0.035  # centroid scatter over the shortest hardware-limited tail
# A sparse gesture must repeat opposing fast radial motion next to a quiet body.
GESTURE_RADIUS_M, GESTURE_DOPPLER, GESTURE_WINDOW_S = 0.25, 0.45, 1.25
GESTURE_QUIET_POINTS = 3
GESTURE_HISTORY_FRAMES = 32  # Over twice the number of 10 Hz frames in the window.
# A compact, sparse walker must show measurable radial translation to confirm.
SPARSE_WALK_S = 0.8
SPARSE_WALK_SNR_MARGIN_DB = 3.0  # weak returns within twice the threshold power
# A recent, fast crossing can become nearly tangential before its position is lost.
TRANSVERSE_MATCH_M, TRANSVERSE_MATCH_S = 0.35, 0.25
_AZIMUTH_HALF_BIN_TAN = math.tan(math.radians(15.0 / 2))
# Beyond this range an AWR1443 half-azimuth bin spans the whole matching radius.
TRANSVERSE_MAX_RANGE = TRANSVERSE_MATCH_M / _AZIMUTH_HALF_BIN_TAN
# ghost_filter: a new track is not confirmed as a person when it looks like a radar ghost of a
# confirmed one and is weaker (fewer points than ghost_ratio x the person's):
GHOST_BEARING_DEG = 15.0   # behind: within this bearing of the person (seen from the radar)
GHOST_BEHIND_M = 0.5       # ... and this much farther (a reflection off a wall behind them)
GHOST_RANGE_M = 0.6        # beside: within this range of the person ...
GHOST_SEP_DEG = 10.0       # ... and at least this far round (angle ghost: sidelobe, 2nd peak)
GHOST_DIVERGE_SPEED = 0.25  # independent motion across each track's own radar ray
GHOST_SLOW_MOTION_TOL = 0.045  # m/s, velocity difference in the two radar-ray frames
GHOST_SAME_M = 0.8         # closer than this even well-supported blobs are one person
GHOST_DOPPLER_RANGE_M = 1.8  # Doppler-coherent echoes can sit off the nominal range ring
GHOST_DOPPLER_DIST_M = 2.4   # allow that extra range slack only for nearby pairs
GHOST_DOPPLER_WINDOW_S = 0.8  # require two matches inside roughly a confirmation window at 10 Hz
ID_MERGE_MIN_DOPPLER = 0.30  # m/s, both tracks must be moving in the same radial direction
ID_MERGE_DOPPLER_TOL = 0.45  # m/s, maximum difference between their ground Dopplers
ID_MERGE_STRENGTH = 1.5      # incumbent point count relative to the candidate
ABREAST_MIN_SPEED = 0.1     # m/s, allow for an immature Kalman estimate of the new track
ABREAST_ALIGNMENT = math.cos(math.radians(30.0))
ABREAST_CROSSWISE = math.sin(math.radians(30.0))
MULTIPATH_BEHIND_DEG, MULTIPATH_BEHIND_MAX_M = 3.0, 3.0
MULTIPATH_ANGLE_MIN_DEG, MULTIPATH_ANGLE_MAX_DEG = 20.0, 45.0
MULTIPATH_BEHIND_HITS, MULTIPATH_ANGLE_HITS = 3, 6
MULTIPATH_RECENT_UPDATES = 3
DOPPLER_NEAR_M = 0.8       # the track's points are those within this distance
# A rotor shows fast approaching and receding returns together at a fixed place: both signs in
# the same frame for this many accumulated frames, a centroid that has moved less than this
# fraction of the travel they claim, and a narrow speed spread. One or two adjacent 0.125 m/s
# bins pass the spread check even for people; the signed centroids add spatial evidence.
OSCILLATOR_MIN_FRAMES, OSCILLATOR_TRAVEL_FRACTION, OSCILLATOR_MAX_SPREAD = 3, 0.25, 0.075
OSCILLATOR_MAX_RADIAL_SPAN_M = 0.16
OSCILLATOR_RESOLVED_CROSS_M, OSCILLATOR_RESOLVED_DEPTH_M = 0.10, 0.20
# A walking radar tests the uncompromised pair of Doppler bands in its last four clouds.
# Allow one and a half bins of error about each band and two bins of sign imbalance.
_ROTOR_BAND_MPS, _ROTOR_IMBALANCE_MPS = 0.1875, 0.25
_ROTOR_WINDOW_S = 0.45
_ROTOR_MAX_AZIMUTH_SLACK_M = 0.50
_ROTOR_RADIAL_SPLIT_M = 0.055
# Two rotors can share one cluster. Their fast returns, within this far of the cluster across
# the beam, separate into sources at least this far apart; each must be a compact rotor alone.
_ROTOR_SOURCES_ACROSS_M, _ROTOR_SOURCE_GAP_M = 1.0, 0.3
# A coalesced cluster can jump away from a rotor before its filtered track follows.
_ROTOR_CLUSTER_JUMP_M, _ROTOR_TRACK_LAG_M, _ROTOR_TRACK_FOLLOW_FRACTION = 0.35, 0.14, 0.8
# adaptive_static_doppler: clouds closer than this share a velocity sample (the operator link
# delivers bursts a fraction of a millisecond apart), so their velocity difference is
# quantization, not acceleration. Half the 10 Hz radar period.
EGO_ACCEL_MIN_DT_S = 0.05
EGO_RADIAL_ALIGNMENT = 0.17  # about 10 degrees of ray/alignment uncertainty
DOPPLER_WRAP_OBSERVE_S = 0.5  # allow the accumulated cluster to settle before estimating its speed
DOPPLER_WRAP_TOL = 0.75      # m/s, allow for scatter in the position-derived speed
# Kalman jump limits apply after this long without a cluster match (s): the covariance has
# grown enough for the Mahalanobis gate to reach other people.
KF_JUMP_COAST_S = 1.0
DOPPLER_ASSOC_NOISE = 0.4  # m/s, allow for the spread of body returns about the track velocity
DOPPLER_ASSOC_CAP = 4.0    # max squared normalized residual: Doppler is a cue, not another gate
DOPPLER_UPDATE_GATE_CHI2 = 9.0   # a Doppler farther than 3 sigma from the track is clutter mixing
# report_doppler_sigma: the shadow filter's Doppler speed update needs a heading resolved to this
# many velocity std of the speed, and at least this cosine between heading and ray
SHADOW_HEADING_SNR, SHADOW_MIN_COS = 0.3, 0.4
# clutter_map_hits: cell size, decay time of the static evidence, exclusion radius for learning
# around confirmed tracks, and radius for keeping their moving returns in learned cells
CLUTTER_CELL_M, CLUTTER_TAU_S, CLUTTER_LEARN_CLEAR_M, CLUTTER_PROTECT_M = 0.25, 60.0, 1.0, 0.8
# Real-radar clusters can shift by more than the usual radius. Allow a wider margin only
# when a confirmed person has a recent cluster match, not when held or refreshed by slow returns.
CLUTTER_FRESH_PROTECT_M, CLUTTER_FRESH_PROTECT_S = 1.4, 0.25
CLUTTER_MAX_SCORE = 50.0
CLUTTER_SWEEP_FRAMES = 10
# the map only drops returns while the radar moves faster than this (m/s): standing, the static
# filter leaks almost nothing (0.01 returns/frame in an empty room), so it could only cost people
CLUTTER_MIN_SPEED = 0.2
# The confirmation check requires both repeat static sightings and Doppler compatible with
# uncompensated ego motion. At long range the same object can straddle several map cells.
CLUTTER_CONFIRM_RANGE_M, CLUTTER_CONFIRM_HITS, CLUTTER_CONFIRM_EGO_RATIO = 4.5, 3.0, 2.5
# Parked echo check: radar speed and settling time, then extra evidence for the first far track.
PARKED_SPEED, PARKED_SETTLE_S = 0.05, 1.0
# Like room tuning: retain the full cloud when the parked radar already removed the static bin.
CR_STATIC_DOPPLER = 0.0
CR_HOLD_ANCHOR_S = 1.0      # a brief coast is not an established hardware-hidden hold
CR_PAIR_OBSERVE_S = 0.8     # enough fresh motion to compare two slow paths in radar coordinates
CR_SLOW_SNR_MARGIN_DB = 5.0  # below-cutoff clusters need returns clearly above the point gate
PARKED_ECHO_RANGE_M, PARKED_ECHO_OBSERVE_S, PARKED_ECHO_MERGE_M = 5.0, 2.5, 3.2
# intensity (dB) and radial velocity (m/s) columns of an (N, 5) point array
I_COL, V_COL = 3, 4
# Omitted velocity preserves the legacy position-only path; None means ego motion is not yet known.
_EGO_VELOCITY_OMITTED = object()
# Real radar points are sparser and jumpier than simulated ones (clutter removal, ~15 deg
# azimuth): keep tracks through longer gaps and give the same ID back to a person who reappears
# nearby. Used for the real radar and recorded bags.
REAL_RADAR_TRACKING = {'gate': 2.0, 'lost_after': 4.0, 'reacquire_s': 15.0, 'reacquire_m': 3.0,
                       'eps': 0.6}
# Field tuning of the real B2 on top of REAL_RADAR_TRACKING + params/room_improved.yaml, shared by
# real_b2.launch.py and tools/replay_walk.py. From the 2026-12-11 session with
# radar_cfg/profile_dense2_32_nomobf.cfg and clutter removal off:
#   static_doppler 0.3     m/s, static clutter: just over two Doppler bins (0.13 m/s)
#   height_band off        planar radar + drifting odometry z: a height cut only loses people
#   ghost_ratio 2.0        keeps the room recordings' 2-4 people; 4.0 merged a close pair
#   min_points_per_m 6     from min_points_r0 4.5 m on: drops weak far ghosts
#   lost_after 6 s, reacquire_m 4 m: keep IDs through longer gaps
#   doppler_check_m 0.15   defer tracks whose motion contradicts their points' Doppler
#   id_merge_m 2.5         a weaker same-Doppler split next to a person shares their ID: alerts
#                          27 -> 22, extra IDs +4 -> +2 on the slices, rooms 10/10 (2.5 rather
#                          than 2.25: same score, smaller cliff when perturbed)
#   clutter_map_hits 15    while the B2 walks, drop "moving" returns in map cells learned static
#                          (never next to a fresh person track): alerts 21 -> 19, extra IDs
#                          +2 -> +1, rooms 10/10
#   track_refresh_doppler 0.24  slow (0.24-0.3 m/s) returns next to a confirmed person refresh it
#                          (never move it, seed tracks or delay static hold): seen 46 -> 49 %
#   track_refresh_doppler_weak 0.125  three coherent returns down to one Doppler bin: at the
#                          calibrated offset seen 51.17 -> 54.86 %, same alerts and IDs
#   kf_tentative_jump_m 2.5  a weak tentative track coasting over 1 s can't take a seed-worthy
#                          cluster farther than this: the person crossing behind the teammate
#                          alerts at every pose offset -0.1..+0.1 s; totals unchanged
#   clutter_confirm_m 0.25  a far (> 4.5 m) blob that barely moves, in learned clutter, with
#                          Doppler that looks like leaked radar motion waits to confirm: totals
#                          unchanged at 0 s, 20 -> 19 at -0.06 s, 24 -> 22 at -0.1 s
#   radial_reacquire       a stronger, closer return in line with a briefly coasting person
#                          may confirm and take their ID (only relaxes the duplicate block):
#                          alerts 19 -> 18, never worse at pose -0.1..+0.1 s or yaw -6..+3
#   doppler_period 4.0     2 x the profile's 2 m/s max unambiguous speed: a jogger whose Doppler
#                          wraps still confirms; slice and room scores unchanged
#   b2_velocity, adaptive_static_doppler, wrap_static_doppler  patrol speed: B2-reported
#                          velocity (+ yaw lever arm, TF fallback), a static cutoff that widens
#                          with antenna speed/acceleration, aliased walls rejected: synthetic
#                          dash/brake 6 -> 0 wall alerts; tethered slices unchanged
#   parked_slow_mover      while parked, a cluster below the Doppler cutoff that travels
#                          steadily for 3 s alerts: synthetic slow walkers 0/30 -> 30/30
#                          (median 3.7 s); field replays and nuisances unchanged
REAL_B2_FIELD = {'static_doppler': 0.3, 'height_band': False, 'ghost_filter': True,
                 'ghost_ratio': 2.0, 'min_points_per_m': 6.0, 'min_points_r0': 4.5,
                 'lost_after': 6.0, 'reacquire_m': 4.0, 'doppler_check_m': 0.15,
                 'id_merge_m': 2.5, 'id_merge_hits': 3,
                 'clutter_map_hits': 15.0, 'track_refresh_doppler': 0.24,
                 'track_refresh_doppler_weak': 0.125,
                 'kf_tentative_jump_m': 2.5, 'clutter_confirm_m': 0.25,
                 'radial_reacquire': True, 'doppler_period': 4.0, 'b2_velocity': True,
                 'adaptive_static_doppler': True, 'wrap_static_doppler': True,
                 'parked_slow_mover': True}


class BackgroundMask:
    """Boolean grid: True where a point is static background (near occupied or outside the map)."""

    def __init__(self, grid, resolution, origin, margin=WALL_MARGIN):
        occ = (grid != 0)            # occupied or unknown
        r = int(math.ceil(margin / resolution))
        h, w = occ.shape
        pad = np.pad(occ, r, constant_values=True)
        mask = np.zeros_like(occ)
        for dy in range(-r, r + 1):  # dilate with a disc
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    mask |= pad[r + dy:r + dy + h, r + dx:r + dx + w]
        self.mask, self.res, self.ox, self.oy = mask, resolution, origin[0], origin[1]

    def is_background(self, xy):
        c = np.floor((xy[:, 0] - self.ox) / self.res).astype(int)
        r = np.floor((xy[:, 1] - self.oy) / self.res).astype(int)
        h, w = self.mask.shape
        inside = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        out = np.ones(len(xy), dtype=bool)
        out[inside] = self.mask[r[inside], c[inside]]
        return out


def _remember_cloud(history, t, cloud, sensor_xy):
    """Keep the clouds of the last _ROTOR_WINDOW_S; a stamp that goes backward restarts them."""
    if history and t <= history[-1][0]:
        history.clear()
    while history and t - history[0][0] > _ROTOR_WINDOW_S:
        history.popleft()
    history.append((t, cloud, sensor_xy))


def dbscan(xy, eps=EPS, min_points=MIN_POINTS):
    """Small DBSCAN (O(n^2), fine for a few hundred radar points). Returns labels, -1 = noise."""
    return _dbscan(xy, eps, min_points)


def _radar_labels(xy, eps, min_points=MIN_POINTS):
    if len(xy) <= MAX_DBSCAN_POINTS:
        return dbscan(xy, eps, min_points)
    # Only overload inputs use voxel representatives. Weight by the measured point count and
    # expand labels back to the original points for centroids, Doppler and current-frame evidence.
    cells = np.floor(xy / (eps / 8)) if eps > 0 else xy
    # In a local grid, encode the voxel coordinates into one integer key per return.
    # Preserve the row-wise fallback for unbounded or non-finite coordinates.
    axis = 0
    if eps > 0 and np.abs(cells).max() < (1 << 20) and cells.shape[1] in (2, 3):
        keys = cells[:, 0].astype(np.int64)
        for column in range(1, cells.shape[1]):
            keys <<= 21
            keys += cells[:, column].astype(np.int64)
        cells, axis = keys, None
    _, first, inverse, counts = np.unique(
        cells, axis=axis, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first)
    if len(order) > MAX_DBSCAN_POINTS:
        order = order[np.linspace(0, len(order) - 1, MAX_DBSCAN_POINTS, dtype=int)]
    labels = np.full(len(first), -1)
    labels[order] = _dbscan(xy[first[order]], eps, min_points, counts[order])
    return labels[inverse]


def _dbscan(xy, eps, min_points, weights=None):
    n = len(xy)
    labels = np.full(n, -1)
    if n == 0 or (weights is None and n < min_points):
        return labels
    limit = eps * eps
    if xy.dtype == np.float64 and xy.shape[1] in (2, 3):
        # The detector uses two or three features. Keep the same sum of squared differences,
        # but use a small row block rather than building an n-by-n-by-features temporary.
        neigh = np.empty((n, n), dtype=bool)
        block = min(n, 64)
        squared = np.empty((block, n))
        scratch = np.empty_like(squared) if _cdist is None else None
        for start in range(0, n, block):
            rows = xy[start:start + block]
            d2 = squared[:len(rows)]
            if _cdist is not None:
                _cdist(rows, xy, 'sqeuclidean', out=d2)
            else:
                delta = scratch[:len(rows)]
                np.subtract(rows[:, 0, None], xy[None, :, 0], out=d2)
                np.square(d2, out=d2)
                for axis in range(1, xy.shape[1]):
                    np.subtract(rows[:, axis, None], xy[None, :, axis], out=delta)
                    np.square(delta, out=delta)
                    d2 += delta
            np.less_equal(d2, limit, out=neigh[start:start + block])
    else:
        d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
        neigh = d2 <= limit
    core = np.count_nonzero(neigh, axis=1) >= min_points
    if weights is not None:
        # Each voxel represents at least one return, so only rows below the unweighted
        # threshold can change classification when we include the extra returns.
        sparse = np.flatnonzero(~core)
        if len(sparse):
            core[sparse] = np.einsum('ij,j->i', neigh[sparse], weights,
                                     dtype=np.intp) >= min_points
    cid = 0
    for i in core.nonzero()[0]:
        if labels[i] != -1:
            continue
        labels[i] = cid
        neighbors = neigh[i]
        while True:
            unseen = (neighbors & (labels == -1)).nonzero()[0]
            labels[unseen] = cid
            # Expand a layer of core points together. The first core in input order still
            # owns any border points shared by separate components.
            frontier = unseen[core[unseen]]
            if len(frontier) == 0:
                break
            neighbors = (neigh[frontier[0]] if len(frontier) == 1
                         else np.logical_or.reduce(neigh[frontier], axis=0))
        cid += 1
    return labels


class ForegroundFrame(NamedTuple):
    points: np.ndarray
    compensated: Optional[np.ndarray] = None
    stamp: Optional[float] = None


class Cluster(NamedTuple):
    pos: np.ndarray
    n: int
    doppler: float = 0.0
    fresh: bool = False
    ground_doppler: Optional[float] = None
    report_lead: float = 0.0  # mean return age for a single blob, zero when ambiguity precludes it
    centroid_age: float = 0.0  # mean return age even when report projection is disabled
    slow_velocity: Optional[np.ndarray] = None  # fitted map velocity from a proved slow path


class _SlowTrajectory:
    def __init__(self):
        self.observations = deque()
        self.velocity = np.zeros(2)
        self.proved = False
        self.reported = False

    @property
    def last(self):
        return self.observations[-1]

    def observe(self, t, observation):
        self.observations.append((t, *observation))
        while t - self.observations[0][0] > 4.0:
            self.observations.popleft()

    def distance(self, pos, t):
        stamp, last, _ = self.last
        gap = t - stamp
        if gap <= 0.61:  # no more than one 0.3 s snapshot missed
            error = math.dist(pos, last + gap * self.velocity)
            return error if error < 0.12 + 0.50 * gap else math.inf
        # A nearby curtain can briefly join a person's blob. Bridge that gap only where
        # the previous three observations predict a walking-speed continuation.
        if len(self.observations) < 3:
            return math.inf
        before, previous, _ = self.observations[-3]
        v = (last - previous) / (stamp - before)
        if math.hypot(*v) > 0.5:
            return math.inf
        error = math.dist(pos, last + v * gap)
        return error if error < 0.16 + 0.10 * gap else math.inf

    def prove_motion(self):
        # A person swaying in place (half-sine, 4-6 s period, up to 0.4 m) looks like a slow
        # walker for up to half a period, so a proof needs 3 s of motion at a steady speed:
        # the first and last thirds of the window must reach 0.7 of the fitted speed and the
        # middle third must not exceed 1.3 times it. That rejects a swing that is still
        # starting, peaks mid-window or slows into its turn.
        t = self.last[0]
        if len(self.observations) < 6 or t - self.observations[0][0] < 3.0:
            return
        stamps, positions, support = zip(*self.observations)
        if np.mean(support) < 3.5:
            return
        times = np.asarray(stamps) - t
        points = np.asarray(positions)
        middle = points.mean(axis=0)
        centered = times - times.mean()
        velocity = (centered @ points) / (centered @ centered)
        speed = math.hypot(*velocity)
        travel = 0.40
        if not 0.1 <= speed <= 0.5 or speed * -times[0] < travel:
            return
        displacement = points[-2:].mean(axis=0) - points[:2].mean(axis=0)
        if displacement @ velocity < 0.82 * travel * speed:
            return
        residual = points - middle - centered[:, None] * velocity
        if np.mean(np.sum(residual ** 2, axis=1)) > 0.095 ** 2:
            return
        steps = np.diff(points, axis=0)
        if np.count_nonzero(steps @ velocity >= -0.015 * speed) < 0.66 * len(steps):
            return
        along = (points - middle) @ velocity / speed
        edges = np.linspace(times[0], 0.0, 4)
        thirds = []
        for low, high in zip(edges[:-1], edges[1:]):
            part = (times >= low) & (times <= high)
            if np.count_nonzero(part) < 2:
                return
            x = times[part] - times[part].mean()
            thirds.append((x @ along[part]) / (x @ x) / speed)
        if min(thirds[0], thirds[2]) < 0.7 or thirds[1] > 1.3:
            return
        self.velocity, self.proved = velocity, True


class _ParkedSlowMotion:
    """Use sub-cutoff points only after a compact blob has travelled in map coordinates."""

    def __init__(self):
        self.stamp = self.since = self.velocity_sample = self.reference = None
        self.parked = False
        self.frames = deque(maxlen=5)
        self.trajectories = []
        self.quiet_cells = {}
        self.snapshot_due = -math.inf

    def armed(self, sensor_xy, sensor_vel, t):
        gap = t - self.stamp if self.stamp is not None else math.inf
        self.stamp = t
        if (sensor_xy is None or sensor_vel is None or sensor_vel is _EGO_VELOCITY_OMITTED
                or not 0 <= gap <= 0.25):
            self.since, self.velocity_sample, self.parked = None, None, False
        else:
            speed = math.hypot(*sensor_vel)
            sample = self.velocity_sample
            if sample is None or t - sample[0] >= EGO_ACCEL_MIN_DT_S:
                acceleration = (math.dist(sample[1], sensor_vel) / (t - sample[0])
                                if sample is not None and t - sample[0] <= 0.25 else 0.0)
                self.velocity_sample = t, tuple(sensor_vel), acceleration
            else:
                acceleration = sample[2]
            if self.parked and (speed >= 0.075 or acceleration >= 0.40
                                or math.dist(sensor_xy, self.reference) > 0.10):
                self.since, self.parked = None, False
            if not self.parked:
                if speed >= PARKED_SPEED or acceleration >= 0.25:
                    self.since = None
                elif self.since is None:
                    self.since, self.reference = t, tuple(sensor_xy)
                elif t - self.since >= PARKED_SETTLE_S:
                    self.parked = True
        if not self.parked:
            self.frames.clear()
            self.trajectories.clear()
            self.quiet_cells.clear()
            self.snapshot_due = -math.inf
        return self.parked

    def exclude_static(self, points, t):
        # Learn recurrent quiet cells rather than treating every sub-cutoff return as static:
        # the latter would learn a slow person's body as furniture before it can move far enough.
        cells = np.floor(points[:, :2] / CLUTTER_CELL_M).astype(int)
        keys = [tuple(cell) for cell in cells.tolist()]
        counts = {}
        for cell, (_, _, speed) in zip(keys, points):
            total, still = counts.get(cell, (0, 0))
            counts[cell] = total + 1, still + (abs(speed) < 0.0625)
        blocked = set()
        for cell, (n, quiet) in counts.items():
            first, last = self.quiet_cells.get(cell, (t, t))
            if t - last > 0.50:
                first = t
            if t - first >= 1.7:
                blocked.add(cell)
            if quiet >= max(1, n * 0.5):
                self.quiet_cells[cell] = first, t
        if t >= self.snapshot_due:
            self.quiet_cells = {cell: record for cell, record in self.quiet_cells.items()
                                if t - record[1] <= 3.0}
        return points[[cell not in blocked for cell in keys]] if blocked else points

    def observe(self, samples, t, cutoff):
        fresh = None
        if samples is not None:
            points, ground = samples
            # Zero Doppler is useful while a person crosses the radar's ray.
            slow = np.abs(ground) < cutoff
            if slow.any():
                fresh = self.exclude_static(np.column_stack((points[slow, :2], ground[slow])), t)
                if len(fresh):
                    self.frames.append((t, fresh))
        while self.frames and t - self.frames[0][0] > 0.31:
            self.frames.popleft()
        if fresh is None or not len(fresh) or t < self.snapshot_due:
            return fresh
        self.snapshot_due = t + 0.27 - 1e-6
        cloud = np.vstack([points for _, points in self.frames])
        if len(cloud) < 6:
            return fresh
        labels = _radar_labels(cloud[:, :2], 0.16, min_points=6)
        observations = []
        for label in set(labels[-len(fresh):]) - {-1}:
            members = cloud[labels == label]
            if len(members) < max(7, 2.45 * len(self.frames)):
                continue
            pos = members[:, :2].mean(axis=0)
            if np.mean(np.sum((members[:, :2] - pos) ** 2, axis=1)) <= 0.20 ** 2:
                observations.append((pos, len(members) / len(self.frames)))
        self.match(observations, t)
        return fresh

    def match(self, observations, t):
        self.trajectories = [tr for tr in self.trajectories if t - tr.last[0] <= 0.96]
        pairs = []
        for i, (pos, _) in enumerate(observations):
            for j, trajectory in enumerate(self.trajectories):
                distance = trajectory.distance(pos, t)
                if math.isfinite(distance):
                    pairs.append((distance, i, j))
        used_obs, used_tracks = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_obs or j in used_tracks:
                continue
            used_obs.add(i)
            used_tracks.add(j)
            trajectory = self.trajectories[j]
            trajectory.observe(t, observations[i])
            if not trajectory.proved:
                trajectory.prove_motion()
        for i, observation in enumerate(observations):
            if i not in used_obs:
                trajectory = _SlowTrajectory()
                trajectory.observe(t, observation)
                self.trajectories.append(trajectory)

    def add_clusters(self, clusters, tracks, fresh, t, minimum):
        if fresh is None or len(fresh) < 2:
            return
        for trajectory in self.trajectories:
            stamp, last, _ = trajectory.last
            if not trajectory.proved or t - stamp > 0.60:
                continue
            v = trajectory.velocity
            near = fresh[np.hypot(*(fresh[:, :2] - (last + v * (t - stamp))).T) < 0.24]
            if len(near) < 2:
                continue
            pos = near[:, :2].mean(axis=0)
            # Ordinary foreground wins. Don't start a second hypothesis on an existing ID.
            if any(math.dist(c.pos, pos) < 0.60 for c in clusters):
                continue
            if not trajectory.reported and any(math.dist(predict(tr, t), pos) < 0.60
                                               for tr in tracks):
                continue
            n = len(near)
            for old, points in self.frames:
                if old < t:
                    offset = points[:, :2] - (last + v * (old - stamp))
                    n += np.count_nonzero(np.hypot(*offset.T) < 0.24)
            if n < max(MIN_POINTS, minimum):
                continue
            speed = float(near[:, 2].mean())
            clusters.append(Cluster(pos, n, speed, True, speed, slow_velocity=v))
            trajectory.reported = True


class _StopTail:
    def __init__(self, pos):
        self.origin = self.pos = pos
        self.samples = deque(maxlen=16)
        self.slow = 0
        self.doppler = 0.0

    @property
    def last(self):
        return self.samples[-1][0]

    def observe(self, pos, doppler, slow, t):
        self.pos = pos
        self.doppler = doppler
        self.slow += slow
        while len(self.samples) > 1 and t - self.samples[1][0] >= STOP_TAIL_S:
            self.samples.popleft()
        self.samples.append((t, pos))

    def settled(self, quiet, heading):
        stamp, first = self.samples[0]
        if self.last - stamp < STOP_TAIL_S or abs(self.doppler) >= STOP_TAIL_DOPPLER:
            return False
        slow = self.slow >= 2
        if heading is None:
            supported = slow or quiet or math.dist(self.origin, self.pos) >= STOP_TAIL_TRAVEL_M
        else:
            # Offsets from leaked clutter may be compact and slow, but they don't
            # continue a person's approach. Require both cues while the radar moves.
            supported = slow and (quiet or (self.pos - self.origin) @ heading
                                  >= STOP_TAIL_TRAVEL_M * math.hypot(*heading))
        if not supported:
            return False
        return all(math.dist(first, pos) <= STOP_TAIL_SETTLED_M for _, pos in self.samples)

    def hidden_stop(self, static_speed):
        # Hardware can erase the tail before it comes fully to rest. Its last measured
        # motion, not the initial deceleration, must qualify under the ordinary stop rule.
        since = self.last
        first_time, first = self.samples[0]
        if since - first_time < CR_STOP_TAIL_MIN_S or not self.slow:
            return False
        for stamp, pos in reversed(self.samples):
            if since - stamp >= CR_STOP_TAIL_SPEED_S:
                first_time, first = stamp, pos
                break
        travel = static_speed * (since - first_time)
        return math.dist(first, self.pos) <= travel + CR_STOP_TAIL_NOISE_M


class Track:
    def __init__(self, tid, pos, t, fresh=None):
        self.id, self._pos, self.vel = tid, np.array(pos, dtype=float), np.zeros(2)
        self.pos = self._pos  # reported position; detection decisions use _pos
        self.report_vel = self.vel
        self.lag_pos = self._pos    # ordinary age correction; also used by the stop tail
        self.last_fresh = t        # stamp of the last matching cluster with new returns
        # report_doppler_sigma: shadow filter state, never read by detection decisions
        self.shadow_x = self.shadow_P = None
        self.shadow_updates = 0     # Doppler updates the shadow has taken
        self.first, self.last = t, t
        self.last_cluster = t   # weak returns can refresh last, not the cluster match time
        self.slow_refreshes = 0  # weak returns since that cluster, as evidence of slowing
        self.slow_velocity = None  # proof carried by the latest cluster, if any
        self.stationary_at = -math.inf   # latest quiet returns at the last measured position
        self.stationary_since = -math.inf
        self.stop_tail = None
        self.cr_hold_pos = None   # hardware can hide this hold without producing a quiet anchor
        self.hits = deque([True], maxlen=CONFIRM_WINDOW)
        self.fresh_hits = None if fresh is None else deque([fresh], maxlen=FRESH_CONFIRM_WINDOW)
        self.confirmed = False
        self.event = None        # alert number once confirmed
        self.state = 'new'       # new / ack / false_alarm (operator)
        self.n_points = 0
        self.trail = [tuple(pos)]
        self.life = 'moving'     # moving / static (room-mode static hold)
        self.hit_speed = 0.0     # speed estimate at the last update
        self.at_range_exit = False
        # Kalman state x, y, vx, vy (tracker='kalman')
        self.kf_x = np.array([pos[0], pos[1], 0.0, 0.0])
        self.kf_P = None
        self.kf_t = t
        self.origin = np.array(pos, dtype=float)   # where the track started (doppler_check)
        self.last_cluster_pos = self.origin
        self.origin_stamp = self.cluster_stamp = t
        self.wrap_pending = False
        self.hit_vel = np.zeros(2)   # velocity at the last hit; kept while the track is unseen
        self.id_merge_evidence = None
        self.multipath_evidence = None

    def stop_report(self):
        """A held track reports its lag-corrected position; the shadow restarts at the next hit."""
        self.shadow_x = self.shadow_P = None
        self.shadow_updates = 0
        self.pos, self.report_vel = self.lag_pos, self.vel

    def reset_confirmation(self):
        self.wrap_pending = False
        self.hits.clear()
        if self.fresh_hits is not None:
            self.fresh_hits.clear()


class Detector:
    """Feed it radar frames in the map frame; it returns new alerts as tracks get confirmed."""

    def __init__(self, mask, gate=GATE, lost_after=LOST_AFTER, reacquire_s=REACQUIRE_S,
                 reacquire_m=REACQUIRE_M, eps=EPS, max_range=0.0, snr_db=0.0, snr_db_per_m=0.0,
                 min_points_per_m=0.0, min_points_r0=2.0, doppler_k=0.0, tracker='greedy',
                 kf_accel=1.5, kf_meas=0.3, gate_chi2=9.21, absorb_m=0.0, static_hold_s=0.0,
                 static_speed=0.6, static_radius=1.5, new_track_min_points=0, static_doppler=0.0,
                 height_band=True, ghost_filter=False, ghost_ratio=1.0, reacquire_predict_s=0.0,
                 doppler_check_m=0.0, fresh_confirm=False, frame_doppler_comp=False,
                 doppler_assoc_weight=0.0, clutter_map_hits=0.0, kf_meas_angle_deg=0.0,
                 ghost_doppler_match=0.0, id_merge_m=0.0, id_merge_hits=3,
                 id_merge_strength=0.0, ghost_behind_doppler=0.0, id_merge_angle_doppler=0.0,
                 track_refresh_doppler=0.0, kf_max_jump_m=0.0, kf_tentative_jump_m=0.0,
                 clutter_confirm_m=0.0, parked_echo_filter=False, radial_reacquire=False,
                 doppler_period=0.0, kf_doppler_update=0.0, report_doppler_sigma=0.0,
                 ego_doppler_fit=False, b2_velocity=False, adaptive_static_doppler=False,
                 wrap_static_doppler=False, track_refresh_doppler_weak=0.0,
                 parked_slow_mover=False):
        """
        Keyword arguments override the tuning above.

        mask: BackgroundMask, or None for no background removal and no map bounds (real B2 with
        no site map). The real radar is sparser than the simulated one. The room-mode options
        (max_range ... static_radius) are off with their defaults; see the module docstring.
        """
        self.mask = mask
        self.gate, self.lost_after, self.eps = gate, lost_after, eps
        self.reacquire_s, self.reacquire_m = reacquire_s, reacquire_m
        self.max_range, self.snr_db, self.snr_db_per_m = max_range, snr_db, snr_db_per_m
        self.min_points_per_m, self.min_points_r0 = min_points_per_m, min_points_r0
        self.doppler_k, self.tracker, self.absorb_m = doppler_k, tracker, absorb_m
        if tracker == 'kalman':
            _warm_assignment()
        self.kf_accel, self.kf_meas, self.gate_chi2 = kf_accel, kf_meas, gate_chi2
        self.static_hold_s, self.static_speed, self.static_radius = (
            static_hold_s, static_speed, static_radius)
        self.new_track_min_points = new_track_min_points
        self.static_doppler = static_doppler
        self.ego_doppler_fit = ego_doppler_fit
        self.b2_velocity = b2_velocity
        self.adaptive_static_doppler = adaptive_static_doppler and static_doppler > 0
        self.wrap_static_doppler = wrap_static_doppler
        self._previous_ego = None
        self.track_refresh_doppler = track_refresh_doppler
        self._weak_refresh = 0 < track_refresh_doppler_weak < track_refresh_doppler
        self._refresh_floor = (track_refresh_doppler_weak if self._weak_refresh
                               else track_refresh_doppler)
        self._refresh_gap = WEAK_REFRESH_S if self._weak_refresh else TRACK_REFRESH_S
        # False: no Z_MIN..Z_MAX cut. A planar radar (every point at the radar's own height) gains
        # nothing from it, and on the real B2 the odometry z drifts (-0.3 m seen), which put every
        # point below Z_MIN and silently switched detection off.
        self.height_band = height_band
        self.ghost_filter, self.ghost_ratio = ghost_filter, ghost_ratio
        self._resolved_pair_min = (2 * max(new_track_min_points, MIN_POINTS)
                                   if ghost_filter and new_track_min_points > 0 else 0)
        self.radial_reacquire = ghost_filter and radial_reacquire
        self.ghosts_blocked = 0
        self.reacquire_predict_s = reacquire_predict_s
        self.doppler_check_m = doppler_check_m
        self.doppler_period = doppler_period
        self.echoes_blocked = 0
        self.oscillators_blocked = 0
        self.fresh_confirm = fresh_confirm
        self.frame_doppler_comp = frame_doppler_comp
        self.doppler_assoc_weight = doppler_assoc_weight
        self.kf_doppler_update = kf_doppler_update if tracker == 'kalman' else 0.0
        self.report_doppler_sigma = report_doppler_sigma if tracker == 'kalman' else 0.0
        self.store_ground_doppler = frame_doppler_comp or (
            tracker == 'kalman' and (doppler_assoc_weight > 0 or kf_doppler_update > 0
                                     or report_doppler_sigma > 0))
        self.clutter_map_hits = clutter_map_hits
        self.clutter_confirm_m = clutter_confirm_m
        self.parked_echo_filter = parked_echo_filter
        self._radar_moving_at = self._parked_echo_at = -math.inf
        self.kf_meas_angle_deg = kf_meas_angle_deg
        self.kf_max_jump_m = kf_max_jump_m
        self.kf_tentative_jump_m = kf_tentative_jump_m
        self.ghost_doppler_match = ghost_doppler_match
        self._ghost_doppler_hits = {} if ghost_filter and ghost_doppler_match > 0 else None
        self.id_merge_m, self.id_merge_hits = id_merge_m, id_merge_hits
        self.id_merge_strength = id_merge_strength if id_merge_strength > 0 else ID_MERGE_STRENGTH
        self.ghost_behind_doppler = ghost_behind_doppler if ghost_filter else 0.0
        self.id_merge_angle_doppler = id_merge_angle_doppler
        self._multipath = self.ghost_behind_doppler > 0 or id_merge_angle_doppler > 0
        self._pair_clusters = {} if id_merge_m > 0 or self._multipath else None
        self.clutter = OrderedDict()  # cell -> (evidence, last learning time), oldest first
        self._clutter_sweep_frames = 0
        self.needs_sensor_velocity = (static_doppler > 0 or self.store_ground_doppler
                                      or doppler_check_m > 0
                                      or self._ghost_doppler_hits is not None
                                      or self._pair_clusters is not None or parked_echo_filter
                                      or self.radial_reacquire)
        self.frames = deque(maxlen=ACCUM_FRAMES)
        self._clutter_removed = False
        self._parked_slow = (_ParkedSlowMotion()
                             if parked_slow_mover and static_doppler > 0 else None)
        self._gestures = (deque(maxlen=GESTURE_HISTORY_FRAMES)
                          if ghost_filter and static_doppler > 0
                          and new_track_min_points > MIN_POINTS else None)
        self._sparse_walks = (deque(maxlen=CONFIRM_WINDOW) if self._gestures is not None
                              and doppler_check_m > 0 and snr_db > 0 else None)
        self._rotor_frames = deque(maxlen=ACCUM_FRAMES) if self._gestures is not None else None
        self._held_clouds = deque(maxlen=ACCUM_FRAMES) if self._gestures is not None else None
        self.tracks = []
        self.lost = []           # recently lost confirmed tracks (for re-acquisition)
        self.next_id = 1
        self.next_event = 1
        self.clusters = []

    def filter(self, pts, sensor_xy=None, sensor_vel=_EGO_VELOCITY_OMITTED, t=None):
        """
        pts: (N, 5) map-frame xyz + intensity + radar-relative velocity; t: frame time (s), for
        clutter_map_hits.

        Keep raw Doppler for the foreground cloud; retain the compensated values separately
        when a downstream stage needs them.
        """
        sensor_vel = self._ego_velocity(pts, sensor_xy, sensor_vel)
        return self._filter(pts, sensor_xy, sensor_vel, t, keep_slow=False)[0]

    def _ego_velocity(self, pts, sensor_xy, sensor_vel):
        # Keep the no-TF warmup/pose-stall behavior and do not fit position-only clouds.
        if (self.ego_doppler_fit and self.needs_sensor_velocity and sensor_xy is not None
                and sensor_vel is not None and sensor_vel is not _EGO_VELOCITY_OMITTED):
            return refine_ego_velocity(pts, sensor_xy, sensor_vel, self.max_range)
        return sensor_vel

    def _static_cutoff(self, sensor_vel, t):
        """One radial uncertainty bound from heading error and velocity sample age."""
        vx, vy = sensor_vel
        accel = 0.0
        if t is not None:
            previous = self._previous_ego
            if previous is None:
                self._previous_ego = t, vx, vy, 0.0
            else:
                stamp, px, py, accel = previous
                dt = t - stamp
                if dt >= EGO_ACCEL_MIN_DT_S:
                    # Beyond 0.25 s the old velocity says nothing about the current ramp.
                    accel = math.hypot(vx - px, vy - py) / dt if dt <= 0.25 else 0.0
                    self._previous_ego = t, vx, vy, accel
        # The antenna speed and acceleration already include the yaw lever arm. About ten
        # degrees of ray/alignment uncertainty and 40 ms of residual velocity timing error.
        uncertainty = math.hypot(EGO_RADIAL_ALIGNMENT * math.hypot(vx, vy), 0.04 * accel)
        return max(self.static_doppler, uncertainty)

    def _filter(self, pts, sensor_xy, sensor_vel, t, keep_slow, observe_stops=False,
                observe_samples=False, clutter_removed=False, parked_cr=False):
        cutoff = self.static_doppler
        if (self.adaptive_static_doppler and sensor_vel is not None
                and sensor_vel is not _EGO_VELOCITY_OMITTED):
            cutoff = self._static_cutoff(sensor_vel, t)
        if parked_cr:
            cutoff = CR_STATIC_DOPPLER
        if not clutter_removed and self.clutter and t is not None:
            self._clutter_sweep_frames += 1
            if self._clutter_sweep_frames >= CLUTTER_SWEEP_FRAMES:
                self._clutter_sweep_frames = 0
                self._prune_clutter(t)
        if len(pts) == 0:
            return ForegroundFrame(pts, stamp=t), None, None
        if sensor_vel is _EGO_VELOCITY_OMITTED:
            sensor_vel = None
        elif sensor_vel is None and self.static_doppler > 0:
            # Do not let unfiltered clutter enter the accumulator while TF is warming up.
            return ForegroundFrame(pts[:0], stamp=t), None, None
        if self.height_band:
            pts = pts[(pts[:, 2] > Z_MIN) & (pts[:, 2] < Z_MAX)]
        if self.mask is not None:
            pts = pts[~self.mask.is_background(pts[:, :2])]
        if sensor_xy is not None and len(pts) and (self.max_range > 0 or self.snr_db > 0):
            r = np.hypot(pts[:, 0] - sensor_xy[0], pts[:, 1] - sensor_xy[1])
            keep = np.ones(len(pts), dtype=bool)
            if self.max_range > 0:
                keep &= r <= self.max_range
            if self.snr_db > 0:
                keep &= pts[:, I_COL] >= self.snr_db - self.snr_db_per_m * r
            pts = pts[keep]
        corrected = slow_returns = samples = None
        if ((self.static_doppler > 0 or self.store_ground_doppler) and len(pts)
                and sensor_xy is not None and sensor_vel is not None):
            corrected = ground_doppler(pts, sensor_xy, sensor_vel)
            if observe_samples:
                samples = pts, corrected
            if cutoff > 0:
                speed = np.abs(corrected)
                if (self.wrap_static_doppler and self.doppler_period > 0
                        and math.hypot(*sensor_vel) >= self.doppler_period / 2 - cutoff):
                    # Fold only residuals consistent with static returns, including those
                    # that crossed Nyquist more than once. Leave mover Dopplers unchanged.
                    indices = np.flatnonzero(speed > self.doppler_period - cutoff)
                    hi = corrected[indices]
                    folded = hi - self.doppler_period * np.rint(hi / self.doppler_period)
                    folded_speed = np.abs(folded)
                    static = folded_speed < cutoff
                    indices = indices[static]
                    corrected[indices] = folded[static]
                    speed[indices] = folded_speed[static]
                keep = speed >= cutoff
                if keep_slow:
                    self._retain_crossing_returns(pts, corrected, sensor_xy, t, keep)
                slow = (speed >= self._refresh_floor) & ~keep if keep_slow else None
                if self.clutter_map_hits > 0 and t is not None:
                    if observe_stops and not parked_cr:
                        self._observe_stationary(pts, speed, t)
                    if not clutter_removed:
                        self.learn_clutter(pts[~keep], t)
                    if self.clutter and math.hypot(*sensor_vel) >= CLUTTER_MIN_SPEED:
                        moving = keep if slow is None else keep | slow
                        if moving.any():
                            clear = ~self.in_clutter(pts[moving], t)
                            keep[moving] &= clear
                            if slow is not None:
                                slow[moving] &= clear
                if slow is not None and np.count_nonzero(slow) >= 2:
                    slow_returns = pts[slow, :2], corrected[slow]
                pts = pts[keep]
                corrected = corrected[keep] if self.store_ground_doppler else None
        frame = ForegroundFrame(pts, corrected if self.store_ground_doppler else None, t)
        return frame, slow_returns, samples

    def _retain_crossing_returns(self, pts, doppler, sensor_xy, t, keep):
        """Keep fresh body returns through a predicted transient Doppler null."""
        for tr in self.tracks:
            gap = t - tr.last_cluster
            if (not tr.confirmed or tr.life != 'moving' or gap > TRANSVERSE_MATCH_S
                    or tr.hit_speed <= self.static_speed + self.static_doppler
                    or sum(tr.hits) < CONFIRM_HITS):
                continue
            predicted = tr._pos + gap * tr.hit_vel
            ray = predicted - sensor_xy[:2]
            r = math.hypot(*ray)
            if r == 0 or r >= TRANSVERSE_MAX_RANGE:
                continue
            radial = float(ray @ tr.hit_vel) / r
            if abs(radial) >= self.static_doppler:
                continue
            in_direction = doppler * math.copysign(1.0, radial) >= STATIC_ANCHOR_DOPPLER
            near = np.hypot(pts[:, 0] - predicted[0], pts[:, 1] - predicted[1])
            support = in_direction & (near < TRANSVERSE_MATCH_M) & ~keep
            if np.count_nonzero(support) >= 2:
                keep |= support  # one slow glint cannot move an established track

    def _observe_stationary(self, pts, speed, t):
        """Look for quiet returns after a confirmed walker stops."""
        xy = None
        for tr in self.tracks:
            gap = t - tr.last_cluster
            if not tr.confirmed or gap <= COAST_S:
                continue
            # A proved sub-cutoff walker can stop without ever generating weak refreshes
            # or reaching the speed required by the ordinary stop observations.
            if tr.slow_velocity is not None:
                radius, minimum = STATIC_ANCHOR_M, MIN_POINTS
            elif tr.hit_speed < self.static_doppler:
                continue
            elif tr.slow_refreshes >= 2:
                radius, minimum = STATIC_ANCHOR_M, MIN_POINTS
            elif ((tr.life == 'static' or gap <= SPARSE_STOP_LAG_S)
                  and tr.last_cluster - tr.first >= SPARSE_STOP_S
                  and self.static_speed <= tr.hit_speed
                  <= self.static_speed + self.static_doppler):
                radius, minimum = SPARSE_STOP_M, SPARSE_STOP_POINTS
            else:
                continue
            if xy is None:
                xy = pts[speed < STATIC_ANCHOR_DOPPLER, :2]
            if len(xy) < minimum:
                continue
            near = np.hypot(xy[:, 0] - tr._pos[0], xy[:, 1] - tr._pos[1]) < radius
            if np.count_nonzero(near) < minimum:
                continue
            count = 0
            for x, y in xy[near]:
                cell = math.floor(x / CLUTTER_CELL_M), math.floor(y / CLUTTER_CELL_M)
                if self.clutter_value(cell, t) < self.clutter_map_hits:
                    count += 1
                    if count >= minimum:
                        if t - tr.stationary_at > COAST_S / 2.0:
                            tr.stationary_since = t
                        tr.stationary_at = t
                        break

    def clutter_value(self, cell, t):
        value = self.clutter.get(cell)
        if value is None:
            return 0.0
        score, stamp = value
        return score * math.exp(-(t - stamp) / CLUTTER_TAU_S)

    def _prune_clutter(self, t):
        # The cap bounds any newer evidence too. Expire only when even a capped cell
        # cannot trigger either gate and its residue would round away on the next +1.
        cutoff = min(math.ulp(1.0) / 2, self.clutter_map_hits, CLUTTER_CONFIRM_HITS)
        while self.clutter:
            _, stamp = next(iter(self.clutter.values()))
            if CLUTTER_MAX_SCORE * math.exp(-(t - stamp) / CLUTTER_TAU_S) >= cutoff:
                break
            self.clutter.popitem(last=False)

    def learn_clutter(self, static, t):
        """
        Static returns add evidence to their map cells, unless they are near a confirmed or a
        recently lost person (someone who stopped must not become furniture).
        """
        if not len(static):
            return
        far = np.ones(len(static), dtype=bool)
        for tr in chain((tr for tr in self.tracks if tr.confirmed), (tr for tr, _ in self.lost)):
            far &= np.hypot(static[:, 0] - tr._pos[0], static[:, 1] - tr._pos[1]) > \
                CLUTTER_LEARN_CLEAR_M
        cells = np.floor(static[far, :2] / CLUTTER_CELL_M).astype(int)
        for cell in {tuple(c) for c in cells.tolist()}:
            self.clutter[cell] = (min(self.clutter_value(cell, t) + 1.0, CLUTTER_MAX_SCORE), t)
            self.clutter.move_to_end(cell)

    def in_clutter(self, pts, t):
        """True for returns in a learned clutter cell and outside track protection."""
        cells = np.floor(pts[:, :2] / CLUTTER_CELL_M).astype(int)
        out = np.array([self.clutter_value(tuple(c), t) >= self.clutter_map_hits
                        for c in cells.tolist()], dtype=bool)
        active = ((tr, t - tr.last_cluster <= CLUTTER_FRESH_PROTECT_S)
                  for tr in self.tracks if tr.confirmed)
        for tr, fresh in chain(active, ((tr, False) for tr, _ in self.lost)):
            if not out.any():
                break
            radius = CLUTTER_FRESH_PROTECT_M if fresh else CLUTTER_PROTECT_M
            out &= np.hypot(pts[:, 0] - tr._pos[0], pts[:, 1] - tr._pos[1]) >= radius
        return out

    def accumulated_doppler(self, count):
        """Align corrected values with the accumulated points; NaN means unavailable."""
        if not any(frame.compensated is not None for frame in self.frames):
            return None
        speeds = np.empty(count)
        start = 0
        for frame in self.frames:
            end = start + len(frame.points)
            speeds[start:end] = np.nan if frame.compensated is None else frame.compensated
            start = end
        return speeds

    def cluster(self, acc, sensor_xy=None, fresh_start=None, ground=None, *, t=None, ages=()):
        """DBSCAN over the merged frames; rows from fresh_start onward are from this frame."""
        if len(acc) == 0:
            return []
        feats = acc[:, :2]
        use_ground = self.frame_doppler_comp and ground is not None and np.isfinite(ground).all()
        # With incomplete compensation, use positions rather than mixing velocity references.
        k = self.doppler_k if not self.frame_doppler_comp or use_ground else 0.0
        if k > 0:
            speeds = ground if use_ground else acc[:, V_COL]
            feats = np.column_stack([feats, k * speeds])
        labels = _radar_labels(feats, self.eps)
        clusters = []
        for c in range(labels.max() + 1 if len(labels) else 0):
            members = labels == c
            sel = acc[members]
            pos = sel[:, :2].mean(0)
            if self.min_points_per_m and sensor_xy is not None:
                r = np.hypot(pos[0] - sensor_xy[0], pos[1] - sensor_xy[1])
                if len(sel) < MIN_POINTS + self.min_points_per_m * (r - self.min_points_r0):
                    continue
            fresh = fresh_start is not None and bool(members[fresh_start:].any())
            mean_ground = None
            if ground is not None and (use_ground or self.doppler_assoc_weight > 0
                                       or self.kf_doppler_update > 0
                                       or self.report_doppler_sigma > 0):
                mean = float(ground[members].mean())
                if math.isfinite(mean):
                    mean_ground = mean
            mean_vr = mean_ground if use_ground else float(sel[:, V_COL].mean())
            lead = centroid_age = 0.0
            # DBSCAN can also chain a body and its reflection into one diffuse blob.
            if ages:
                compact = math.hypot(*np.ptp(sel[:, :2], axis=0)) <= REPORT_MAX_SPAN_M
                if compact or (self.doppler_period > 0 and self.doppler_check_m > 0):
                    for rows, dt in ages:
                        count = np.count_nonzero(members[rows])
                        centroid_age += dt * count
                        if compact:
                            lead += min(dt, REPORT_MAX_LEAD_S) * count
                    centroid_age /= len(sel)
                    lead /= len(sel)
            clusters.append(Cluster(pos, len(sel), mean_vr, fresh, mean_ground, lead,
                                    centroid_age))
        # A body often splits into close blobs, but two well-supported blobs can be two people.
        if self.absorb_m > 0:
            incumbents = ()
            if len(clusters) > 1 and self._resolved_pair_min and t is not None:
                incumbents = tuple(tr for tr in self.tracks if tr.confirmed
                                   and t - tr.last_cluster <= COAST_S)
            clusters = merge_close(clusters, self.absorb_m, k, pair_min=self._resolved_pair_min,
                                   incumbents=incumbents)
        return clusters

    def update(self, pts_map, t, sensor_xy=None, sensor_vel=_EGO_VELOCITY_OMITTED, *,
               clutter_removed=False):
        """
        Returns a list of Track objects that were confirmed in this update (one alert each).

        pts_map: (N, 3) xyz, (N, 4) xyz + intensity, or (N, 5) xyz + intensity + velocity in the
        map frame; sensor_xy: radar position in the map (needed by the range-dependent options);
        sensor_vel: map-frame radar velocity for Doppler compensation. Omit it for position-only
        callers; explicitly pass None when Doppler is present but ego velocity is not yet known.
        clutter_removed: the radar confirms hardware static clutter removal for this frame.
        """
        pts = np.asarray(pts_map, dtype=float)
        if pts.ndim != 2 or len(pts) == 0:
            pts = np.zeros((0, 5))
        elif pts.shape[1] < 5:   # no measured radial velocity
            pts = np.column_stack([pts, np.zeros((len(pts), 5 - pts.shape[1]))])
            sensor_vel = _EGO_VELOCITY_OMITTED
        elif clutter_removed and (sensor_xy is None or sensor_vel is _EGO_VELOCITY_OMITTED):
            # A tagged Doppler cloud needs both an antenna position and velocity to compensate.
            sensor_vel = None
        if self.frames and (clutter_removed != self._clutter_removed
                            or t < self.frames[-1].stamp):
            # The next cloud can have very different quiet returns. Do not combine their
            # stop evidence or let one mode's missing housing returns prove a rotor in another.
            if self._held_clouds:
                self._held_clouds.clear()
            for tr in self.tracks:
                tr.stop_tail = None
                tr.slow_refreshes = 0
                tr.stationary_at = tr.stationary_since = -math.inf
        self._clutter_removed = clutter_removed
        # Trust the pose-derived motion, not a velocity fit that expects static radar returns.
        parked_cr = (clutter_removed and sensor_xy is not None and sensor_vel is not None
                     and sensor_vel is not _EGO_VELOCITY_OMITTED
                     and math.hypot(*sensor_vel) < PARKED_SPEED)
        if not parked_cr:
            sensor_vel = self._ego_velocity(pts, sensor_xy, sensor_vel)
        if self.lost:
            self.lost = [(tr, tl) for tr, tl in self.lost if t - tl < self.reacquire_s]
        keep_slow = (not parked_cr and 0 < self.track_refresh_doppler < self.static_doppler
                     and any(tr.confirmed and t - tr.last_cluster <= self._refresh_gap
                             for tr in self.tracks))
        observe_gestures = (self._gestures is not None
                            and (not self._gestures or t > self._gestures[-1][0]))
        # The slow-motion proof is an off-frame fallback, not a second path to a CR-on alert.
        # Disarm it on confirmed-on frames so evidence never bridges a hardware mode change.
        observe_slow = (self._parked_slow is not None and self._parked_slow.armed(
            sensor_xy, None if clutter_removed else sensor_vel, t))
        rotor_frames = self._rotor_frames
        radar_speed = (math.hypot(*sensor_vel) if sensor_vel is not None
                       and sensor_vel is not _EGO_VELOCITY_OMITTED else 0.0)
        observe_rotor = (rotor_frames is not None and not clutter_removed and sensor_xy is not None
                         and radar_speed >= CLUTTER_MIN_SPEED)
        # A held person is not resumed by a rotor's returns, parked or walking.
        observe_held = any(tr.life == 'static' for tr in self.tracks)
        observe_tail = keep_slow or (parked_cr and 0 < self.track_refresh_doppler
                                     < self.static_doppler)
        frame, slow_returns, samples = self._filter(
            pts, sensor_xy, sensor_vel, t, keep_slow, observe_stops=self.static_hold_s > 0,
            observe_samples=(observe_gestures or observe_slow or observe_rotor or observe_held
                             or (observe_tail and self.static_hold_s > 0)),
            clutter_removed=clutter_removed, parked_cr=parked_cr)
        if observe_rotor:
            _remember_cloud(rotor_frames, t, samples, sensor_xy)
        elif rotor_frames:
            rotor_frames.clear()
        held_clouds = self._held_clouds
        if (held_clouds is not None and samples is not None
                and (observe_held or (observe_tail and self.static_hold_s > 0 and self.tracks))):
            _remember_cloud(held_clouds, t, samples, sensor_xy)
        elif held_clouds:
            held_clouds.clear()
        gesture_points = samples if observe_gestures else None
        if sensor_vel is _EGO_VELOCITY_OMITTED:
            sensor_vel = None
        parked, id_merge_m = False, self.id_merge_m
        if self.parked_echo_filter:
            if sensor_vel is None or math.hypot(*sensor_vel) >= PARKED_SPEED:
                self._radar_moving_at = t
            elif sensor_xy is not None and t - self._radar_moving_at >= PARKED_SETTLE_S:
                parked = True
                # Related echoes can recur during the same interval that a lost ID could be
                # reused. Do not widen merging for an ordinary scene or while the radar moves.
                if (id_merge_m > 0
                        and t - self._parked_echo_at <= self.lost_after + self.reacquire_s):
                    id_merge_m = max(id_merge_m, PARKED_ECHO_MERGE_M)
        self.frames.append(frame)
        acc = np.vstack([f.points for f in self.frames])
        ground = self.accumulated_doppler(len(acc)) if self.store_ground_doppler else None
        fresh_start = len(acc) - len(frame.points)
        ages = []
        start = 0
        for older in self.frames:
            end = start + len(older.points)
            if end > start and older.stamp < t:
                ages.append((slice(start, end), t - older.stamp))
            start = end
        clusters = self.cluster(acc, sensor_xy, fresh_start, ground, t=t, ages=ages)
        if observe_slow:
            fresh = self._parked_slow.observe(samples, t, self.static_doppler)
            self._parked_slow.add_clusters(clusters, self.tracks, fresh, t,
                                           self.new_track_min_points)
        self.clusters = clusters

        sparse_walks = ()
        if (self._sparse_walks is not None and sensor_xy is not None and sensor_vel is not None
                and (not self._sparse_walks or t > self._sparse_walks[-1][0])):
            sparse_walks = self._sparse_walk_votes(
                clusters, frame.points, sensor_xy, sensor_vel, t)
        held_rotor = None
        if observe_held and held_clouds:
            rotor_clusters = {}

            def held_rotor(ci):
                if ci not in rotor_clusters:
                    rotor_clusters[ci] = self._held_rotor_at(clusters[ci].pos, clutter_removed)
                return rotor_clusters[ci]

        if self.tracker == 'kalman':
            used_t, used_c = self.associate_kalman(clusters, t, sensor_xy, sensor_vel=sensor_vel,
                                                   held_rotor=held_rotor)
        else:
            used_t, used_c = self.associate_greedy(clusters, t, held_rotor=held_rotor)
        if self._pair_clusters is not None:
            self._record_track_pairs(sensor_xy, sensor_vel, id_merge_m)
            self._pair_clusters.clear()
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.hits.append(False)
                if tr.fresh_hits is not None:
                    tr.fresh_hits.append(False)
        gesture_hits, motion_seeds = [], []
        if self._gestures is not None:
            while self._gestures and t - self._gestures[0][0] > GESTURE_WINDOW_S:
                self._gestures.popleft()
        for ci, cluster in enumerate(clusters):
            if ci in used_c:
                continue
            self._seed_cluster(cluster, t, sparse_walk=ci in sparse_walks)
        if gesture_points is not None:
            # Rapid sign changes split hand returns in Doppler; neither side may form a
            # DBSCAN cluster. Vote with the fresh pairs before the clutter map removes them.
            for pos, sign, n in self._fresh_gestures(*gesture_points):
                if (any(math.dist(pos, center) < GESTURE_RADIUS_M for center, _ in gesture_hits)
                        or any(math.dist(pos, c.pos) < GESTURE_RADIUS_M
                               and c.n >= self.new_track_min_points for c in clusters)
                        or any(self._absorbs(o, pos, n, t) for o in self.tracks if o.confirmed)):
                    continue
                gesture_hits.append((pos, sign))
                if self._gesture_repeats(pos, sign):
                    tr = Track(None, pos, t, True if self.fresh_confirm else None)
                    tr.n_points = n
                    motion_seeds.append(tr)
                    self.tracks.append(tr)

        alive = []
        for tr in self.tracks:
            age = t - tr.last
            if self.static_hold_s > 0 and tr.confirmed and tr.life == 'moving':
                coasting = t - tr.last_cluster > COAST_S
                quiet = coasting and self._observed_stop(tr, t)
                anchor = (self._tail_stop(tr, samples, t, clutter_removed, quiet,
                                          radar_speed < PARKED_SPEED)
                          if observe_tail and not tr.at_range_exit
                          and (clutter_removed or tr.hit_speed >= self.static_speed) else None)
                if anchor is not None and held_clouds and self._held_rotor_at(
                        anchor, clutter_removed):
                    # A stop tail can pick up the housing before this track is marked static.
                    # Keep the last person position instead of moving the hold onto the vent.
                    anchor = None
                    tr.stop_tail = None
                if coasting and (anchor is not None or tr.hit_speed < self.static_speed or quiet):
                    # stopped: clutter removal hides a still person, so hold them in place
                    tr.life = 'static'
                    tr.vel = np.zeros(2)
                    tr.kf_x[2:] = 0.0
                    if anchor is not None:
                        tr._pos = tr.lag_pos = anchor
                        tr.kf_x[:2] = anchor
                        tr.last = max(tr.last, tr.stop_tail.last)
                        age = t - tr.last
                    tr.stop_tail = None
                    tr.stop_report()
            if parked_cr and tr.life == 'static' and t - tr.last_fresh >= CR_HOLD_ANCHOR_S:
                tr.cr_hold_pos = tr._pos
            if age <= self.lost_after or (tr.life == 'static' and age <= self.static_hold_s):
                alive.append(tr)
            elif tr.confirmed and self.reacquire_s > 0:
                self.lost.append((tr, t))
        self.tracks = alive

        doppler_since = (t - GHOST_DOPPLER_WINDOW_S if self._ghost_doppler_hits is not None
                         and sensor_xy is not None and sensor_vel is not None else None)
        radial_reacquire = (self.radial_reacquire and sensor_vel is not None
                            and math.hypot(*sensor_vel) <= RADIAL_REACQUIRE_SPEED)
        confirmed = []
        # strongest first: when a person and their echoes become ready in the same update (at
        # start-up, or when they appear together), the person is confirmed before the weaker
        # echoes are checked against them by the ghost filter
        order = (sorted(self.tracks, key=lambda tr: -tr.n_points) if self.ghost_filter
                 else list(self.tracks) if rotor_frames else self.tracks)

        def drop_rotor(tr):
            """Discard a candidate born of a rotor; the person its cluster now holds may seed."""
            self.oscillators_blocked += 1
            self.tracks.remove(tr)
            if tr.last_fresh != t:
                return
            for ci, cluster in enumerate(clusters):
                if ci in used_c and cluster.pos is tr.last_cluster_pos:
                    used_c.remove(ci)
                    seed = self._seed_cluster(cluster, t, sparse_walk=ci in sparse_walks)
                    if seed is not None and ci in sparse_walks:
                        motion_seeds.append(seed)
                        order.append(seed)
                    return

        for tr in order:
            if tr.confirmed:
                continue
            if tr.wrap_pending and (tr.last_fresh != t or sensor_vel is None or sensor_xy is None):
                # An old cloud sliding out of the window can move the centroid even
                # with no new observation. It cannot resolve the sign contradiction.
                if t - tr.first >= DOPPLER_WRAP_OBSERVE_S:
                    self.echoes_blocked += 1
                    tr.reset_confirmation()
                continue
            if doppler_since is not None and tr.last == t:
                self._record_ghost_doppler(tr, acc, sensor_xy, sensor_vel, ground, t)
            motion_proven = tr in motion_seeds or (
                tr.last == t and any(math.dist(tr._pos, clusters[ci].pos) < GESTURE_RADIUS_M
                                     for ci in sparse_walks))
            if motion_proven or sum(tr.hits) >= CONFIRM_HITS:
                if (not motion_proven and tr.fresh_hits is not None
                        and sum(tr.fresh_hits) < FRESH_CONFIRM_HITS):
                    continue
                if (not motion_proven and tr.n_points < self.new_track_min_points
                        and tr.last_fresh != t and sensor_vel is not None
                        and math.hypot(*sensor_vel) >= CLUTTER_MIN_SPEED):
                    # A weak blob's old returns can earn several votes in overlapping windows
                    # while the radar moves. Wait for fresh support before raising an alert.
                    continue
                if (parked_cr and not motion_proven and self.static_doppler > 0
                        and self.snr_db > 0
                        and not self._cr_confirmation_support(tr, acc, sensor_xy,
                                                              sensor_vel, ground)):
                    continue
                held = (self._held_return(tr, t, sensor_xy)
                        if radial_reacquire and tr.last_fresh == t and sensor_xy is not None
                        else None)
                if self.ghost_filter and sensor_xy is not None and (
                        self.is_ghost(tr, sensor_xy, doppler_since, radial_reacquire
                                      and tr.last == t, held=held, parked_cr=parked_cr)
                        or (self.ghost_behind_doppler > 0 and self._multipath_partner(
                            tr, t, 'behind', MULTIPATH_BEHIND_HITS))):
                    self.ghosts_blocked += 1
                    tr.reset_confirmation()
                    continue
                # A return inheriting a held ID need not agree with an unrelated
                # tentative track's displacement from its distant seed.
                against_doppler = (
                    self.doppler_check_m > 0
                    and (held is None or math.dist(held._pos, tr.origin) < self.static_radius)
                    and self.moves_against_doppler(tr, acc, sensor_xy, sensor_vel, ground))
                if against_doppler and self._wrap_unobserved(tr, sensor_vel):
                    # Keep the hits only while waiting for a fresh, longer baseline.
                    tr.wrap_pending = True
                    continue
                if (against_doppler
                        or (self.clutter_confirm_m > 0 and self._clutter_conflicts_with_motion(
                            tr, acc, sensor_xy, sensor_vel, ground, t))):
                    self.echoes_blocked += 1
                    tr.reset_confirmation()
                    continue
                if rotor_frames and self._walking_oscillator(tr, sensor_xy):
                    drop_rotor(tr)
                    continue
                if (not motion_proven
                        and self._stationary_oscillator(tr, acc, sensor_xy, sensor_vel, ground)):
                    self.oscillators_blocked += 1
                    tr.reset_confirmation()
                    continue
                if (parked and self.next_event == 1 and tr.last - tr.first < PARKED_ECHO_OBSERVE_S
                        and math.dist(tr.origin, sensor_xy[:2]) >= PARKED_ECHO_RANGE_M):
                    # An isolated reflection can arrive before the direct return is in view.
                    self._parked_echo_at = t
                    tr.reset_confirmation()
                    continue
                tr.confirmed = True
                tr.wrap_pending = False
                tr.fresh_hits = None
                old = held
                if old is not None:
                    self.tracks.remove(old)
                else:
                    old = self.reacquire(tr, t, sensor_xy, radial_reacquire=radial_reacquire,
                                         radar_moving=radar_speed >= CLUTTER_MIN_SPEED)
                if tr.id_merge_evidence is not None:
                    if old is None:
                        old = self._id_merge_incumbent(tr, t, id_merge_m)
                    tr.id_merge_evidence = None
                if old is None and self.id_merge_angle_doppler > 0:
                    old = self._multipath_partner(tr, t, 'angle', MULTIPATH_ANGLE_HITS)
                tr.multipath_evidence = None
                # Same person seen again or split into two hypotheses: keep ID, no new alert.
                if old is not None:
                    tr.id, tr.event, tr.state, tr.first = old.id, old.event, old.state, old.first
                    tr.trail = (old.trail + tr.trail)[-15:]
                    continue
                tr.id = 'P%d' % self.next_id
                tr.event = self.next_event
                self.next_id += 1
                self.next_event += 1
                confirmed.append(tr)
        if gesture_hits:
            self._gestures.append((t, gesture_hits))
        if self._ghost_doppler_hits:
            active = set(self.tracks)
            for pair, (_, newest) in list(self._ghost_doppler_hits.items()):
                candidate, partner = pair
                if (candidate.confirmed or candidate not in active or partner not in active
                        or t - newest > GHOST_DOPPLER_WINDOW_S):
                    del self._ghost_doppler_hits[pair]
        if slow_returns is not None:
            self._refresh_tracks(*slow_returns, t)
        return confirmed

    def _seed_cluster(self, cluster, t, *, sparse_walk):
        pos, n = cluster.pos, cluster.n
        if self.absorb_m > 0 and any(
                o.confirmed and self._absorbs(
                    o, pos, n, t, slow_path=cluster.slow_velocity is not None)
                for o in self.tracks):
            return None   # another blob of a person already tracked
        if n < self.new_track_min_points and (self._gestures is None or not sparse_walk):
            return None
        tr = Track(None, pos, t, cluster.fresh if self.fresh_confirm else None)
        tr.n_points = n
        tr.slow_velocity = cluster.slow_velocity
        tr.origin_stamp = tr.cluster_stamp = t - cluster.centroid_age
        if self.tracker == 'kalman':
            tr.kf_P = np.diag([self.kf_meas ** 2, self.kf_meas ** 2, 1.0, 1.0])
        self.tracks.append(tr)
        return tr

    def _cr_confirmation_support(self, tr, acc, sensor_xy, sensor_vel, ground):
        """Weak sub-cutoff glints alone (for example a curtain) cannot start a person."""
        rows, speeds = self._near_ground_speeds(tr._pos, acc, sensor_xy, sensor_vel, ground,
                                                DOPPLER_NEAR_M)
        if np.count_nonzero(np.abs(speeds) >= self.static_doppler) >= self.new_track_min_points:
            return True
        r = math.dist(tr._pos, sensor_xy[:2])
        floor = self.snr_db - self.snr_db_per_m * r
        strong = acc[rows, I_COL] >= floor + CR_SLOW_SNR_MARGIN_DB
        # Sparse walkers and fidgets do not need to travel to alert, but most of their
        # nearby glints must be clearly above the noise gate when their Doppler is also low.
        return np.count_nonzero(strong) >= max(MIN_POINTS, len(rows) // 2 + 1)

    def _tail_stop(self, tr, samples, t, clutter_removed, quiet, parked):
        """Recover a measured stop after ordinary foreground hits cease."""
        gap = t - tr.last_fresh
        if gap == 0 and not clutter_removed:
            tr.stop_tail = None
            return None
        if gap > self._refresh_gap:
            return None
        tail = tr.stop_tail
        tail_age = t - tail.last if tail is not None else math.inf
        continuous = tail_age <= STOP_TAIL_GAP_S
        if samples is not None and (continuous or gap <= STOP_TAIL_START_S):
            center = tail.pos if continuous else tr.lag_pos
            radius = (STOP_TAIL_COMPACT_M + self.static_speed * tail_age
                      if continuous else STOP_TAIL_RADIUS_M)
            minimum = WEAK_REFRESH_POINTS if clutter_removed else MIN_POINTS
            body = self._stop_body(*samples, center, radius, minimum, t)
            if body is not None:
                pos, doppler = body
                floor = self._refresh_floor
                slow = (np.count_nonzero(doppler >= floor) >= WEAK_REFRESH_POINTS
                        or np.count_nonzero(doppler <= -floor) >= WEAK_REFRESH_POINTS)
                if continuous or slow or not clutter_removed:
                    # With hardware removal, don't start on leaked wall returns.
                    if not continuous:
                        tr.stop_tail = tail = _StopTail(pos)
                    tail.observe(pos, float(np.median(doppler)), slow, t)
        if tail is None or t - tr.last_cluster <= COAST_S:
            return None
        since = tail.last
        # With hardware removal, the final one-bin body returns are all we may see.
        if not clutter_removed and since != t:
            return None
        if ((since == t and tail.settled(quiet, None if parked else tr.hit_vel))
                or (clutter_removed and t - since <= COAST_S + STOP_TAIL_START_S
                    and tail.hidden_stop(self.static_speed))):
            if not any(other is not tr and other.confirmed
                       and t - other.last_fresh <= COAST_S
                       and math.dist(tail.pos, other._pos) < TRACK_REFRESH_M
                       for other in self.tracks):
                return tail.pos
        return None

    def _stop_body(self, points, ground, center, radius, minimum, t):
        near = ((np.abs(ground) < self.static_doppler)
                & (np.hypot(points[:, 0] - center[0], points[:, 1] - center[1]) < radius))
        if np.count_nonzero(near) < minimum:
            return None
        body, doppler = points[near], ground[near]
        if self.clutter:
            clear = ~self.in_clutter(body, t)
            if np.count_nonzero(clear) < minimum:
                return None
            body, doppler = body[clear], doppler[clear]
        pos = np.median(body[:, :2], axis=0)
        compact = np.hypot(body[:, 0] - pos[0], body[:, 1] - pos[1]) < STOP_TAIL_COMPACT_M
        if np.count_nonzero(compact) >= minimum:
            return pos, doppler[compact]
        return None

    def _observed_stop(self, tr, t):
        """A quiet return can confirm a stop even when the last measured speed is too high."""
        if tr.stationary_at != t:
            return False
        elapsed = t - tr.stationary_since
        if tr.slow_refreshes >= 2:
            # A settled quiet return can outweigh stale speed after a measured slowdown.
            return elapsed >= (COAST_S if tr.hit_speed < self.static_speed + STATIC_ANCHOR_DOPPLER
                               else SPARSE_STOP_S)
        return elapsed >= SPARSE_STOP_S

    def _sparse_walk_votes(self, clusters, foreground, sensor_xy, sensor_vel, t):
        """Observe weak moving returns without competing with established track associations."""
        votes, proven = [], set()
        for i, cluster in enumerate(clusters):
            if not cluster.fresh:
                continue
            pos = cluster.pos
            ray = pos - sensor_xy[:2]
            distance = math.hypot(*ray)
            radius = max(self.id_merge_m, self.absorb_m)
            if (not distance or any(tr.confirmed and math.dist(pos, tr._pos) < radius
                                    for tr in self.tracks)
                    or any(c is not cluster and c.n >= self.new_track_min_points
                           and math.dist(pos, c.pos) < radius for c in clusters)):
                continue
            near = np.hypot(foreground[:, 0] - pos[0], foreground[:, 1] - pos[1])
            points = foreground[near < GESTURE_RADIUS_M]
            if len(points) < 2:
                continue
            floor = self.snr_db - self.snr_db_per_m * distance
            if np.median(points[:, I_COL]) > floor + SPARSE_WALK_SNR_MARGIN_DB:
                continue
            speeds = ground_doppler(points, sensor_xy, sensor_vel)
            sign = 1 if speeds[0] > 0 else -1
            if not (sign * speeds >= self.static_doppler).all():
                continue
            center = points[:, :2].mean(axis=0)
            votes.append((center, sign, cluster.n < self.new_track_min_points))
            support, moved, weak = 1, False, False
            latest = center
            for stamp, prior in reversed(self._sparse_walks):
                if t - stamp > SPARSE_WALK_S:
                    break
                for earlier, direction, was_weak in prior:
                    if direction == sign and math.dist(earlier, latest) < GESTURE_RADIUS_M:
                        support += 1
                        weak |= was_weak
                        moved |= sign * (center - earlier) @ ray >= self.doppler_check_m * distance
                        latest = earlier
                        break
            if weak and moved and support >= FRESH_CONFIRM_HITS:
                proven.add(i)
        self._sparse_walks.append((t, votes))
        return proven

    def _fresh_gestures(self, pts, doppler):
        if len(pts) < MIN_POINTS:
            return
        speed = np.abs(doppler)
        quiet = speed < STATIC_ANCHOR_DOPPLER
        if np.count_nonzero(quiet) < GESTURE_QUIET_POINTS:
            return
        strong = speed >= GESTURE_DOPPLER
        if np.count_nonzero(strong) < 2:
            return
        quiet_xy, strong_xy = pts[quiet, :2], pts[strong, :2]
        strong_forward = doppler[strong] > 0
        labels = _radar_labels(strong_xy, GESTURE_RADIUS_M, min_points=2)
        for label in range(labels.max() + 1):
            hits = strong_xy[labels == label]
            if len(hits) >= self.new_track_min_points:
                continue
            x, y = center = hits.mean(axis=0)
            nearby = np.hypot(strong_xy[:, 0] - x, strong_xy[:, 1] - y) < GESTURE_RADIUS_M
            n = np.count_nonzero(nearby)
            if n < 2:
                continue
            forward = np.count_nonzero(nearby & strong_forward)
            if forward not in (0, n):
                continue
            quiet_count = np.count_nonzero(
                np.hypot(quiet_xy[:, 0] - x, quiet_xy[:, 1] - y) < GESTURE_RADIUS_M)
            if quiet_count >= GESTURE_QUIET_POINTS:
                yield center, 1 if forward else -1, len(hits)

    def _gesture_repeats(self, pos, sign):
        """Require fresh sightings in both directions across two Doppler reversals."""
        hits, forward, reversals = 1, int(sign > 0), 0
        for _, frame in reversed(self._gestures):
            distance, prior = min((math.dist(center, pos), s) for center, s in frame)
            if distance < GESTURE_RADIUS_M:
                reversals += prior != sign
                hits += 1
                forward += prior > 0
                sign = prior
        return hits >= CONFIRM_HITS and reversals >= 2 and 2 <= forward <= hits - 2

    def _absorbs(self, track, pos, n, t, *, slow_path=False):
        distance = math.dist(track._pos, pos)
        return (distance < self.absorb_m
                and not (track.life == 'static'
                         and self._distinct_from_held(track, pos, t, slow_path=slow_path))
                and not _resolved_pair(distance, track.n_points, n, self._resolved_pair_min))

    def _refresh_tracks(self, points, doppler, t):
        """Use fresh slow returns as presence evidence, not as position measurements."""
        tracks = self.confirmed_tracks()
        eligible = [(i, tr) for i, tr in enumerate(tracks)
                    if tr.last < t and t - tr.last_cluster <= self._refresh_gap]
        if not eligible:
            return
        predictions = np.asarray([tr.kf_x[:2] if self.tracker == 'kalman' else predict(tr, t)
                                  for tr in tracks])
        offsets = predictions[:, None, :] - points
        d2 = (offsets ** 2).sum(axis=2)
        nearest = np.argmin(d2, axis=0)
        receding = doppler > 0
        strong = np.abs(doppler) >= self.track_refresh_doppler if self._weak_refresh else None
        for i, tr in eligible:
            # A return can only support its nearest confirmed track, even after a normal hit.
            near = (nearest == i) & (d2[i] < TRACK_REFRESH_M ** 2)
            if ((self._weak_refresh and _radial_support(near, receding, WEAK_REFRESH_POINTS))
                    or (t - tr.last_cluster <= TRACK_REFRESH_S
                        and _radial_support(near if strong is None else near & strong,
                                            receding, 2))):
                tr.last = t
                tr.slow_refreshes += 1

    def _record_track_pairs(self, sensor_xy, sensor_vel, id_merge_m):
        """Compare clusters hit in the same update, using their ground radial velocities."""
        candidates, incumbents = [], []
        for tr in self.tracks:
            if not tr.confirmed:
                if id_merge_m > 0:
                    if tr.id_merge_evidence is None:
                        tr.id_merge_evidence = deque(maxlen=CONFIRM_WINDOW)
                    tr.id_merge_evidence.append(())
                if self._multipath:
                    if tr.multipath_evidence is None:
                        tr.multipath_evidence = deque(maxlen=CONFIRM_WINDOW)
                    tr.multipath_evidence.append(())
            if sensor_xy is None or sensor_vel is None:
                continue
            cluster = self._pair_clusters.get(tr)
            if cluster is None:
                continue
            dx, dy = cluster.pos - sensor_xy[:2]
            dist = math.hypot(dx, dy)
            if not dist:
                continue
            doppler = cluster.ground_doppler
            if doppler is None:
                doppler = cluster.doppler + (dx * sensor_vel[0] + dy * sensor_vel[1]) / dist
            if abs(doppler) >= ID_MERGE_MIN_DOPPLER:
                group = incumbents if tr.confirmed else candidates
                group.append((tr, dist, math.degrees(math.atan2(dy, dx)), doppler))

        # A partner can gather multipath evidence before it confirms, but cannot supply an ID
        # or block a new alert unless confirmed by the time the evidence is used.
        partners = incumbents + candidates if self._multipath else incumbents
        for tr, dist, bearing, doppler in candidates:
            merged, multipath = None, None
            for other, other_dist, other_bearing, other_doppler in partners:
                if other is tr or doppler * other_doppler <= 0:
                    continue
                dv = abs(doppler - other_doppler)
                split = (id_merge_m > 0 and other.confirmed and dv <= ID_MERGE_DOPPLER_TOL
                         and self.id_merge_strength * tr.n_points <= other.n_points)
                behind = 0 < self.ghost_behind_doppler and dv <= self.ghost_behind_doppler
                angle = 0 < self.id_merge_angle_doppler and dv <= self.id_merge_angle_doppler
                if not (split or behind or angle):
                    continue
                dr = dist - other_dist
                sep = abs((bearing - other_bearing + 180.0) % 360.0 - 180.0)
                # A closer, angularly distinct return keeping pace abreast is not a split.
                if (split and (abs(dr) > GHOST_RANGE_M or sep < GHOST_SEP_DEG)
                        and math.dist(tr._pos, other._pos) <= id_merge_m
                        and not (dr < -GHOST_RANGE_M and sep >= GHOST_BEARING_DEG
                                 and _walking_abreast(tr, other))):
                    if merged is None:
                        merged = set()
                    merged.add(other.id)  # Multiple hypotheses can already share this ID.

                if behind and GHOST_BEHIND_M <= dr <= MULTIPATH_BEHIND_MAX_M and (
                        sep <= MULTIPATH_BEHIND_DEG):
                    kind = 'behind'
                elif angle and abs(dr) <= GHOST_RANGE_M and (
                        MULTIPATH_ANGLE_MIN_DEG <= sep <= MULTIPATH_ANGLE_MAX_DEG):
                    kind = 'angle'
                else:
                    continue
                if multipath is None:
                    multipath = []
                multipath.append((kind, ref(other)))
            if merged:
                tr.id_merge_evidence[-1] = merged
            if multipath:
                tr.multipath_evidence[-1] = multipath

    def _multipath_partner(self, tr, t, kind, minimum):
        """Find a confirmed, fresh partner with a sustained and recent signature."""
        if not tr.multipath_evidence:
            return None
        counts = Counter()
        for age, frame in enumerate(reversed(tr.multipath_evidence)):
            for relation, partner in frame:
                other = partner()
                if (other is not None and relation == kind
                        and (age < MULTIPATH_RECENT_UPDATES or other in counts)):
                    counts[other] += 1
        if not counts:
            return None
        matches = (other for other in self.tracks if counts[other] >= minimum and other.confirmed
                   and t - other.last <= COAST_S)
        return max(matches, default=None, key=lambda other: (counts[other], other.last))

    def _id_merge_incumbent(self, tr, t, id_merge_m):
        """Pick the strongest-supported nearby identity without retiring its track."""
        counts = Counter(tid for frame in tr.id_merge_evidence for tid in frame)
        if not counts:
            return None
        best, best_key = None, None
        for other in self.tracks:
            hits = counts.get(other.id)
            if (other is tr or not other.confirmed or not hits or hits < self.id_merge_hits
                    or t - other.last > COAST_S
                    or self.id_merge_strength * tr.n_points > other.n_points):
                continue
            dist = math.dist(tr._pos, other._pos)
            if dist <= id_merge_m:
                key = (-hits, dist, -other.last)
                if best_key is None or key < best_key:
                    best, best_key = other, key
        return best

    def _clutter_conflicts_with_motion(self, tr, acc, sensor_xy, sensor_vel, ground, t):
        """Defer a distant, nearly stationary blob with known clutter and suspect Doppler."""
        if not self.clutter or sensor_xy is None or sensor_vel is None:
            return False
        if math.hypot(*sensor_vel) < CLUTTER_MIN_SPEED:
            return False
        x, y = tr._pos
        dx, dy = x - sensor_xy[0], y - sensor_xy[1]
        r = math.hypot(dx, dy)
        if r <= CLUTTER_CONFIRM_RANGE_M or math.hypot(*(tr._pos - tr.origin)) >= \
                self.clutter_confirm_m:
            return False
        cx, cy = math.floor(x / CLUTTER_CELL_M), math.floor(y / CLUTTER_CELL_M)
        if not any(self.clutter_value((i, j), t) >= CLUTTER_CONFIRM_HITS
                   for i in range(cx - 1, cx + 2) for j in range(cy - 1, cy + 2)):
            return False
        doppler = self._near_ground_doppler(tr._pos, acc, sensor_xy, sensor_vel, ground)
        ego = (dx * sensor_vel[0] + dy * sensor_vel[1]) / r
        # A clearly independent motion cue still permits confirmation.
        return (abs(doppler) <= self.static_doppler
                or (ego * doppler < 0 and abs(doppler) <= CLUTTER_CONFIRM_EGO_RATIO * abs(ego)))

    def moves_against_doppler(self, tr, acc, sensor_xy, sensor_vel, ground):
        """
        True when tr moved more than doppler_check_m along the radar's ray in the direction its
        points' Doppler says it is not moving: a multipath echo or a static reflector whose
        Doppler comes from the radar's own motion. Only use Doppler with known radar motion.
        """
        if sensor_xy is None:
            return False
        doppler = self._near_ground_doppler(tr._pos, acc, sensor_xy, sensor_vel, ground)
        if not math.isfinite(doppler) or abs(doppler) < max(self.static_doppler, 0.1):
            return False
        ray = tr._pos - np.asarray(sensor_xy[:2], dtype=float)
        ray /= max(np.linalg.norm(ray), 1e-6)
        radial = float((tr._pos - tr.origin) @ ray)
        if radial * math.copysign(1.0, doppler) >= -self.doppler_check_m:
            return False
        if (self.doppler_period <= 0 or sensor_vel is None or self._wrap_unobserved(tr, sensor_vel)
                or tr.last_cluster != tr.last_fresh or not tr.hits[-1]):
            return True
        elapsed = tr.cluster_stamp - tr.origin_stamp
        if elapsed <= 0:
            return True

        # Time each measured centroid by its returns, not the newest cloud. Otherwise the
        # growing accumulation window makes a fast echo look like a slower wrapped mover.
        # The wrap happens in the radar frame; the same period applies after ego compensation.
        predicted = float((tr.last_cluster_pos - tr.origin) @ ray) / elapsed
        if abs(predicted - ray @ sensor_vel) <= self.doppler_period / 2:
            return True
        wraps = round((predicted - doppler) / self.doppler_period)
        unwrapped = doppler + wraps * self.doppler_period
        return (wraps == 0 or unwrapped * radial <= 0
                or abs(predicted - unwrapped) > DOPPLER_WRAP_TOL)

    def _wrap_unobserved(self, tr, sensor_vel):
        """True while tr is too young for its Doppler to be unwrapped against its motion."""
        return (self.doppler_period > 0 and sensor_vel is not None
                and tr.last_fresh - tr.first < DOPPLER_WRAP_OBSERVE_S)

    def _held_return(self, tr, t, sensor_xy):
        """Find a held ID that can resume from a stronger, fresh return on its bearing."""
        held = None
        best_d = min(self.reacquire_m, self.static_radius, GHOST_SAME_M)
        ray = tr._pos - sensor_xy[:2]
        r = math.hypot(*ray)
        for old in self.tracks:
            if (old.life != 'static' or t - old.last <= HELD_RETURN_MIN_S
                    or old.n_points <= MIN_POINTS or t - old.stationary_at <= COAST_S
                    or tr.n_points < max(2 * self.new_track_min_points, 2 * old.n_points)):
                continue
            distance = math.dist(old._pos, tr._pos)
            if distance >= best_d:
                continue
            prior_ray = old._pos - sensor_xy[:2]
            prior_r = math.hypot(*prior_ray)
            if r < prior_r and ray @ prior_ray >= RADIAL_REACQUIRE_ALIGNMENT * r * prior_r:
                held, best_d = old, distance
        return held

    def is_ghost(self, tr, sensor_xy, doppler_since, radial_reacquire=False, *, held=None,
                 parked_cr=False):
        """
        True when unconfirmed track tr looks like a radar ghost of a confirmed, stronger person.

        Indoors a walking person also shows up farther away at about the same bearing (their echo
        bounced off a wall) and at about the same range at another bearing (angle sidelobes). Seen
        on the real B2 with the person walking toward it: one real track plus up to 5 such tracks.
        """
        sxy = np.asarray(sensor_xy, dtype=float)[:2]
        dc = tr._pos - sxy
        rc, bc = math.hypot(*dc), math.degrees(math.atan2(dc[1], dc[0]))
        slow_path = tr.slow_velocity is not None
        for o in self.tracks:
            if o is tr or o is held or not o.confirmed:
                continue
            distance = math.dist(tr._pos, o._pos)
            if o.life == 'static' and self._distinct_from_held(
                    o, tr._pos, tr.last, slow_path=slow_path):
                continue  # a stationary anchor is still present away from this moving cluster
            if self._distinct_from_range_exit(o, tr.origin, tr.last):
                continue  # a track already out of range cannot explain this lateral arrival
            if (distance < max(self.absorb_m, GHOST_SAME_M)
                    and not _resolved_pair(distance, tr.n_points, o.n_points,
                                           self._resolved_pair_min)):
                if (radial_reacquire and distance < self.reacquire_m
                        and RADIAL_REACQUIRE_MIN_S < tr.last - o.last <= RADIAL_REACQUIRE_MAX_S
                        and o.n_points >= 2 * MIN_POINTS
                        and tr.n_points >= RADIAL_REACQUIRE_STRENGTH * o.n_points):
                    ox, oy = o._pos - sxy
                    db = abs((bc - math.degrees(math.atan2(oy, ox)) + 180.0) % 360.0 - 180.0)
                    if rc < math.hypot(ox, oy) and db <= RADIAL_REACQUIRE_DEG:
                        # Let reacquire transfer this coasting ID rather than blocking its return.
                        continue
                return True              # on top of a confirmed person: the same one, twice
            if (_resolved_pair(distance, tr.n_points, o.n_points, self._resolved_pair_min)
                    and tr.n_points + ACCUM_FRAMES >= o.n_points
                    and abs(tr.first - o.first) <= COAST_S):
                # When sizable returns appear together, a one-point-per-frame imbalance
                # is not evidence that the weaker member of the pair is a copy.
                continue
            if doppler_since is not None:
                matches = self._ghost_doppler_hits.get((tr, o))
                if matches is not None and matches[0] >= doppler_since:
                    return True
            if (tr.n_points >= self.ghost_ratio * max(o.n_points, 1)
                    or 0 < self._resolved_pair_min <= o.n_points <= tr.n_points):
                continue                 # substantial and as strong as the person
            do = o._pos - sxy
            ro, bo = math.hypot(*do), math.degrees(math.atan2(do[1], do[0]))
            db = abs((bc - bo + 180.0) % 360.0 - 180.0)
            if db <= GHOST_BEARING_DEG and rc - ro >= GHOST_BEHIND_M:
                return True
            if abs(rc - ro) <= GHOST_RANGE_M and db >= GHOST_SEP_DEG:
                if (_resolved_pair(distance, tr.n_points, o.n_points, self._resolved_pair_min)
                        and _diverging_bearings(tr, dc, rc, o, do, ro)):
                    continue
                if (slow_path and o.slow_velocity is not None and o.life == 'moving'
                        and tr.last - o.last_cluster <= COAST_S
                        and _independent_slow_paths(tr.slow_velocity, dc, rc,
                                                    o.slow_velocity, do, ro)):
                    continue
                if (parked_cr and distance >= GHOST_SAME_M and o.life == 'moving'
                        and min(tr.n_points, o.n_points) >= self._resolved_pair_min > 0
                        and o.n_points < self.ghost_ratio * tr.n_points
                        and tr.last_fresh == tr.last == o.last_fresh
                        and min(tr.last_fresh - tr.first, o.last_fresh - o.first)
                        >= CR_PAIR_OBSERVE_S
                        and _independent_slow_paths(tr.hit_vel, dc, rc, o.hit_vel, do, ro)):
                    continue
                return True
        return False

    def _record_ghost_doppler(self, tr, acc, sensor_xy, sensor_vel, ground, t):
        """Keep the last two matches so a person and its echo can appear together."""
        sxy = np.asarray(sensor_xy, dtype=float)[:2]
        dc = tr._pos - sxy
        rc, bc = math.hypot(*dc), math.degrees(math.atan2(dc[1], dc[0]))
        candidate_doppler = None
        for o in self.tracks:
            # A tentative track can supply evidence, but is_ghost only trusts it once confirmed.
            if tr.n_points >= o.n_points or (not o.confirmed and o.last != t):
                continue
            do = o._pos - sxy
            dr = abs(rc - math.hypot(*do))
            if dr > GHOST_DOPPLER_RANGE_M:
                continue
            db = abs((bc - math.degrees(math.atan2(do[1], do[0])) + 180.0) % 360.0 - 180.0)
            if db < GHOST_SEP_DEG:
                continue
            if dr > GHOST_RANGE_M and math.hypot(*(tr._pos - o._pos)) > GHOST_DOPPLER_DIST_M:
                continue
            if candidate_doppler is None:
                candidate_doppler = self._near_ground_doppler(
                    tr._pos, acc, sxy, sensor_vel, ground)
                if not math.isfinite(candidate_doppler):
                    return
            doppler = self._near_ground_doppler(o._pos, acc, sxy, sensor_vel, ground)
            if abs(candidate_doppler - doppler) <= self.ghost_doppler_match:
                pair = (tr, o)
                hits = self._ghost_doppler_hits.get(pair)
                self._ghost_doppler_hits[pair] = (hits[1] if hits is not None else -math.inf, t)

    def _near_ground_doppler(self, pos, acc, sensor_xy, sensor_vel, ground):
        """Mean ground Doppler of the accumulated returns near a track."""
        _, speeds = self._near_ground_speeds(pos, acc, sensor_xy, sensor_vel, ground,
                                             DOPPLER_NEAR_M)
        return float(speeds.mean()) if len(speeds) else math.nan

    def _near_ground_speeds(self, pos, acc, sensor_xy, sensor_vel, ground, radius):
        """(rows of acc, ground Doppler) of the accumulated returns within radius of pos."""
        rows = np.flatnonzero(np.hypot(acc[:, 0] - pos[0], acc[:, 1] - pos[1]) < radius)
        if self.frame_doppler_comp:
            if ground is None:
                return rows[:0], np.empty(0)
            speeds = ground[rows]
            finite = np.isfinite(speeds)
            return rows[finite], speeds[finite]
        if sensor_vel is not None and len(rows):
            return rows, ground_doppler(acc[rows], sensor_xy[:2], sensor_vel)
        return rows[:0], np.empty(0)

    def _stationary_oscillator(self, tr, acc, sensor_xy, sensor_vel, ground):
        """
        True for fast returns of both signs at one place that never leaves it: a rotor or louvre,
        not a body. A lone gesturing limb alternates its sign over time rather than showing
        both in the same frame. Limb returns can occupy a single Doppler bin too, so require
        the two signed groups to stay put as well as having a nearly stationary centroid.
        """
        if sensor_xy is None:
            return False
        rows, speeds = self._near_ground_speeds(tr._pos, acc, sensor_xy, sensor_vel, ground,
                                                GESTURE_RADIUS_M)
        forward, backward = speeds >= GESTURE_DOPPLER, speeds <= -GESTURE_DOPPLER
        if min(np.count_nonzero(forward), np.count_nonzero(backward)) < OSCILLATOR_MIN_FRAMES:
            return False
        frame_ends = np.cumsum([len(f.points) for f in self.frames])
        signs = [(rows[sign], np.searchsorted(frame_ends, rows[sign], side='right'))
                 for sign in (forward, backward)]
        counts = [np.bincount(frames, minlength=len(self.frames)) for _, frames in signs]
        both = (counts[0] > 0) & (counts[1] > 0)
        if np.count_nonzero(both) < OSCILLATOR_MIN_FRAMES:
            return False
        fast = np.abs(speeds[forward | backward])
        claimed = float(fast.max()) * (tr.last_cluster - tr.first)
        travelled = math.dist(tr.last_cluster_pos, tr.origin)
        if (travelled >= OSCILLATOR_TRAVEL_FRACTION * claimed
                or fast.std() >= OSCILLATOR_MAX_SPREAD):
            return False
        ray = tr._pos - sensor_xy[:2]
        distance = math.hypot(*ray)
        ray /= max(distance, 1e-6)
        for (members, frames), count in zip(signs, counts):
            radial = acc[members, :2] @ ray
            sums = np.bincount(frames, weights=radial, minlength=len(self.frames))
            if np.ptp(sums[both] / count[both]) <= OSCILLATOR_MAX_RADIAL_SPAN_M:
                break  # a single sign can jump when an isolated glint is lost
        else:
            return False
        slack = distance * _AZIMUTH_HALF_BIN_TAN
        if not self._rotor_frames or slack >= GESTURE_RADIUS_M:
            return True
        return not self._resolved_oscillation(acc, signs, counts, ray, slack)

    def _resolved_oscillation(self, acc, signs, counts, ray, slack):
        """Detect moving limbs across the beam without trusting a lone angle-bin split."""
        cross_axis = (ray[1], -ray[0])
        cross_limit = max(OSCILLATOR_RESOLVED_CROSS_M, slack)
        min_gap, max_gap, resolved = math.inf, -math.inf, False
        # The moving-mode rotor history covers a suffix of the accumulated foreground.
        for i, (stamp, _, sensor_xy) in enumerate(reversed(self._rotor_frames), 1):
            if self.frames[-i].stamp != stamp:
                break
            if min(count[-i] for count in counts) < 2:
                continue
            plus, minus = [acc[members[frames == len(self.frames) - i], :2]
                           for members, frames in signs]
            # Range is measured independently of the angle bin. A compact rotor can
            # straddle a bin edge, but the signed group's ranges hardly change relative
            # to each other. Use each cloud's antenna pose so ego travel isn't depth.
            rp = np.hypot(*(plus - sensor_xy[:2]).T)
            rm = np.hypot(*(minus - sensor_xy[:2]).T)
            gap = float(rp.mean() - rm.mean())
            min_gap, max_gap = min(min_gap, gap), max(max_gap, gap)
            if not resolved:
                depth = max(rp.max(), rm.max()) - min(rp.min(), rm.min())
                resolved = (depth > OSCILLATOR_RESOLVED_DEPTH_M
                            and abs((plus.mean(axis=0) - minus.mean(axis=0)) @ cross_axis)
                            > cross_limit)
            if resolved and max_gap - min_gap > OSCILLATOR_MAX_RADIAL_SPAN_M:
                return True
        return False

    def _walking_oscillator(self, tr, sensor_xy):
        """Reject a compact rotor, including a tentative track still anchored to one."""
        frames = self._rotor_frames
        if len(frames) < OSCILLATOR_MIN_FRAMES:
            return False
        ray = tr._pos - sensor_xy[:2]
        distance = math.hypot(*ray)
        if distance:
            x, y = ray / distance
            dx, dy = tr.last_cluster_pos - tr.origin
            if (abs(dx * x + dy * y) <= 0.22
                    and abs(dy * x - dx * y) <= max(0.23, distance * _AZIMUTH_HALF_BIN_TAN)):
                if self._compact_rotor(tr._pos, sensor_xy) or self._separate_rotors(
                        tr._pos, sensor_xy):
                    return True
            elif (self._compact_rotor(tr._pos, sensor_xy)
                  and self._compact_rotor(tr.last_cluster_pos, sensor_xy)):
                return True   # it hopped between two rotors; a person leaving one is no rotor

        # A new mover beside a rotor can pull the cluster away in one update. The
        # filtered position still belongs to the old source, so its hits cannot
        # confirm the newcomer. Check the original source in the same four clouds.
        jump = math.dist(tr.last_cluster_pos, tr.origin)
        return (tr.last_fresh == frames[-1][0]
                and jump > _ROTOR_CLUSTER_JUMP_M
                and math.dist(tr._pos, tr.last_cluster_pos) >= _ROTOR_TRACK_LAG_M
                and math.dist(tr._pos, tr.origin) < _ROTOR_TRACK_FOLLOW_FRACTION * jump
                and self._compact_rotor(tr.origin, sensor_xy))

    def _separate_rotors(self, center, sensor_xy):
        """True when the fast returns around center come from rotors that are each compact."""
        ray = center - sensor_xy[:2]
        distance = math.hypot(*ray)
        if not distance:
            return False
        x, y = ray / distance
        axes = np.array(((x, -y), (y, x)))
        fast = []
        for _, samples, _ in self._rotor_frames:
            if samples is None:
                continue
            points, doppler = samples
            local = (points[:, :2] - center) @ axes
            near = ((np.abs(local[:, 0]) < 0.4) & (np.abs(local[:, 1]) < _ROTOR_SOURCES_ACROSS_M)
                    & (np.abs(doppler) >= GESTURE_DOPPLER))
            fast.append(points[near, :2])
        fast = np.vstack(fast)
        labels = dbscan(fast, _ROTOR_SOURCE_GAP_M, 1)
        sources = labels.max() + 1 if len(labels) else 0
        return sources > 1 and all(
            self._compact_rotor(fast[labels == k].mean(axis=0), sensor_xy)
            for k in range(sources))

    def _compact_rotor(self, center, sensor_xy):
        """Recognize paired Doppler bands and quiet housing before clutter removes returns."""
        ray = center - sensor_xy[:2]
        distance = math.hypot(*ray)
        angular_slack = distance * _AZIMUTH_HALF_BIN_TAN
        # A half-bin wider than the local target footprint cannot establish that the
        # quiet and moving returns come from one compact object.
        if not distance or angular_slack > _ROTOR_MAX_AZIMUTH_SLACK_M:
            return False
        x, y = ray / distance
        axes = np.array(((x, -y), (y, x)))
        motion, housing = [], []
        forward, backward, strengths, stamps = [], [], [], []
        for stamp, samples, _ in self._rotor_frames:
            if samples is None:
                continue
            points, doppler = samples
            local = (points[:, :2] - center) @ axes
            # Include neighbouring returns when checking whether the vent is mixed with
            # a person. Angular spread grows with range; radial spread does not.
            near = (np.abs(local[:, 0]) < 0.4) & (np.abs(local[:, 1]) < max(0.45, angular_slack))
            local, doppler = local[near], doppler[near]
            quiet = np.abs(doppler) < STATIC_ANCHOR_DOPPLER
            motion.append(np.abs(doppler[~quiet]))
            housing.append(local[quiet])
            pos, neg = doppler >= GESTURE_DOPPLER, doppler <= -GESTURE_DOPPLER
            if pos.any() and neg.any():
                vpos, vneg = np.median(doppler[pos]), np.median(doppler[neg])
                if abs(vpos + vneg) <= _ROTOR_IMBALANCE_MPS:
                    forward.append(local[pos].mean(axis=0))
                    backward.append(local[neg].mean(axis=0))
                    strengths.append(0.5 * (vpos - vneg))
                    stamps.append(stamp)
        if len(stamps) < OSCILLATOR_MIN_FRAMES or stamps[-1] - stamps[0] < 0.15:
            return False
        if np.ptp(strengths) > _ROTOR_IMBALANCE_MPS:
            return False

        # A rotor's paired bands persist at nearly the same speed. Do not veto when another
        # mover (even a slow one) supplies fresh evidence outside the rotor's narrow bands.
        peak = np.median(strengths)
        if any(np.count_nonzero(np.abs(speed - peak) > _ROTOR_BAND_MPS) >= 2 for speed in motion):
            return False
        forward, backward = np.asarray(forward), np.asarray(backward)
        separation = forward - backward
        if abs(separation[:, 0].mean()) > 0.16:
            return False
        # Even with a fixed mean, limbs can be resolved in one clear cloud or repeatedly
        # fall on different sides of a half-angle bin, particularly at close range.
        across = np.abs(separation[:, 1])
        if (np.any(across > max(0.20, angular_slack))
                or np.count_nonzero(across > max(0.12, angular_slack)) >= OSCILLATOR_MIN_FRAMES):
            return False
        centers = (forward + backward) * 0.5
        radial, across = np.ptp(centers, axis=0)
        if radial > 0.2 or across > max(0.22, angular_slack):
            return False

        # Quiet housing returns must center on the same spot as the two bands. A nearby torso
        # can shift the quiet centroid away from the vent even in the same XY cluster.
        quiet = np.concatenate(housing)
        if len(quiet) < GESTURE_QUIET_POINTS:
            return False
        quiet_center = quiet.mean(axis=0)
        radial, across = quiet_center - centers.mean(axis=0)
        if abs(radial) > 0.13 or abs(across) > max(0.12, distance * 0.03):
            return False
        # Opposing limbs can cross without moving the midpoint. Require repeated range
        # separation around the housing so noise in a single cloud does not clear a rotor.
        f, b = forward[:, 0] - quiet_center[0], backward[:, 0] - quiet_center[0]
        split = (f * b < 0) & (np.minimum(np.abs(f), np.abs(b)) > _ROTOR_RADIAL_SPLIT_M)
        return np.count_nonzero(split) < 2

    def _held_rotor_at(self, center, clutter_removed):
        """A paired rotor signature cannot resume a hold or supply its quiet position."""
        distance = math.dist(center, self._held_clouds[-1][2][:2])
        # The two sides can fall in neighboring azimuth bins. Allow 10 cm of rotor
        # extent beyond one bin's separation rather than losing the opposing band.
        reach = max(0.35, 2 * distance * _AZIMUTH_HALF_BIN_TAN + 0.1)
        speeds = []
        for _, (points, speed), radar in self._held_clouds:
            offset = points[:, :2] - radar[:2]
            local = ((abs(np.hypot(*offset.T) - math.dist(center, radar[:2])) < 0.18)
                     & (np.hypot(*(points[:, :2] - center).T) < reach))
            speeds.append(speed[local])
        local_speed = np.concatenate(speeds)
        pos, neg = local_speed >= GESTURE_DOPPLER, local_speed <= -GESTURE_DOPPLER
        # Quantized Doppler and a lagging ego velocity leave a still housing's residual spread
        # over the whole static cutoff, which is what removes it from the foreground.
        quiet = abs(local_speed) < max(self.static_doppler, STATIC_ANCHOR_DOPPLER)
        if min(np.count_nonzero(pos), np.count_nonzero(neg)) < 2:
            return False
        if not clutter_removed and np.count_nonzero(quiet) < 2:
            return False
        forward, backward = np.median(local_speed[pos]), -np.median(local_speed[neg])
        if abs(forward - backward) > _ROTOR_IMBALANCE_MPS:
            return False
        peak = 0.5 * (forward + backward)
        stray = np.count_nonzero(abs(abs(local_speed[~quiet]) - peak) > _ROTOR_BAND_MPS)
        return stray < 2 * len(speeds)

    def associate_greedy(self, clusters, t, *, held_rotor=None):
        """
        Nearest neighbour, closest pairs first (the original tracker).

        Returns the used track / cluster indices.
        """
        pairs = sorted((self.distance(tr, c.pos, t, slow_path=c.slow_velocity is not None),
                        ti, ci)
                       for ti, tr in enumerate(self.tracks) for ci, c in enumerate(clusters))
        used_t, used_c = set(), set()
        for d, ti, ci in pairs:
            if d > self.gate or ti in used_t or ci in used_c:
                continue
            tr, cluster = self.tracks[ti], clusters[ci]
            if held_rotor is not None and tr.life == 'static' and held_rotor(ci):
                continue
            used_t.add(ti)
            used_c.add(ci)
            dt = max(t - tr.last, 1e-3)
            new_pos = 0.6 * cluster.pos + 0.4 * predict(tr, t)
            tr.vel = clamp_speed(0.7 * tr.vel + 0.3 * (new_pos - tr._pos) / dt)
            self.hit(tr, new_pos, cluster, t)
        return used_t, used_c

    def distance(self, tr, pos, t, *, slow_path=False):
        """Greedy matching distance, with the held person's static radius and anchor guard."""
        if tr.life == 'static' and self._distinct_from_held(tr, pos, t, slow_path=slow_path):
            return math.inf
        d = np.linalg.norm(predict(tr, t) - pos)
        return d * self.gate / self.static_radius if tr.life == 'static' else d

    def hit(self, tr, pos, cluster, t, *, shadow_R=None, sensor_xy=None, sensor_vel=None):
        tr._pos, tr.last, tr.n_points = np.asarray(pos, dtype=float), t, cluster.n
        if tr.cr_hold_pos is not None and math.dist(tr.cr_hold_pos, tr._pos) > self.static_radius:
            tr.cr_hold_pos = None
        tr.last_cluster = t
        tr.slow_velocity = cluster.slow_velocity
        tr.slow_refreshes = 0
        tr.stationary_at = tr.stationary_since = -math.inf
        if not tr.confirmed:
            tr.last_cluster_pos = cluster.pos
            tr.cluster_stamp = t - cluster.centroid_age
        if self._pair_clusters is not None:
            self._pair_clusters[tr] = cluster
        tr.hit_speed = float(np.linalg.norm(tr.vel))
        tr.hit_vel = tr.vel.copy()
        resuming = tr.life == 'static' or t - tr.last_fresh > COAST_S
        # A normal accumulation window can still settle as old returns fall out. After
        # a coast, only a new observation can move the displayed position.
        if cluster.fresh or not resuming:
            if resuming:
                # The first fresh hit after a gap must not extrapolate from the old motion.
                tr.lag_pos = tr._pos
                tr.stop_report()
            else:
                if shadow_R is not None:
                    self.update_shadow(tr, cluster, shadow_R, sensor_xy)
                # The filter follows the delayed centroid; advance only the published position.
                lead = cluster.report_lead
                tr.lag_pos = tr._pos + lead * tr.vel if lead > 0 and tr.hit_speed > 0 else tr._pos
                if tr.shadow_updates:
                    tr.report_vel = tr.shadow_x[2:]
                    tr.pos = tr.shadow_x[:2] + lead * tr.report_vel
                else:
                    tr.pos, tr.report_vel = tr.lag_pos, tr.hit_vel
                    if self.tracker == 'kalman' and cluster.fresh and lead > 0:
                        self._correct_start_report(tr, cluster, t, sensor_xy, sensor_vel)
            if cluster.fresh:
                tr.last_fresh = t
        tr.life = 'moving'
        tr.hits.append(True)
        if tr.fresh_hits is not None:
            tr.fresh_hits.append(cluster.fresh)
        if np.linalg.norm(tr.pos - np.array(tr.trail[-1])) > 0.4:
            tr.trail = (tr.trail + [tuple(tr.pos)])[-15:]

    def _correct_start_report(self, tr, cluster, t, sensor_xy, sensor_vel):
        """Reduce initial Kalman lag from a compact, isolated walk; don't change its heading."""
        elapsed = t - cluster.centroid_age - tr.origin_stamp
        if not REPORT_START_MIN_S <= elapsed < REPORT_START_END_S:
            return
        if tr.hit_speed <= REPORT_START_MIN_SPEED:
            return
        direction = tr.hit_vel / tr.hit_speed
        travel = cluster.pos - tr.origin
        along = float(travel @ direction)
        speed = along / elapsed
        if not tr.hit_speed < speed <= MAX_SPEED:
            return
        if math.hypot(*(travel - along * direction)) >= REPORT_START_CROSS_M:
            return
        if any(other is not tr and t - other.last_fresh <= COAST_S
               and math.dist(other._pos, tr._pos) < REPORT_START_NEARBY_M
               for other in self.tracks):
            return  # the first centroid may include another person
        radial_pos = self._report_if_transverse_uncertain(
            tr, cluster, direction, speed, sensor_xy, sensor_vel)
        if radial_pos is not None:
            tr.pos = radial_pos
            return
        weight = REPORT_START_BLEND * min(
            1.0, (REPORT_START_END_S - elapsed) / (REPORT_START_END_S - REPORT_START_FULL_S))
        speed_adjustment = weight * (speed - tr.hit_speed)
        lag = max(0.0, float((cluster.pos - tr._pos) @ direction))
        tr.pos = tr.lag_pos + (weight * lag + cluster.report_lead * speed_adjustment) * direction
        tr.report_vel = tr.hit_vel + speed_adjustment * direction

    def _report_if_transverse_uncertain(self, tr, cluster, direction, speed, sensor_xy,
                                        sensor_vel):
        """Keep only radial return-age lead if Doppler contradicts the apparent sideways pace."""
        if self.doppler_period <= 0 or sensor_xy is None or sensor_vel is None:
            return None
        ego_speed = math.hypot(*sensor_vel)
        if ego_speed < PARKED_SPEED:
            return None
        ray = cluster.pos - sensor_xy[:2]
        distance = math.hypot(*ray)
        if distance == 0:
            return None
        ray /= distance
        cos = float(direction @ ray)
        if abs(cos) >= REPORT_START_TRANSVERSE_COS:
            return None

        radial = cluster.ground_doppler
        if radial is None:
            radial = cluster.doppler + float(ray @ sensor_vel)
        expected = speed * cos
        radial += self.doppler_period * round((expected - radial) / self.doppler_period)
        residual = EGO_RADIAL_ALIGNMENT * ego_speed
        weak = max(self.static_doppler, residual) + _RADAR_DOPPLER_BIN_MPS
        if abs(radial) > weak or abs(radial - expected) <= max(_RADAR_DOPPLER_BIN_MPS, residual):
            return None
        # A change of angle bin can look like brisk sideways motion even as Doppler still
        # shows a slow approach. Don't extrapolate that change in the return-age lead either.
        return tr._pos + (cluster.report_lead * tr.hit_speed * cos) * ray

    def kf_predict(self, tr, t):
        """
        Constant-velocity prediction to t (white acceleration noise kf_accel).

        A static track does not move, and a track unseen for PREDICT_S stops moving, so a lost
        person is not pushed away from where they reappear.
        """
        dt = t - tr.kf_t
        if dt <= 0:
            return
        still = tr.life == 'static' or t - tr.last > PREDICT_S
        if still:
            tr.kf_x[2:] = 0.0
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = (self.kf_accel ** 2) * (G @ G.T)
        tr.kf_x = F @ tr.kf_x
        tr.kf_P = F @ tr.kf_P @ F.T + Q
        tr.kf_t = t
        tr.vel = clamp_speed(tr.kf_x[2:].copy())
        if tr.shadow_x is not None:
            if still:
                tr.shadow_x[2:] = 0.0
            tr.shadow_x = F @ tr.shadow_x
            tr.shadow_P = F @ tr.shadow_P @ F.T + Q

    def kf_doppler_correct(self, tr, cluster, sensor_xy):
        """
        Scalar update of the velocity with a cluster's ground Doppler: its target velocity
        component along the ray from the radar to the cluster (H = [0, 0, ux, uy]). The ray goes
        to the centroid, which averages the same accumulated returns as the Doppler, not to
        the filtered position: close to the radar the bearing changes within the window.

        doppler_period aliasing is resolved to the value nearest the predicted radial velocity,
        and a value beyond DOPPLER_UPDATE_GATE_CHI2 of the innovation is dropped.
        """
        ray = cluster.pos - np.asarray(sensor_xy[:2], dtype=float)
        dist = math.hypot(*ray)
        if dist < 1e-6:
            return
        doppler = cluster.ground_doppler
        H = np.zeros(4)
        H[2:] = ray / dist
        predicted = float(H @ tr.kf_x)
        if self.doppler_period > 0:
            doppler += self.doppler_period * round((predicted - doppler) / self.doppler_period)
        innovation = doppler - predicted
        PHt = tr.kf_P @ H
        S = float(H @ PHt) + self.kf_doppler_update ** 2
        if innovation * innovation > DOPPLER_UPDATE_GATE_CHI2 * S:
            return
        K = PHt / S
        tr.kf_x = tr.kf_x + K * innovation
        tr.kf_P = tr.kf_P - np.outer(K, PHt)

    def update_shadow(self, tr, cluster, R, sensor_xy):
        """
        Advance the report-only filter of tr with the cluster that just updated the main one.

        The shadow is a copy of the main filter at the track's first hit that also takes the
        cluster's ground Doppler, as a measurement of the speed along its own heading. Its
        velocity is unobservable across the ray, so a radial measurement (the scalar update of
        kf_doppler_correct) would swing the heading toward the ray until the position updates
        catch up; scaling the speed keeps the heading. Nothing in detection reads the shadow.
        """
        if tr.shadow_x is None:
            tr.shadow_x, tr.shadow_P = tr.kf_x.copy(), tr.kf_P.copy()
            return
        P = tr.shadow_P
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + R)
        tr.shadow_x = tr.shadow_x + K @ (cluster.pos - tr.shadow_x[:2])
        correction = np.eye(4)
        correction[:, :2] -= K
        tr.shadow_P = correction @ P
        if (cluster.fresh and cluster.ground_doppler is not None and sensor_xy is not None
                and self.shadow_speed_correct(tr, cluster, sensor_xy)):
            tr.shadow_updates += 1
        tr.shadow_x[2:] = clamp_speed(tr.shadow_x[2:])

    def shadow_speed_correct(self, tr, cluster, sensor_xy):
        """
        Scalar update of the shadow's speed from a Doppler: H = [0, 0, hx, hy] along its heading
        h, measuring Doppler / cos(angle between h and the ray to the centroid). Skipped while
        the heading is unresolved (speed under SHADOW_HEADING_SNR times the largest velocity std)
        or nearly across the ray (cos under SHADOW_MIN_COS), and for a speed outside 0..MAX_SPEED
        (a Doppler against the heading, or aliased: the nearest alias to a wrong heading would
        confirm it). A speed beyond DOPPLER_UPDATE_GATE_CHI2 of the innovation is dropped too.
        True if applied.
        """
        x, P = tr.shadow_x, tr.shadow_P
        ray = cluster.pos - np.asarray(sensor_xy[:2], dtype=float)
        dist = math.hypot(*ray)
        speed = math.hypot(*x[2:])
        spread = math.sqrt(np.linalg.eigvalsh(P[2:, 2:])[-1])
        if dist < 1e-6 or speed < SHADOW_HEADING_SNR * spread:
            return False
        H = np.zeros(4)
        H[2:] = x[2:] / speed
        cos = float(H[2:] @ ray) / dist
        if abs(cos) < SHADOW_MIN_COS:
            return False
        measured = cluster.ground_doppler / cos
        if not 0 <= measured <= MAX_SPEED:
            return False
        innovation = measured - speed
        PHt = P @ H
        S = float(H @ PHt) + (self.report_doppler_sigma / cos) ** 2
        if innovation * innovation > DOPPLER_UPDATE_GATE_CHI2 * S:
            return False
        K = PHt / S
        tr.shadow_x = x + K * innovation
        tr.shadow_P = P - np.outer(K, PHt)
        return True

    def measurement_cov(self, pos, sensor_xy):
        """
        Covariance of a cluster centroid at pos in the map frame.

        Isotropic kf_meas**2, or with kf_meas_angle_deg and a known radar position: kf_meas along
        the line of sight and max(kf_meas, range * angle error) across it.
        """
        if self.kf_meas_angle_deg <= 0 or sensor_xy is None:
            return np.eye(2) * self.kf_meas ** 2
        delta = pos - np.asarray(sensor_xy[:2], dtype=float)
        dist = math.hypot(delta[0], delta[1])
        if dist < 1e-6:
            return np.eye(2) * self.kf_meas ** 2
        c, s = delta / dist
        rot = np.array([[c, -s], [s, c]])
        tangential = max(self.kf_meas, dist * math.radians(self.kf_meas_angle_deg))
        return rot @ np.diag([self.kf_meas ** 2, tangential ** 2]) @ rot.T

    def _distinct_from_held(self, tr, pos, t, *, slow_path=False):
        # A nearby return can resume a hardware-hidden person, but a distant arrival cannot
        # take their held ID just because reacquire_m is wider than the static association gate.
        if tr.cr_hold_pos is not None and math.dist(tr.cr_hold_pos, pos) > self.static_radius:
            return True
        if not (t - tr.stationary_at <= COAST_S
                and tr.stationary_at - tr.stationary_since >= COAST_S):
            return False
        # The slow path measures a compact blob independently of the ordinary accumulator.
        # With one end supported by that path, the same-person radius is enough separation.
        separation = (GHOST_SAME_M if slow_path or tr.slow_velocity is not None
                      else STATIC_ANCHOR_SEP_M)
        return math.dist(tr._pos, pos) > separation

    def _distinct_from_range_exit(self, tr, pos, t):
        if not tr.at_range_exit or t - tr.last_cluster < RANGE_REENTRY_GAP_S:
            return False
        dx, dy = pos - tr._pos
        vx, vy = tr.hit_vel
        return (abs(dx * vy - dy * vx) > RANGE_REENTRY_CROSS_M * tr.hit_speed
                and math.hypot(dx, dy) > RANGE_REENTRY_JUMP_M)

    def associate_kalman(self, clusters, t, sensor_xy=None, *, sensor_vel=None, held_rotor=None):
        """Kalman predict, positional gate, optionally Doppler-weighted Hungarian assignment."""
        for tr in self.tracks:
            if tr.kf_P is None:
                tr.kf_x = np.array([tr._pos[0], tr._pos[1], tr.vel[0], tr.vel[1]], dtype=float)
                tr.kf_P = np.diag([self.kf_meas ** 2, self.kf_meas ** 2, 1.0, 1.0])
                tr.kf_t = tr.last
            self.kf_predict(tr, t)
        if not clusters or not self.tracks:
            return set(), set()
        R = np.eye(2) * self.kf_meas ** 2
        Rs = ([self.measurement_cov(c.pos, sensor_xy) for c in clusters]
              if self.kf_meas_angle_deg > 0 and sensor_xy is not None else None)
        big = 1e9
        cost = np.full((len(self.tracks), len(clusters)), big)
        rays = None
        if self.doppler_assoc_weight > 0 and sensor_xy is not None:
            rays = []
            for cluster in clusters:
                ray = None
                if cluster.ground_doppler is not None:
                    delta = cluster.pos - sensor_xy[:2]
                    dist = math.hypot(*delta)
                    if dist > 1e-6:
                        ray = delta / dist
                rays.append(ray)
        for ti, tr in enumerate(self.tracks):
            weak_tentative_coast = (self.kf_tentative_jump_m > 0 and not tr.confirmed
                                    and tr.n_points < self.new_track_min_points
                                    and t - tr.last_cluster > KF_JUMP_COAST_S)
            static = tr.life == 'static'
            # The measurement observes only x and y, so H selects the first two axes of P.
            Pxy = tr.kf_P[:2, :2]
            if not static and Rs is None:
                S_inv = np.linalg.inv(Pxy + R)
            for ci, cluster in enumerate(clusters):
                y = cluster.pos - tr.kf_x[:2]
                if static:
                    if self._distinct_from_held(tr, cluster.pos, t,
                                                slow_path=cluster.slow_velocity is not None):
                        continue
                    d2 = (math.hypot(*y) / self.static_radius) ** 2 * self.gate_chi2
                else:
                    if self._distinct_from_range_exit(tr, cluster.pos, t):
                        continue
                    if (0 < self.kf_max_jump_m < math.hypot(y[0], y[1])
                            and t - tr.last_cluster > KF_JUMP_COAST_S):
                        continue  # a coasting track's covariance must not reach another person
                    if weak_tentative_coast:
                        jump = math.hypot(*y)
                        if (cluster.n >= self.new_track_min_points
                                and jump > self.kf_tentative_jump_m):
                            continue  # let a seed-worthy cluster start with its own history
                        if (jump > self.static_radius and any(
                                o.life == 'static' and o.n_points >= self.new_track_min_points
                                and math.dist(o._pos, cluster.pos) < GHOST_SAME_M
                                and not self._distinct_from_held(o, cluster.pos, t)
                                for o in self.tracks)):
                            # A stale tentative track's broad gate must not steal a return
                            # right next to a well-supported held person who can resume.
                            continue
                    if Rs is not None:
                        S_inv = np.linalg.inv(Pxy + Rs[ci])
                    d2 = float(y @ S_inv @ y)
                if d2 <= self.gate_chi2:
                    if held_rotor is not None and static and held_rotor(ci):
                        continue
                    ray = rays[ci] if rays is not None else None
                    if ray is not None and not static and t - tr.last <= PREDICT_S:
                        err = cluster.ground_doppler - ray @ tr.kf_x[2:]
                        variance = DOPPLER_ASSOC_NOISE**2 + ray @ tr.kf_P[2:, 2:] @ ray
                        d2 += self.doppler_assoc_weight * min(err**2 / variance, DOPPLER_ASSOC_CAP)
                    cost[ti, ci] = d2
        used_t, used_c = set(), set()
        for ti, ci in assign(cost, big):
            tr, cluster = self.tracks[ti], clusters[ci]
            measurement = Rs[ci] if Rs is not None else R
            S = tr.kf_P[:2, :2] + measurement
            K = tr.kf_P[:, :2] @ np.linalg.inv(S)
            tr.kf_x = tr.kf_x + K @ (cluster.pos - tr.kf_x[:2])
            correction = np.eye(4)
            correction[:, :2] -= K
            tr.kf_P = correction @ tr.kf_P
            if (self.kf_doppler_update > 0 and cluster.fresh and cluster.ground_doppler is not None
                    and sensor_xy is not None and tr.confirmed and tr.life != 'static'):
                self.kf_doppler_correct(tr, cluster, sensor_xy)
            tr.kf_x[2:] = clamp_speed(tr.kf_x[2:])
            tr.vel = tr.kf_x[2:].copy()
            self.hit(tr, tr.kf_x[:2].copy(), cluster, t, sensor_xy=sensor_xy,
                     sensor_vel=sensor_vel,
                     shadow_R=measurement if self.report_doppler_sigma > 0 else None)
            if self.radial_reacquire and self.max_range > 0 and sensor_xy is not None:
                dx = cluster.pos[0] - sensor_xy[0]
                dy = cluster.pos[1] - sensor_xy[1]
                dist = math.hypot(dx, dy)
                tr.at_range_exit = (dist > self.max_range - RANGE_EXIT_MARGIN_M
                                    and dx * tr.hit_vel[0] + dy * tr.hit_vel[1]
                                    > 0.5 * dist * tr.hit_speed)
            used_t.add(ti)
            used_c.add(ci)
        return used_t, used_c

    def _off_lost_path(self, old, arrival):
        # The last heading constrains a short gap more than a long one. Use the latest
        # measured centroid: a tentative track can start on an echo before seeing the walker.
        gap = max(0.0, arrival.cluster_stamp - old.last_cluster)
        dx, dy = arrival.last_cluster_pos - old._pos
        vx, vy = old.hit_vel
        along = (dx * vx + dy * vy) / old.hit_speed
        across = (dx * vy - dy * vx) / old.hit_speed
        expected = min(old.hit_speed * gap, self.static_radius)
        margin = max(min(self.static_radius, LOST_REENTRY_NOISE_M), self.static_speed * gap)
        return math.hypot(max(expected - along, along - MAX_SPEED * gap, 0), across) > margin

    def reacquire(self, tr, t, sensor_xy=None, *, radar_moving=False, radial_reacquire=False):
        """
        A recently lost or coasting (not updated for COAST_S) confirmed track near tr.

        Near: within reacquire_m of where it was last seen or, with reacquire_predict_s, of where
        its last velocity takes it in the gap (up to reacquire_predict_s). It is removed, so one
        person never shows as two tracks. Do not hand off an ID when the original stop is
        still visible, or when the arrival is far off the path of a recent range exit.
        Keep brief, diverging radial tracks apart if radial_reacquire is active. A lost
        walker must have a plausible path to the arrival. While the radar moves, a
        distant arrival must also show motion to inherit a lost walker or held ID.
        """
        coasting = [o for o in self.tracks
                    if o is not tr and o.confirmed and t - o.last > COAST_S]
        elapsed = tr.cluster_stamp - tr.origin_stamp
        range_travel = 0.0
        if radar_moving and sensor_xy is not None and (self.lost or coasting):
            # Compare both centroids to the same radar pose. A wall echo can hop in
            # azimuth without changing range, so do not use full XY displacement.
            radar = sensor_xy[:2]
            range_travel = abs(math.dist(tr.last_cluster_pos, radar) - math.dist(tr.origin, radar))
        short_baseline = sensor_xy is not None and 0.25 <= elapsed <= PREDICT_S
        range_walk = (short_baseline and tr.last_fresh == t
                      and range_travel >= REACQUIRE_RANGE_NOISE_M + HELD_WALK_SPEED * elapsed)
        # A bin hop can also fool the position filter itself. On a short baseline,
        # corroborate even a fast fit with range motion before giving away a held ID.
        held_walk = range_walk or (tr.hit_speed >= HELD_WALK_SPEED and (
            not short_baseline or range_travel >= REACQUIRE_RANGE_NOISE_M))
        best, best_d = None, self.reacquire_m
        lost = (o for o, _ in self.lost if not any(o is k for k in self.tracks))
        for old, expired in chain(((o, True) for o in lost), ((o, False) for o in coasting)):
            offset = tr._pos - old._pos
            d = math.hypot(*offset)
            gap = t - old.last
            if old.life == 'static' and (
                    self._distinct_from_held(old, tr.origin, t,
                                             slow_path=tr.slow_velocity is not None)
                    or (radar_moving and d > self.static_radius
                        and not held_walk)):
                continue
            if expired and old.life == 'moving' and old.hit_speed >= max(
                    self.static_speed, HELD_WALK_SPEED):
                if self._off_lost_path(old, tr):
                    continue
                if radar_moving and d > self.static_radius:
                    # An immature fit can read below walking speed. Corroborate it with
                    # radial travel, or require the measured motion to continue the walk.
                    radial_motion = range_travel >= max(
                        REACQUIRE_RANGE_NOISE_M, HELD_WALK_SPEED * min(elapsed, 0.5))
                    along_heading = (tr.hit_speed >= HELD_WALK_SPEED
                                     and old.hit_vel @ tr.hit_vel
                                     >= 0.5 * HELD_WALK_SPEED * old.hit_speed)
                    if not (radial_motion or along_heading):
                        continue
            if self._distinct_from_range_exit(old, tr.origin, t):
                continue
            if (radial_reacquire and sensor_xy is not None
                    and RADIAL_REACQUIRE_MIN_S < gap <= RADIAL_REACQUIRE_MAX_S):
                ray = old._pos - sensor_xy[:2]
                if offset @ ray <= -RADIAL_REACQUIRE_ALIGNMENT * d * math.hypot(*ray):
                    farther, nearer = old.hit_vel @ ray, tr.hit_vel @ ray
                    # A far receding track cannot be a closer, approaching one beyond its
                    # reach. Also keep two nearby receding tracks if the farther one pulls away.
                    if ((farther > 0 > nearer and d > MAX_SPEED * gap)
                            or (farther > nearer > 0 and d < self.absorb_m)):
                        continue
            if self.reacquire_predict_s > 0:
                ahead = old._pos + old.hit_vel * min(t - old.last, self.reacquire_predict_s)
                d = min(d, np.linalg.norm(ahead - tr._pos))
            if d < best_d:
                best, best_d = old, d
        if best is not None:
            self.lost = [(o, tl) for o, tl in self.lost if o is not best]
            self.tracks = [o for o in self.tracks if o is not best]
        return best

    def confirmed_tracks(self):
        if self.id_merge_m <= 0 and self.id_merge_angle_doppler <= 0:
            return [tr for tr in self.tracks if tr.confirmed]
        by_id = {}
        for tr in self.tracks:
            if tr.confirmed:
                other = by_id.get(tr.id)
                if other is None or (tr.last, tr.n_points) > (other.last, other.n_points):
                    by_id[tr.id] = tr
        return list(by_id.values())

    def set_state(self, event, state):
        for tr in self.tracks + [o for o, _ in self.lost]:
            if tr.event == event:
                tr.state = state


def _radial_support(near, receding, minimum):
    n = np.count_nonzero(near)
    if n < minimum:
        return False
    n_receding = np.count_nonzero(near & receding)
    return max(n_receding, n - n_receding) >= minimum


def _resolved_pair(distance, n, m, minimum):
    """Two separated blobs, each substantial and neither dominating the other."""
    low = min(n, m)
    return (minimum > 0 and distance >= GHOST_SAME_M and low >= minimum
            and max(n, m) < ID_MERGE_STRENGTH * low)


def _diverging_bearings(tr, ray, r, other, other_ray, other_r):
    """Distinguish two people peeling apart from a copy at a fixed angular offset."""
    vx, vy = tr.hit_vel
    ux, uy = other.hit_vel
    if vx * ux + vy * uy >= 0:
        return False
    x, y = ray
    a, b = other_ray
    side = math.copysign(1.0, y * a - x * b)
    return (side * (x * vy - y * vx) > GHOST_DIVERGE_SPEED * r
            and side * (a * uy - b * ux) < -GHOST_DIVERGE_SPEED * other_r)


def _independent_slow_paths(velocity, ray, r, other_velocity, other_ray, other_r):
    """A fixed angular copy has the same radial and across-ray motion as its source."""
    if not r or not other_r:
        return False
    x, y = ray
    a, b = other_ray
    vx, vy = velocity
    ux, uy = other_velocity
    radial = (x * vx + y * vy) / r - (a * ux + b * uy) / other_r
    transverse = (x * vy - y * vx) / r - (a * uy - b * ux) / other_r
    return math.hypot(radial, transverse) > GHOST_SLOW_MOTION_TOL


def _walking_abreast(tr, other):
    """Parallel motion, with the offset across rather than along the incumbent's path."""
    if (tr.hit_speed < ABREAST_MIN_SPEED
            or tr.hit_vel @ other.hit_vel <= ABREAST_ALIGNMENT * tr.hit_speed * other.hit_speed):
        return False
    offset = tr._pos - other._pos
    return abs(offset @ other.hit_vel) < ABREAST_CROSSWISE * math.hypot(*offset) * other.hit_speed


def merge_close(clusters, dist, doppler_k=0.0, *, pair_min=0, incumbents=()):
    """
    Merges clusters closer than dist (point-weighted centroid) until none are.

    With doppler_k, the distance also counts doppler_k * the difference of their mean radial
    velocities, so two people passing each other in opposite directions are not merged.
    With pair_min, keep substantial, comparably strong blobs at least GHOST_SAME_M apart.
    Distinct recent tracks can also resolve a pair when their returns momentarily thin.
    """
    clusters = list(clusters)
    if len(clusters) < 2:
        return clusters
    x, y = np.asarray([c.pos for c in clusters], dtype=float).T
    # Reject distant pairs in bulk, then check candidates in the original nested-loop order.
    # After a merge only distances involving the new centroid can change.
    candidates = np.triu(np.abs(x[:, None] - x) < dist, k=1)
    candidates &= np.abs(y[:, None] - y) < dist
    active = np.ones(len(clusters), dtype=bool)
    while True:
        rows, cols = candidates.nonzero()
        for i, j in zip(rows, cols):
            a, b = clusters[i], clusters[j]
            separation = math.dist(a.pos, b.pos)
            d = math.hypot(separation, doppler_k * (a.doppler - b.doppler))
            if (not d < dist or _resolved_pair(separation, a.n, b.n, pair_min)
                    or _resolves_incumbents(a, b, separation, incumbents)):
                candidates[i, j] = False
                continue
            n = a.n + b.n
            ground = None
            if a.ground_doppler is not None and b.ground_doppler is not None:
                ground = (a.ground_doppler * a.n + b.ground_doppler * b.n) / n
            pos = (a.pos * a.n + b.pos * b.n) / n
            # A change in the balance of separate blobs can look like motion (e.g. a mirror
            # return joining the track). Don't extrapolate the reported position on that hit.
            centroid_age = (a.centroid_age * a.n + b.centroid_age * b.n) / n
            clusters[i] = Cluster(pos, n, (a.doppler * a.n + b.doppler * b.n) / n,
                                  a.fresh or b.fresh, ground, centroid_age=centroid_age)
            active[j] = False
            candidates[j, :] = candidates[:, j] = False
            x[i], y[i] = pos
            near = active & (np.abs(x - x[i]) < dist) & (np.abs(y - y[i]) < dist)
            candidates[:i, i], candidates[i, i + 1:] = near[:i], near[i + 1:]
            break
        else:
            return [c for c, keep in zip(clusters, active) if keep]


def _resolves_incumbents(a, b, separation, incumbents):
    if len(incumbents) < 2 or separation < GHOST_SAME_M or a.fresh or b.fresh:
        return False

    def unique_match(pos):
        match = None
        for tr in incumbents:
            if math.dist(pos, tr._pos) < separation / 2:
                if match is not None:
                    return None
                match = tr
        return match

    first = unique_match(a.pos)
    second = unique_match(b.pos) if first is not None else None
    return second is not None and second.id != first.id


@lru_cache(maxsize=1)
def _warm_assignment():
    # Keep SciPy's expensive first optimize import out of the first matching radar frame.
    assign(np.zeros((1, 1)), 1.0)


def assign(cost, big):
    """
    Minimum-cost one-to-one assignment, ignoring pairs that cost big.

    Hungarian (scipy) when available.
    """
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        return [(r, c) for r, c in zip(rows, cols) if cost[r, c] < big]
    except ImportError:   # greedy on the same costs
        out, used_r, used_c = [], set(), set()
        for r, c in sorted(zip(*np.nonzero(cost < big)), key=lambda rc: cost[rc]):
            if r not in used_r and c not in used_c:
                out.append((r, c))
                used_r.add(r)
                used_c.add(c)
        return out


def predict(tr, t):
    """Where tr should be at t: constant velocity for short gaps, last position for long ones."""
    dt = t - tr.last
    return tr._pos + tr.vel * dt if dt < PREDICT_S else tr._pos


def clamp_speed(vel):
    speed = np.linalg.norm(vel)
    return vel * (MAX_SPEED / speed) if speed > MAX_SPEED else vel


def ground_doppler(pts, sensor_xy, sensor_vel):
    """
    Radial velocity of each point with the radar's own motion removed: 0 for static things.

    The TI radar reports (target velocity - radar velocity) . ray, positive away from the radar
    (checked on the room recordings: the sign matches each walker's range change). Adding the
    radar velocity's component along the ray leaves the target's own. Planar: the ray's
    elevation is ignored (under 6 % of the radar speed within 20 deg).
    """
    ray = pts[:, :2] - np.asarray(sensor_xy, dtype=float)
    r = np.hypot(ray[:, 0], ray[:, 1])
    along = np.divide(ray @ np.asarray(sensor_vel, dtype=float), r,
                      out=np.zeros(len(pts)), where=r > 1e-6)
    return pts[:, V_COL] + along
