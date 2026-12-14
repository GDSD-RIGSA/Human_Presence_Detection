"""Planar radar ego motion from static returns, backed by a TF velocity."""
import numpy as np

_MIN_INLIERS = 15
_INLIER_ERROR = 0.15  # m/s, just over one AWR1443 Doppler bin
_MIN_SPREAD = np.deg2rad(30)
_MIN_PAIR_DET = np.sin(_MIN_SPREAD / 2)
_MAX_CONDITION = 5.0
_MAX_TF_CORRECTION = 0.5  # m/s; reject a competing consensus far from the odometry
_MIN_GAIN = 0.04  # m/s; don't trade adequate TF compensation for sub-bin changes
# Fixed samples keep live/replay deterministic without drawing a new random sequence per cloud.
_PAIR_SAMPLES = np.random.default_rng(0).random((64, 2))


def refine_ego_velocity(pts, sensor_xy, tf_velocity, max_range):
    """Use a well-supported Doppler fit near TF, or keep the TF velocity (map-frame XY)."""
    if len(pts) < _MIN_INLIERS:
        return tf_velocity
    ray = pts[:, :2] - sensor_xy
    radius = np.hypot(ray[:, 0], ray[:, 1])
    # Exclude near-field artifacts and points outside the detector's range. Do not apply its
    # background mask, height/SNR gates or static filter: those can remove useful wall returns.
    valid = (radius >= 0.3) & np.isfinite(radius) & np.isfinite(pts[:, 4])
    if max_range > 0:
        valid &= radius <= max_range
    doppler = pts[valid, 4]
    n = len(doppler)
    if n < _MIN_INLIERS:
        return tf_velocity
    ray = ray[valid] / radius[valid, None]
    # A broad majority is less likely to be a group of moving targets or multipath.
    required = max(_MIN_INLIERS, (3 * n + 4) // 5)
    first, second = (_PAIR_SAMPLES * n).astype(int).T
    a, b = ray[first], ray[second]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(det) >= _MIN_PAIR_DET
    if not valid.any():
        return tf_velocity
    a, b, det = a[valid], b[valid], det[valid]
    # For a static reflector, measured Doppler is negative ego velocity along its ray.
    da, db = -doppler[first[valid]], -doppler[second[valid]]
    candidates = np.array([da * b[:, 1] - db * a[:, 1], a[:, 0] * db - b[:, 0] * da]) / det
    error = np.abs(ray @ candidates + doppler[:, None])
    inliers = error < _INLIER_ERROR
    counts = inliers.sum(axis=0)
    most = counts.max()
    if most < required:
        return tf_velocity
    tied = np.flatnonzero(counts == most)
    best = tied[0] if len(tied) == 1 else tied[np.argmin(error[:, tied].sum(axis=0))]
    keep = inliers[:, best]
    vel = np.linalg.lstsq(ray[keep], -doppler[keep], rcond=None)[0]
    keep = np.abs(ray @ vel + doppler) < _INLIER_ERROR
    if np.count_nonzero(keep) < required:
        return tf_velocity
    u = ray[keep]
    # Two narrow bearing groups can be two people walking in step. Require support at least
    # one beam (~15 deg) from both edges, not just a wide separation between the edges.
    x, y = u[0]
    bearing = np.arctan2(x * u[:, 1] - y * u[:, 0], u @ u[0])
    margin = _MIN_SPREAD / 2
    interior = (bearing >= bearing.min() + margin) & (bearing <= bearing.max() - margin)
    if np.count_nonzero(interior) < 3:
        return tf_velocity
    vel, _, _, s = np.linalg.lstsq(u, -doppler[keep], rcond=None)
    if (s[0] > _MAX_CONDITION * s[1]
            or np.linalg.norm(vel - tf_velocity) > _MAX_TF_CORRECTION):
        return tf_velocity
    # Compare both models on the same consensus; a fit that only explains an extra marginal
    # return is not enough reason to change a TF estimate that already explains the clutter.
    fit_error = np.abs(ray @ vel + doppler)
    inliers = fit_error < _INLIER_ERROR
    tf_error = np.abs(ray[inliers] @ tf_velocity + doppler[inliers])
    gain = np.median(tf_error) - np.median(fit_error[inliers])
    return vel if gain >= _MIN_GAIN else tf_velocity
