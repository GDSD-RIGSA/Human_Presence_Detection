# Moving radar in simulation

## Free-drive detection

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=scripted radar:=sim \
  free_drive:=true radar_gui:=true panel:=true event_log:=true rviz:=false
```

In **Arena map**, click the map and hold **W/S** to drive forward/back or
**A/D** to turn (arrow keys also work). People detection runs while driving
and while parked, without pressing Scan. **Scan once** and **Scan while
parked** are optional: they hold the simulated robot and record a scan stop.
**Stop scan** releases a parked scan. The people detector masks known arena
walls, including a short wall ahead and to the right of the start.

## Obstacle map

Gold dots are current radar returns; orange squares mark 40 cm cells hit in at
least three distinct frames within two seconds. Cells fade after six seconds
without reconfirmation. The map uses the radar pose at each cloud timestamp
and updates while driving. It uses unlabeled radar returns, not the wall
layout. **Live B2** uses its continuous radar preview for the same display.

Unmarked space is unknown. The obstacle map does not classify walls, warn
about collisions, or control motion.

## MuJoCo moving-radar replay

Run a straight drive followed by a left turn, first with a fixed wall only,
then with a crossing person. This runs headless; it needs the project's
MuJoCo and Python dependencies but no robot, ROS launch, or display.

```bash
python3 src/rigsa_alpha/tools/simulate_motion.py --out ~/rigsa_bags/mujoco_motion
```

`empty.npz` and `crossing.npz` contain frame times, exact radar pose and
velocity, person truth, and raw and compensated points (`x`, `y`, `z`,
intensity, radial velocity). For frame `i`, slice either point array using
`frame_offsets[i:i+2]` as the start and end indices. The report compares
combined pose and Doppler compensation off/on using the same returns.
Wall candidates are selected by distance to the known wall for scoring only;
the detector does not receive wall or person ground truth.

The route is scripted and compensation uses exact simulated radar pose and
velocity, including the radar mount's motion during the turn. This does not
test odometry interpolation, drift, hardware Doppler, or obstacle warnings.

## MuJoCo live 3D acceptance

```bash
source /opt/ros/humble/setup.bash
QT_QPA_PLATFORM=offscreen ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=46 \
  python3 src/rigsa_alpha/tools/simulate_live_3d.py --out ~/rigsa_bags/mujoco_live_3d
```

In an unused ROS domain, publish MuJoCo radar frames and TF through the Live
B2 dashboard path. The scripted drive turns while changing pitch, roll, and
height. Runs cover an empty scene, a stationary person, TF delayed by 200 ms,
and a two-second TF outage. The outage check requires stale status, stopped
capture, and recovery of the preview. Each run saves a dashboard PNG.
Projection error is measured against exact-pose reprojection, not wall
position error. The separate offline people score uses no wall mask and
does not represent live operator alerts. This test injects delivery timing
in one process; it does not model odometry drift or network transport.

The acceptance run uses the free-drive simulator's 13 dB people filter
without a wall mask. It checks for zero false alerts and continued tracking
of the stationary person. The filter is tuned to MuJoCo's intensity model;
it does not change the TI hardware settings or filter the obstacle layer.

## MuJoCo ramp test

```bash
python3 src/rigsa_alpha/tools/simulate_ramp.py --out ~/rigsa_bags/mujoco_ramp
```

The same scripted drive runs on level, +12°, and −12° surfaces with a wall
and 30 cm obstacle on a fixed landing. The report separates wall alignment
from coverage (frames with simulated ray hits on the wall or block).
The CSVs compare
dashboard obstacle cells using the current map-height filter and an offline
filter given the exact simulated ground height. The ground height is not
estimated by the radar. This test does not model gait or braking.

To compare fixed mount pitch at the same radar height and position:

```bash
python3 src/rigsa_alpha/tools/simulate_ramp.py --mount-sweep \
  --out ~/rigsa_bags/mujoco_mount_sweep
```

The sweep runs +5°, 0°, −5°, −10°, −15°, and −20° relative to the body
(negative points down) across all three slopes and eight noise seeds.
`mount_sweep.csv` records coverage, wall alignment, and the longest gap
without a low-obstacle return for each run. Hit labels are simulator
ground truth used only for scoring; the obstacle grid still receives
unlabeled noisy points. These results do not set the real radar mount.
