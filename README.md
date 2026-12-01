# Human_Presence_Detection
Using mmWave Radar in Unitree B2, we aim to develop a mobile human presence detection platform.

# Testing

## Docker (no ROS 2 install needed)

`scripts/docker_test.sh` builds `docker/Dockerfile` (ROS 2 Humble), starts a throwaway PostgreSQL 14 on a private network, then runs `colcon build` and `colcon test` for `b2_radar` and `rigsa_alpha`. Run it from bash or WSL:

```bash
./scripts/docker_test.sh                                  # about 1 min with a cached image
./scripts/docker_test.sh --packages-select rigsa_alpha    # extra arguments go to colcon test
```

The repo is mounted read-only and built in a container-local copy, so no `build/`, `install/` or `log/` appears in the tree. The image has pytest, numpy, scipy, psycopg2, pyserial, rosbag2, Qt (`python_qt_binding`, used offscreen) and MuJoCo `3.17.0`.

If the script fails with `cannot execute: required file not found`, the checkout has CRLF line endings (Windows with `core.autocrlf=true`). `.gitattributes` forces LF for `*.sh`; re-checkout the file with `git rm --cached scripts/docker_test.sh && git checkout -- scripts/docker_test.sh`.

## Ubuntu 22.04 with ROS 2 Humble

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select b2_radar rigsa_alpha
source install/setup.bash
colcon test --packages-select b2_radar rigsa_alpha --event-handlers console_direct+
colcon test-result --verbose
```

Without MuJoCo or `python_qt_binding`, `src/rigsa_alpha/test/conftest.py` leaves out the three test files that need them, so a plain setup runs 229 tests instead of 339.

## Continuous integration

`.github/workflows/tests.yml` runs two jobs on every push and pull request: `lint` (`ament_flake8 src`) and `test` (colcon build and test against a `postgres:14` service, with the same Qt and MuJoCo packages). Current state: 339 tests, 0 failures, 0 skipped.

## Operator panel from a radar recording

With the workspace built and sourced, run from the repo root on a machine
with a desktop session:

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=none radar:=bag \
  bag:="$PWD/bags/s7_four" \
  detector_params:="$PWD/src/rigsa_alpha/params/room_improved.yaml" \
  rviz:=false panel:=true event_log:=true
```

No robot, radar, or MuJoCo viewer is needed. The detector generates new alerts
from the recorded clouds; bag playback loops by default. Use `bags/s2_one`
for the single-person recording. The event logger and panel share the same
local event store (PostgreSQL if configured, otherwise SQLite on this host).
In this mode the footer can show active radar input without a robot status
heartbeat. For an acknowledgment check, verify the status in Recent events
and on `/tracks`, not only the color of the current alert.

The operator window includes a radar-relative plot of current tracks. A gold
ring identifies the track associated with the displayed alert. Alert range
and bearing are the values at detection time; the plot continues to show the
track's current position. Turn on **Show raw radar returns** to inspect returns
separately from tracked people. If radar or track updates stop for three
seconds, the plot marks that feed stale. RViz is optional for debugging.

Select a row in **Recent events** to see the saved robot position and heading,
and the estimated person position, at detection time in the `map` frame.
The newest event is shown when no row is selected. These saved coordinates
remain visible even when live radar data goes stale. Room-bag coordinates
use the local test frame; they are not positions in a surveyed building.
To handle an older detection from the active run, select it in **Recent
events** and check the **Selected event** label before clicking
**Acknowledge** or **False alarm**. **Use latest alert** clears the selection.

# Software Implementation Tasks
Tasks per Sprint - Current Progress

## Sprint 4
- PB09 - Done and Merged to Dev in PR2
- PB11 - Done
- PB12 - Done
- PB17 - Done

## Sprint 5
- PB08 - Hardware Mounting Bracket - In progress - Jaime
- PB13 - Improvements in Radar to allow more precises multi tracking - To Do - Eduardo, Djordje
