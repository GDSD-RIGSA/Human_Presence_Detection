# Replay measured radar poses

Record one stationary `/radar/points` bag per pose with the radar level.
Use the first take as the reference. List bag directory names and measured
poses in a CSV; +X is forward, +Y is left, and a right turn has negative yaw.
The planar replay does not use antenna height.

```csv
take,radar_x_m,radar_y_m,yaw_deg
A_origin,0,0,0
B_forward,0.50,0,0
C_turn,0.50,0,-15
```

```bash
source /opt/ros/humble/setup.bash
python3 src/rigsa_alpha/tools/replay_alignment.py ~/rigsa_bags/my_run \
  --poses poses.csv --target 2 -0.10 --out alignment.svg
```

Open `alignment.svg` to compare raw and aligned returns on the same scale.
Each dot summarizes a 20 cm cell hit in at least 25% of frames. The CLI
reports nearest-cell separation, not localization error. `--target` marks
the measured position and counts frames with nearby returns; those returns
may include clutter. Stationary bags do not test Doppler compensation.
