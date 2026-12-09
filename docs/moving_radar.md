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
