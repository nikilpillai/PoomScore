# Mat calibrations (one per court camera)

Single-camera competition video is scored on the mat's floor plane (`poomscore/mat.py`). For each court
camera, read 4 or more points whose floor position you know and save them here as `<event>_<court>.yaml`:

```yaml
camera_look: N        # compass direction the camera looks; N = from behind the athletes toward the judges
points:               # [image_u_px, image_v_px, floor_x_m, floor_y_m]; x East, y North (toward the judges)
  - [412, 903, -5, -5]    # back-left corner of the 10 x 10 m contest area, as the athlete faces the judges
  - [1540, 911, 5, -5]    # back-right
  - [1366, 401, 5, 5]     # front-right (judges' side)
  - [560, 396, -5, 5]     # front-left
```

Get the pixel positions from one frame: `python scripts/mat_frame.py <clip.mp4> <seconds> frame.png`
draws a pixel grid on that frame. The camera must not move or zoom during the clip; if the broadcast cuts
between cameras, trim the clip to one camera. `score.py` reports the reprojection error of the points in the
log (`meta.mat.note`); above 15 cm it raises a `mat_calibration` review flag.

The contest area is 10 x 10 m for WT events (USATKD slide 14: "10m x 10m"). If the corners are hidden, the
centre mark and the midpoints of the boundary lines work as well; use more than 4 points when you can.
