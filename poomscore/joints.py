"""Common 16-joint layout shared by every pose model (same as the M0.3 bake-off notebook)."""

COMMON = ['l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist',
          'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle',
          'l_heel', 'r_heel', 'l_toe', 'r_toe']
J = {n: i for i, n in enumerate(COMMON)}

# Index of each COMMON joint in each model's native output (None = model lacks it)
MAPS = {
    # MediaPipe BlazePose 33: 29/30 heels, 31/32 foot_index (toe)
    'mediapipe_heavy': [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    # Halpe26: 5-16 same as COCO, 20/21 big toes, 24/25 heels
    'rtmpose_halpe26': [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 25, 20, 21],
    # COCO-17: no feet
    'yolo26_pose': [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, None, None, None, None],
}

# Confidence cutoffs per library (not calibrated across models)
CONF_THR = {'mediapipe_heavy': 0.5, 'rtmpose_halpe26': 0.3, 'yolo26_pose': 0.5}

SIDES = {'L': 'l', 'R': 'r'}
