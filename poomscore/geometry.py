"""Body-relative measurements from 2D keypoints (Task 7: foot placement + facing).

World frame on the mat: x = East, y = North, z = up. The form's front (where the athlete faces at
Junbi, toward the judges) is North. A camera is described only by the floor direction it looks along
(e.g. a frontal camera standing in front of the athlete looks 'S'). With that, one 2D view gives:

  * facing direction f (from hip/shoulder width + which way the toes point)
  * the stance vector component along the image's horizontal axis r

Stance LENGTH is only visible when the athlete is side-on to that camera; stance WIDTH only when they
face toward or away from it. Each measurement says which camera could see it.
"""
import numpy as np
from scipy.ndimage import median_filter

from .joints import J

COMPASS = {'N': (0, 1), 'NE': (0.7071, 0.7071), 'E': (1, 0), 'SE': (0.7071, -0.7071),
           'S': (0, -1), 'SW': (-0.7071, -0.7071), 'W': (-1, 0), 'NW': (-0.7071, 0.7071)}


def vec(direction):
    return np.array(COMPASS[direction], float)


def image_right(look):
    """Floor direction that maps to image +x for an orthographic camera looking along `look`."""
    d = vec(look)
    return np.array([d[1], -d[0]])


def angle_between(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def nearest_compass(f):
    return min(COMPASS, key=lambda k: angle_between(f, COMPASS[k]))


# ---------------- validity / scale ----------------
def valid_mask(kp, thr):
    return np.isfinite(kp[..., 0]) & (kp[..., 2] >= thr)


def interp_nan(x):
    x = x.copy(); t = np.arange(len(x)); ok = np.isfinite(x)
    if ok.sum() >= 2:
        x[~ok] = np.interp(t[~ok], t[ok], x[ok])
    return x


def smooth(track, size=9):
    """(T, 2) median filter: removes single-frame spikes, keeps real motion. Smoothing only, never scoring."""
    return np.stack([median_filter(interp_nan(track[:, d]), size=size, mode='nearest') for d in range(2)], 1)


def torso_length(kp, v):
    ok = v[:, [J['l_shoulder'], J['r_shoulder'], J['l_hip'], J['r_hip']]].all(1)
    if ok.sum() < 5:
        return np.nan
    sh = kp[ok][:, [J['l_shoulder'], J['r_shoulder']], :2].mean(1)
    hp = kp[ok][:, [J['l_hip'], J['r_hip']], :2].mean(1)
    return float(np.median(np.linalg.norm(sh - hp, axis=1)))


def leg_length(kp, v):
    """95th percentile of hip-knee + knee-ankle over the video (legs are near-vertical, so little foreshortening)."""
    vals = []
    for s in 'lr':
        h, k, a = J[f'{s}_hip'], J[f'{s}_knee'], J[f'{s}_ankle']
        ok = v[:, h] & v[:, k] & v[:, a]
        L = (np.linalg.norm(kp[ok, h, :2] - kp[ok, k, :2], axis=1) +
             np.linalg.norm(kp[ok, k, :2] - kp[ok, a, :2], axis=1))
        vals.append(L)
    vals = np.concatenate(vals) if vals else np.array([])
    return float(np.percentile(vals, 95)) if len(vals) >= 10 else np.nan


def full_widths(kp, v):
    """Hip and shoulder widths when square to the camera (95th pct of |dx|)."""
    out = {}
    for part in ('hip', 'shoulder'):
        a, b = J[f'l_{part}'], J[f'r_{part}']
        ok = v[:, a] & v[:, b]
        dx = np.abs(kp[ok, b, 0] - kp[ok, a, 0])
        out[part] = float(np.percentile(dx, 95)) if ok.sum() >= 10 else np.nan
    return out


# ---------------- facing ----------------
def facing_components(frame_kp, widths, v_row):
    """Return (a, b, quality): a = cos(angle between facing and camera look), b = signed side component.

    a comes from how wide the hips/shoulders look and which side the left hip is on.
    b's sign comes from where the toes point (heel -> toe); its size from sqrt(1 - a^2).
    """
    ests = []
    for part in ('hip', 'shoulder'):
        la, rb = J[f'l_{part}'], J[f'r_{part}']
        if v_row[la] and v_row[rb] and np.isfinite(widths[part]) and widths[part] > 0:
            ests.append(np.clip((frame_kp[rb, 0] - frame_kp[la, 0]) / widths[part], -1, 1))
    if not ests:
        return np.nan, np.nan, 0.0
    a = float(np.mean(ests))
    toe_dx = []
    for s in 'lr':
        h, t = J[f'{s}_heel'], J[f'{s}_toe']
        if v_row[h] and v_row[t]:
            toe_dx.append(frame_kp[t, 0] - frame_kp[h, 0])
    sign = np.sign(np.sum(toe_dx)) if toe_dx else 0.0
    b = float(sign * np.sqrt(max(0.0, 1 - a * a)))
    # side-on frames rely on the toes; if no toe direction, quality drops
    quality = 1.0 if (abs(a) > 0.7 or sign != 0) else 0.3
    return a, b, quality


def facing_vector(a, b, look):
    d, r = vec(look), image_right(look)
    f = a * d + b * r
    n = np.linalg.norm(f)
    return f / n if n > 1e-6 else np.array([np.nan, np.nan])


# ---------------- stance ----------------
def stance_measurement(frame_kp, v_row, f, look, foot_px, knee_side=None):
    """Measure the stance in foot lengths from one camera.

    Returns dict with length_fl / width_fl (None when that camera can't see it) and front knee angle.
    Uses heel-to-heel distance; falls back to ankles if heels are missing.
    """
    r = image_right(look)
    side_on = abs(float(np.dot(f, r)))      # 1 = profile to this camera
    square = abs(float(np.dot(f, vec(look))))  # 1 = facing toward/away from this camera
    pts = {}
    for s in 'lr':
        for name in (f'{s}_heel', f'{s}_ankle'):
            if v_row[J[name]]:
                pts[s] = frame_kp[J[name], :2]; break
    out = {'length_fl': None, 'width_fl': None, 'knee_deg': None, 'side_on': side_on, 'square': square}
    if len(pts) == 2 and np.isfinite(foot_px) and foot_px > 0:
        dx = abs(pts['r'][0] - pts['l'][0]) / foot_px
        if side_on > 0.85:
            out['length_fl'] = float(dx)
        elif square > 0.85:
            out['width_fl'] = float(dx)
    if knee_side and side_on > 0.85:
        h, k, a = (J[f'{knee_side}_hip'], J[f'{knee_side}_knee'], J[f'{knee_side}_ankle'])
        if v_row[h] and v_row[k] and v_row[a]:
            out['knee_deg'] = angle_between(frame_kp[h, :2] - frame_kp[k, :2], frame_kp[a, :2] - frame_kp[k, :2])
    return out


def infer_camera_look(kp, v, widths, first_frames):
    """Guess which way a camera looks, assuming the athlete faces North during Junbi (first hold).

    Frontal camera: hips look wide. Lateral camera: hips look narrow, toes point left or right.
    """
    a_s, b_s = [], []
    for t in first_frames:
        a, b, _ = facing_components(kp[t], widths, v[t])
        if np.isfinite(a):
            a_s.append(a); b_s.append(b)
    if not a_s:
        return None
    a, b = float(np.median(a_s)), float(np.median(b_s))
    if abs(a) >= abs(b):
        return 'S' if a < 0 else 'N'   # a = dot(f, d) with f = N: facing the camera means d = S
    # f = N = b * r  ->  r = N if b > 0 -> d = W ; r = S -> d = E
    return 'W' if b > 0 else 'E'


# ---------------- crane stance (hakdari-seogi) ----------------
CRANE_SIDE_ON = 0.30   # hips narrower than this (x torso; ~0.6 square-on) = leg near profile, knee bend shows


def crane_measurement(kp, v, frames, torso_px):
    """Crane stance from one camera: which foot is raised, how high, and the standing knee's bend.

    Heights are differences of image y (down = +), so they hold for any camera that is roughly level with the
    mat, including a front-diagonal broadcast camera. The knee bend is in depth when the athlete faces the
    camera, so it is only reported from frames where the hips look narrow (body near profile to the camera).

    Returns {'gap_tl', 'lift_tl', 'knee_deg', 'raised'} (None where not measurable). gap_tl = how far the higher
    ankle is above the lower one; lift_tl = raised ankle minus standing knee (+ = above the knee); both in torso
    lengths.
    """
    gaps, lifts, knees, raised = [], [], [], []
    for t in frames:
        row, ok = kp[t], v[t]
        if not all(ok[J[n]] for n in ('l_ankle', 'r_ankle', 'l_knee', 'r_knee')):
            continue
        yl, yr = row[J['l_ankle'], 1], row[J['r_ankle'], 1]
        up, sup = ('l', 'r') if yl < yr else ('r', 'l')
        gaps.append(abs(yl - yr) / torso_px)
        lifts.append((row[J[f'{sup}_knee'], 1] - row[J[f'{up}_ankle'], 1]) / torso_px)
        raised.append(up)
        h, k, a = J[f'{sup}_hip'], J[f'{sup}_knee'], J[f'{sup}_ankle']
        if ok[J['l_hip']] and ok[J['r_hip']]:
            hip_w = np.linalg.norm(row[J['l_hip'], :2] - row[J['r_hip'], :2]) / torso_px
            if hip_w < CRANE_SIDE_ON and ok[h]:
                knees.append(angle_between(row[h, :2] - row[k, :2], row[a, :2] - row[k, :2]))
    if len(gaps) < 2:
        return {'gap_tl': None, 'lift_tl': None, 'knee_deg': None, 'raised': None}
    return {'gap_tl': float(np.median(gaps)), 'lift_tl': float(np.median(lifts)),
            'knee_deg': float(np.median(knees)) if len(knees) >= max(2, len(gaps) // 3) else None,
            'raised': max(set(raised), key=raised.count)}
