"""Feet on the mat from ONE camera, using the mat as the ruler (World Championships broadcast footage).

Why: the Mendeley set has a front and a side camera, so floor.py reads each foot's East-West position from one
and its North-South position from the other. Competition streams have one fixed camera, usually front-diagonal.
But the feet stand on a flat mat of known size. Four or more image points with known floor positions (mat
corners, the centre mark, tape lines), read once per court camera from any frame, give a homography
H: image -> floor. Points that touch the floor (heel, big toe) then map to their true floor position from a
single view, at any camera angle. Ankles sit ~8 cm above the mat, so they are only a fallback.

Floor axes: metres, x East, y North. North = the judges' side = the way the athlete faces in Junbi.
Lengths are then divided by the athlete's own foot length (measured from the same mapping), so the stance ranges
in config/stances.yaml apply unchanged.

Calibration file (one per court camera; see docs/competition_video.md):

    camera_look: N        # compass direction the camera looks (only used to pick which stances show the knee)
    points:               # [image_u_px, image_v_px, floor_x_m, floor_y_m], at least 4, not all on one line
      - [412, 903, -5, -5]
      - [1540, 911, 5, -5]
      - [1366, 401, 5, 5]
      - [560, 396, -5, 5]
"""
from dataclasses import dataclass

import numpy as np
import yaml

from . import floor as FL
from . import geometry as G
from .joints import J

FOOT_M_DEFAULT = 0.25          # adult foot; used when heel and toe are never both seen
FOOT_M_RANGE = (0.17, 0.32)    # outside this a measured foot length is a keypoint glitch


@dataclass
class MatCal:
    H: np.ndarray                 # 3x3, image px -> floor m
    look: str = None              # camera direction (compass), optional
    foot_m: float = FOOT_M_DEFAULT
    rms_m: float = 0.0            # reprojection error of the calibration points
    note: str = ''


def fit_homography(img_pts, floor_pts):
    """Direct linear transform with Hartley normalisation. img_pts, floor_pts: (n, 2), n >= 4."""
    img, flo = np.asarray(img_pts, float), np.asarray(floor_pts, float)
    if len(img) < 4 or len(img) != len(flo):
        raise ValueError('need at least 4 matching image/floor points')

    def norm(p):
        c = p.mean(0); s = np.sqrt(2) / (np.linalg.norm(p - c, axis=1).mean() + 1e-12)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    Ti, Tf = norm(img), norm(flo)
    a = (Ti @ np.c_[img, np.ones(len(img))].T).T
    b = (Tf @ np.c_[flo, np.ones(len(flo))].T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tf) @ Hn @ Ti
    return H / H[2, 2]


def to_floor(H, pts):
    """(n, 2) image px -> (n, 2) floor m. NaN in, NaN out."""
    p = np.atleast_2d(np.asarray(pts, float))
    q = (H @ np.c_[p, np.ones(len(p))].T).T
    return q[:, :2] / q[:, 2:3]


def load(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    pts = np.asarray(d['points'], float)
    H = fit_homography(pts[:, :2], pts[:, 2:4])
    rms = float(np.sqrt(np.mean(np.sum((to_floor(H, pts[:, :2]) - pts[:, 2:4]) ** 2, 1))))
    return MatCal(H, d.get('camera_look'), float(d.get('foot_m', FOOT_M_DEFAULT)), rms,
                  f'{len(pts)} points, reprojection error {100 * rms:.1f} cm')


def _contact(w, cal, frames, s):
    """Floor position (m) of one foot over the frames: heel-toe midpoint where both are seen, else ankle."""
    k = w.kp[frames]
    heel, toe, ank = k[:, J[f'{s}_heel']], k[:, J[f'{s}_toe']], k[:, J[f'{s}_ankle']]
    both = (heel[:, 2] >= 0.3) & (toe[:, 2] >= 0.3)
    if both.mean() >= 0.5:
        mid = (heel[both, :2] + toe[both, :2]) / 2
        return np.median(to_floor(cal.H, mid), 0)
    ok = ank[:, 2] >= 0.3
    if ok.mean() >= 0.5:
        return np.median(to_floor(cal.H, ank[ok, :2]), 0)
    return np.array([np.nan, np.nan])


def foot_length_m(w, cal, holds):
    """The athlete's foot length (m): median heel-to-toe floor distance over all holds, both feet.

    The heel keypoint sits a couple of centimetres above the mat, and a low camera turns height into apparent
    depth. So feet that point across the image (heel-to-toe mostly horizontal in pixels) are used when there
    are enough of them: their length runs across the line of sight and the height barely changes it.
    """
    across, every = [], []
    for h in holds:
        k = w.kp[h.core()]
        for s in 'lr':
            heel, toe = k[:, J[f'{s}_heel']], k[:, J[f'{s}_toe']]
            ok = (heel[:, 2] >= 0.3) & (toe[:, 2] >= 0.3)
            if ok.sum() < 2:
                continue
            d = np.linalg.norm(to_floor(cal.H, toe[ok, :2]) - to_floor(cal.H, heel[ok, :2]), axis=1)
            duv = toe[ok, :2] - heel[ok, :2]
            good = (d >= FOOT_M_RANGE[0]) & (d <= FOOT_M_RANGE[1])
            every.extend(d[good])
            across.extend(d[good & (np.abs(duv[:, 0]) > 2 * np.abs(duv[:, 1]))])
    L = across if len(across) >= 10 else every
    return (float(np.median(L)), len(L)) if len(L) >= 10 else (cal.foot_m, len(L))


def floor_feet(w, cal, frames):
    """{'l': (E, N), 'r': (E, N)} in the athlete's foot lengths."""
    return {s: _contact(w, cal, frames, s) / cal.foot_m for s in 'lr'}


def toe_vector(w, cal, frames):
    vec, n = np.zeros(2), 0
    k = w.kp[frames]
    for s in 'lr':
        heel, toe = k[:, J[f'{s}_heel']], k[:, J[f'{s}_toe']]
        ok = (heel[:, 2] >= 0.3) & (toe[:, 2] >= 0.3)
        if ok.mean() < 0.5:
            continue
        d = np.median(to_floor(cal.H, toe[ok, :2]) - to_floor(cal.H, heel[ok, :2]), 0) / cal.foot_m
        L = float(np.linalg.norm(d))
        if np.all(np.isfinite(d)) and FL.FOOT_LEN_OK[0] <= L <= FL.FOOT_LEN_OK[1]:
            vec += d / L; n += 1
    return (vec if n else np.array([np.nan, np.nan])), n


def measure(w, cal, hold, expected=None, line='along'):
    c = hold.core()
    feet = floor_feet(w, cal, c)
    d = feet['l'] - feet['r']
    if not np.all(np.isfinite(d)):
        return None
    toe_vec, n_toes = toe_vector(w, cal, c)
    # one camera shows a knee's bend only when the leg is near profile to it
    fe = G.vec(expected['facing']) if expected is not None else (
        np.array([1.0, 0.0]) if abs(d[0]) >= abs(d[1]) else np.array([0.0, 1.0]))
    knee = None
    if cal.look and abs(float(fe @ G.image_right(cal.look))) > 0.7:
        knee = FL.knee_min(w, c)
    return FL.measure_from_feet(feet, toe_vec, n_toes, knee, w.name if knee is not None else 'none', expected,
                                line, cams='mat homography')
