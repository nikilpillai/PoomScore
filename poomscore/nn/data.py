"""Turn pose keypoints and PoomScore's hold tables into training data for PoomNet.

One "form" = one performance filmed by one or two cameras (Mendeley: a frontal and a lateral camera,
recorded at the same time). For every frame we build:

  x       [T, J, 5]  per joint: x, y (centred on the hips, in torso lengths), confidence, vx, vy
                     (vx, vy = the joint's movement in the image since the last frame, NOT hip-relative,
                     so the network sees the whole body travel and the feet settle at a stop)
  phase   [T]        1 inside a hold (a stop), 0 while moving
  stance  [T]        stance class of the hold the frame belongs to; -1 while moving (ignored in the loss)
  meas    [T, 3]     the hold's two-camera measurements: length_fl, width_fl, knee_deg / 100 (NaN outside)
  hold    [T]        hold index, -1 while moving

Labels come for free: the stance is the one the form's move list expects at that hold (the demonstrators
perform the form correctly), and the measurements are PoomScore's two-camera fusion. The holds themselves
are PoomScore's detected stops until a person has checked them (labels/holds_checked/ when present).
"""
import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Halpe-26: 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees,
# 15/16 ankles, 17 head, 18 neck, 19 hip centre, 20/21 big toes, 22/23 small toes, 24/25 heels
N_JOINTS = 26
LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (20, 21), (22, 23), (24, 25)]
MIRROR = np.arange(N_JOINTS)
for a, b in LR_PAIRS:
    MIRROR[a], MIRROR[b] = b, a

# Six classes: the five stances with enough examples, and everything else (kkoa, juchum, oen, moa seogi).
CLASSES = ['ap_gubi', 'ap_seogi', 'dwit_gubi', 'naranhi', 'beom_seogi', 'other']
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
MEAS = ['length_fl', 'width_fl', 'knee_deg']
MEAS_SCALE = np.array([1.0, 1.0, 100.0], np.float32)
VIEWS = ('frontal', 'lateral')


def stance_class(name):
    return CLASS_ID.get(str(name), CLASS_ID['other'])


def normalise(native):
    """native [T, 26, 3] pixels + confidence -> [T, 26, 5]: hip-centred, torso-scaled x, y, conf, and the
    joint's absolute image velocity vx, vy (torso lengths per frame)."""
    kp = native.astype(np.float32).copy()
    conf = np.nan_to_num(kp[..., 2], nan=0.0)
    xy = kp[..., :2]
    hip = np.nanmean(xy[:, [11, 12]], axis=1)                       # [T, 2]
    sho = np.nanmean(xy[:, [5, 6]], axis=1)
    torso = np.nanmedian(np.linalg.norm(sho - hip, axis=1))
    if not np.isfinite(torso) or torso <= 0:
        torso = 1.0
    # fill frames with no hip estimate by carrying the last known centre
    hip = pd.DataFrame(hip).ffill().bfill().to_numpy(np.float32)
    rel = (xy - hip[:, None, :]) / torso
    rel = np.nan_to_num(rel, nan=0.0)
    absolute = pd.DataFrame((xy / torso).reshape(len(xy), -1)).ffill().bfill().fillna(0).to_numpy().reshape(xy.shape)
    vel = np.zeros_like(rel)
    vel[1:] = absolute[1:] - absolute[:-1]
    return np.concatenate([rel, conf[..., None], vel], axis=-1).astype(np.float32)


def resample(x, src):
    """Take frames src (sorted indices) of x [T, J, 5], keeping the absolute velocities exact."""
    pos = np.cumsum(x[..., 3:5], axis=0)          # absolute position, up to a constant
    y = x[src].copy()
    p = pos[src]
    y[1:, :, 3:5] = p[1:] - p[:-1]
    y[0, :, 3:5] = 0
    return y


@dataclass
class Form:
    name: str                     # e.g. taegeuk_3
    views: dict                   # view -> x [T, 26, 5]
    phase: np.ndarray
    stance: np.ndarray
    meas: np.ndarray
    hold: np.ndarray
    holds: pd.DataFrame
    fps: float = 30.0
    extra: dict = field(default_factory=dict)

    @property
    def T(self):
        return len(self.phase)

    def x(self, view):
        """Input for one view ('frontal', 'lateral') or both ('both': the two skeletons side by side, 52 joints)."""
        if view == 'both':
            return np.concatenate([self.views['frontal'], self.views['lateral']], axis=1)
        return self.views[view]


def _form_name(path):
    m = re.search(r'Taegeuk_(\d)', os.path.basename(path))
    return f'taegeuk_{m.group(1)}' if m else None


def load_mendeley(kp_dir, holds_dir, checked_dir=None):
    """Load every form that has both camera files and a hold table. Returns a list of Form, sorted by name."""
    files = {}
    for p in glob.glob(os.path.join(kp_dir, '*rtmpose_halpe26.npz')):
        name = _form_name(p)
        view = 'frontal' if '_Frontal_' in os.path.basename(p) else 'lateral'
        if name:
            files.setdefault(name, {})[view] = p
    forms = []
    for name in sorted(files):
        hp = os.path.join(checked_dir, f'{name}_holds.csv') if checked_dir else None
        if not (hp and os.path.exists(hp)):
            hp = os.path.join(holds_dir, f'{name}_holds.csv')
        if set(files[name]) != set(VIEWS) or not os.path.exists(hp):
            continue
        raw = {v: np.load(files[name][v]) for v in VIEWS}
        fps = float(raw['frontal']['fps'])
        T = min(len(raw[v]['native']) for v in VIEWS)
        views = {v: normalise(raw[v]['native'][:T]) for v in VIEWS}
        holds = pd.read_csv(hp)
        phase = np.zeros(T, np.int64)
        stance = np.full(T, -1, np.int64)
        meas = np.full((T, 3), np.nan, np.float32)
        hold = np.full(T, -1, np.int64)
        for i, h in holds.iterrows():
            a, b = int(round(h.t_start * fps)), min(T - 1, int(round(h.t_end * fps)))
            phase[a:b + 1] = 1
            stance[a:b + 1] = stance_class(h.expected_stance)
            meas[a:b + 1] = np.array([h.get(m, np.nan) for m in MEAS], np.float32) / MEAS_SCALE
            hold[a:b + 1] = i
        forms.append(Form(name, views, phase, stance, meas, hold, holds, fps))
    return forms


def subsample(form, step):
    """Keep every step-th frame (30 fps -> 15 fps for step 2); velocities are recomputed at the new rate."""
    if step == 1:
        return form
    src = np.arange(0, form.T, step)
    views = {v: resample(x, src) for v, x in form.views.items()}
    return Form(form.name, views, form.phase[::step], form.stance[::step], form.meas[::step], form.hold[::step],
                form.holds, form.fps / step, form.extra)


def windows(T, size=64, stride=16):
    """Start frames of the sliding windows that cover [0, T) (the last one is pushed back to end at T)."""
    if T <= size:
        return [0]
    starts = list(range(0, T - size + 1, stride))
    if starts[-1] != T - size:
        starts.append(T - size)
    return starts


def lofo_splits(forms):
    """Leave-one-form-out: yields (test_form_name, train_forms, test_form)."""
    for f in forms:
        yield f.name, [g for g in forms if g.name != f.name], f
