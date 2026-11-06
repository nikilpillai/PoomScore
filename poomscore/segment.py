"""Find stance holds: stretches where both feet are planted and still.

A hold ends each stepping movement. Movements done in place (e.g. Taegeuk 1 moves 5-6, block then
punch in the same Ap-gubi) share one hold, which is why forms are written as a list of holds.
"""
from dataclasses import dataclass

import numpy as np

from .geometry import smooth
from .joints import J

STILL_FOOT_SPEED = 0.20   # torso lengths / s (same threshold as the bake-off notebook)
MIN_HOLD_S = 0.20         # shorter stillness is a pass-through, not a stance
STEP_MIN_DISP_FL = 0.15   # a foot "step" must move at least this many foot lengths


@dataclass
class Hold:
    start: int
    end: int          # inclusive
    fps: float

    @property
    def t_start(self):
        return self.start / self.fps

    @property
    def t_end(self):
        return self.end / self.fps

    @property
    def duration(self):
        return (self.end - self.start + 1) / self.fps

    def core(self):
        """Middle 60% of the hold: skip the landing and the push-off."""
        n = self.end - self.start + 1
        a = self.start + int(0.2 * n)
        b = max(a, self.end - int(0.2 * n))
        return np.arange(a, b + 1)


def track_speed(track, fps, scale):
    """Speed in scale-units/s from a central difference over ~0.1 s of the smoothed track (beats keypoint jitter)."""
    tr = smooth(track)
    k = max(1, int(round(0.1 * fps)))
    v = np.zeros(len(tr))
    if len(tr) > 2 * k:
        v[k:-k] = np.linalg.norm(tr[2 * k:] - tr[:-2 * k], axis=1) / (2 * k)
        v[:k], v[-k:] = v[k], v[-k - 1]
    return v * fps / scale


def foot_speeds(kp, fps, torso):
    return np.stack([track_speed(kp[:, J[f'{s}_ankle'], :2], fps, torso) for s in 'lr'], 1)   # (T, 2)


def find_holds(kp, fps, torso, still=STILL_FOOT_SPEED, min_hold_s=MIN_HOLD_S):
    sp = foot_speeds(kp, fps, torso)
    is_still = (sp < still).all(1)
    holds, t, T = [], 0, len(is_still)
    min_len = max(2, int(round(min_hold_s * fps)))
    while t < T:
        if is_still[t]:
            s = t
            while t < T and is_still[t]:
                t += 1
            if t - s >= min_len:
                holds.append(Hold(s, t - 1, fps))
        else:
            t += 1
    return holds


def foot_lift(tr, foot_px):
    """How far the ankle is above its ground line, in foot lengths, for each frame of a step.

    The ground line runs from where the foot was planted to where it lands, following the foot's
    horizontal progress, so a camera looking down at an angle (feet nearer the lens sit lower in the image)
    doesn't make a foot that slides on the floor look lifted.
    """
    ok = np.flatnonzero(np.isfinite(tr[:, 0]) & np.isfinite(tr[:, 1]))
    if len(ok) < 2:
        return np.full(len(tr), np.nan)
    (x0, y0), (x1, y1) = tr[ok[0]], tr[ok[-1]]
    if abs(x1 - x0) > 0.2 * foot_px:
        frac = np.clip((tr[:, 0] - x0) / (x1 - x0), 0, 1)
    else:
        frac = np.clip((np.arange(len(tr)) - ok[0]) / max(ok[-1] - ok[0], 1), 0, 1)
    ground = y0 + frac * (y1 - y0)
    return (ground - tr[:, 1]) / foot_px     # image y grows downward


def count_steps(kp, a, b, fps, torso, foot_px):
    """Number of separate steps each foot takes between frames a and b (exclusive). Returns {'l': n, 'r': n}.

    A step is one moving stretch of the ankle. Inside a stretch, a speed dip to <60% of the humps on both
    sides while the foot is back on the ground is a second placement (the foot moved twice). A dip while the
    foot is in the air is the top of one step seen from the front/back, not a second step.
    """
    out = {}
    sp = foot_speeds(kp, fps, torso)
    for i, s in enumerate('lr'):
        v = sp[a:b, i]
        moving = v >= STILL_FOOT_SPEED
        tr = kp[a:b, J[f'{s}_ankle'], :2]
        lift = foot_lift(tr, foot_px)
        # close short pauses that happen in the air (top of a step seen end-on)
        gap = max(1, int(round(0.25 * fps)))
        idx = np.flatnonzero(moving)
        for p0, p1 in zip(idx[:-1], idx[1:]):
            if 1 < p1 - p0 <= gap and np.nanmax(lift[p0:p1]) > 0.1:
                moving[p0:p1] = True
        n, t = 0, 0
        while t < len(moving):
            if not moving[t]:
                t += 1
                continue
            s0 = t
            while t < len(moving) and moving[t]:
                t += 1
            seg = tr[s0:t][np.isfinite(tr[s0:t, 0])]
            if len(seg) < 2 or np.ptp(seg, axis=0).max() / foot_px < STEP_MIN_DISP_FL:
                continue
            n += 1
            vs = v[s0:t]
            for k in range(2, len(vs) - 2):
                if vs[k] <= vs[k - 1] and vs[k] <= vs[k + 1]:
                    left, right = vs[:k].max(), vs[k + 1:].max()
                    up = lift[s0 + k] if np.isfinite(lift[s0 + k]) else 1.0
                    if vs[k] < 0.6 * min(left, right) and up < 0.1:
                        n += 1
        out[s] = n
    return out
