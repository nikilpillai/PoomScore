"""Augmentation for skeleton windows. Every function takes and returns x [T, J, 5] (x, y, conf, vx, vy).

J may be 26 (one camera) or 52 (two cameras side by side); mirroring swaps left and right in each block.
Labels never change: a mirrored front stance is still a front stance.
"""
import numpy as np

from .data import MIRROR, N_JOINTS, resample


def mirror(x):
    J = x.shape[1]
    idx = np.concatenate([MIRROR + k * N_JOINTS for k in range(J // N_JOINTS)])
    y = x[:, idx].copy()
    y[..., 0] *= -1
    y[..., 3] *= -1
    return y


def scale_rotate(x, rng, scale=(0.9, 1.1), max_deg=10):
    s = rng.uniform(*scale)
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32) * s
    y = x.copy()
    y[..., 0:2] = y[..., 0:2] @ R.T
    y[..., 3:5] = y[..., 3:5] @ R.T
    return y


def noise(x, rng, sd=0.005):
    y = x.copy()
    e = rng.normal(0, sd, y[..., 0:2].shape).astype(np.float32)
    y[..., 0:2] += e
    y[1:, :, 3:5] += e[1:] - e[:-1]               # the same jitter seen in the velocities
    return y


def joint_dropout(x, rng, p=0.05):
    """Hide random joints in random frames, as a pose model does when it loses a point (confidence 0)."""
    y = x.copy()
    m = rng.random(y.shape[:2]) < p
    y[m] = 0
    return y


def time_stretch(x, labels, rng, lo=0.8, hi=1.2):
    """Play the window faster or slower. labels: list of per-frame arrays resampled with nearest frame."""
    T = x.shape[0]
    r = rng.uniform(lo, hi)
    src = np.clip(np.round(np.arange(T) * r).astype(int), 0, T - 1)
    return resample(x, src), [l[src] for l in labels]


def augment(x, labels, rng):
    if rng.random() < 0.5:
        x = mirror(x)
    x = scale_rotate(x, rng)
    if rng.random() < 0.5:
        x, labels = time_stretch(x, labels, rng)
    x = noise(x, rng)
    x = joint_dropout(x, rng)
    return x, labels
