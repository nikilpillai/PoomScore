"""PoomNet: a spatio-temporal transformer over skeleton sequences.

Input  x [B, T, J, C]  (T frames, J joints, C = 5 numbers per joint)
1. Joint embedding: a linear layer maps each joint's C numbers to a d-dimensional token; a learned
   "which joint" vector and a sinusoidal "which frame" vector are added.
2. L blocks, each:  spatial attention (the J joints of one frame attend to each other: body structure)
                    temporal attention (each joint attends to itself across the T frames: motion)
                    MLP
   all pre-norm with residual connections (the standard transformer block).
3. Pool the J joint tokens of each frame (attention pooling), giving one d-vector per frame.
4. Heads, per frame: phase (holding / moving), stance (one of the classes), measurement (length, width,
   knee). Stop-level answers average the frame outputs over the stop.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoid(T, d, device):
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4, drop=0.1):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.spatial = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.temporal = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Dropout(drop), nn.Linear(mlp * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, h):                     # h [B, T, J, d]
        B, T, J, d = h.shape
        s = self.n1(h).reshape(B * T, J, d)
        h = h + self.drop(self.spatial(s, s, s, need_weights=False)[0].reshape(B, T, J, d))
        t = self.n2(h).permute(0, 2, 1, 3).reshape(B * J, T, d)
        h = h + self.drop(self.temporal(t, t, t, need_weights=False)[0].reshape(B, J, T, d).permute(0, 2, 1, 3))
        return h + self.drop(self.mlp(self.n3(h)))


# Body-part tokens (Halpe-26 indices). With parts=True the network attends over 10 body parts instead of 26
# joints: each part's joints are embedded together. About 2.5x fewer tokens, for training on a CPU.
PARTS = [[0, 1, 2, 3, 4, 17, 18], [5, 6, 11, 12, 19], [5, 7, 9], [6, 8, 10], [11, 13], [12, 14], [13, 15],
         [14, 16], [15, 20, 22, 24], [16, 21, 23, 25]]


class PoomNet(nn.Module):
    def __init__(self, n_joints=26, in_ch=5, n_classes=6, d=96, depth=4, heads=4, drop=0.1, n_meas=3,
                 parts=False):
        super().__init__()
        self.parts = None
        if parts:
            views = n_joints // 26
            self.parts = [[j + 26 * v for j in p] for v in range(views) for p in PARTS]
            self.part_embed = nn.ModuleList([nn.Linear(len(p) * in_ch, d) for p in self.parts])
            n_tokens = len(self.parts)
        else:
            n_tokens = n_joints
        self.embed = nn.Linear(in_ch, d)
        self.joint = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)
        self.phase = nn.Linear(d, 2)
        self.stance = nn.Linear(d, n_classes)
        self.meas = nn.Linear(d, n_meas)
        self.d = d

    def features(self, x):                   # x [B, T, J, C] -> per-frame features [B, T, d]
        B, T, J, _ = x.shape
        if self.parts is not None:
            h = torch.stack([emb(x[:, :, p].flatten(2)) for emb, p in zip(self.part_embed, self.parts)], dim=2)
        else:
            h = self.embed(x)
        h = h + self.joint[None, None] + sinusoid(T, self.d, x.device)[None, :, None]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.pool(h), dim=2)          # attention pooling over joints
        return (w * h).sum(2)

    def forward(self, x):
        f = self.features(x)
        return {'phase': self.phase(f), 'stance': self.stance(f), 'meas': self.meas(f), 'feat': f}


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def loss_fn(out, phase, stance, meas, class_w=None, w_meas=0.5):
    """phase [B,T] (0/1), stance [B,T] (-1 = ignore), meas [B,T,3] (NaN = ignore)."""
    lp = F.cross_entropy(out['phase'].flatten(0, 1), phase.flatten())
    s = stance.flatten()
    ls = (F.cross_entropy(out['stance'].flatten(0, 1), s, weight=class_w, ignore_index=-1)
          if (s >= 0).any() else out['stance'].sum() * 0)
    m = torch.isfinite(meas)
    lm = (F.smooth_l1_loss(out['meas'][m], meas[m], beta=0.1) if m.any() else out['meas'].sum() * 0)
    return lp + ls + w_meas * lm, {'phase': lp.item(), 'stance': ls.item(), 'meas': lm.item()}
