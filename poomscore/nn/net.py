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


def geo_features(x):
    """Stance geometry computed from the joints themselves, per frame and camera: both knee angles, the
    feet's spacing (x, y) and each foot's heel-to-toe direction (cos, sin). x [B, T, J, C] -> [B, T, 8 * cameras].
    Computed inside the network, so it follows mirroring and rotation of the input automatically."""
    out = []
    for v in range(x.shape[2] // 26):
        p = x[..., 26 * v:26 * (v + 1), :2]
        def angle(a, b, c):
            u, w = p[..., a, :] - p[..., b, :], p[..., c, :] - p[..., b, :]
            cos = (u * w).sum(-1) / (u.norm(dim=-1) * w.norm(dim=-1) + 1e-6)
            return torch.acos(cos.clamp(-1, 1)) / math.pi
        foot = lambda h, t: F.normalize(p[..., t, :] - p[..., h, :] + 1e-6, dim=-1)
        out += [angle(11, 13, 15)[..., None], angle(12, 14, 16)[..., None], p[..., 16, :] - p[..., 15, :],
                foot(24, 20), foot(25, 21)]
    return torch.cat(out, -1)


class PoomNet(nn.Module):
    def __init__(self, n_joints=26, in_ch=5, n_classes=6, d=96, depth=4, heads=4, drop=0.1, n_meas=3,
                 parts=False, geo=False):
        super().__init__()
        self.geo = nn.Linear(8 * (n_joints // 26), d) if geo else None
        self.parts = None
        if parts:
            views = n_joints // 26
            self.parts = [[j + 26 * v for j in p] for v in range(views) for p in PARTS]
            self.part_embed = nn.ModuleList([nn.Linear(len(p) * in_ch, d) for p in self.parts])
            n_tokens = len(self.parts)
        else:
            n_tokens = n_joints
        n_tokens += 1 if geo else 0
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
        if self.geo is not None:                      # one extra token per frame carrying the stance geometry
            h = torch.cat([h, self.geo(geo_features(x))[:, :, None]], dim=2)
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


# ---------------------------------------------------------------------------------------------------------------
# ST-GCN: the standard skeleton network (Yan, Xiong & Lin 2018), used as the second neural network to compare with.
# Each layer mixes every joint with its neighbours along the bones (graph convolution), then mixes each joint
# with itself across nearby frames (a temporal convolution, kernel 9).

HALPE_BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (17, 18), (18, 5), (18, 6), (5, 7), (7, 9), (6, 8), (8, 10), (18, 19),
               (19, 11), (19, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 24), (15, 20), (15, 22), (24, 20),
               (16, 25), (16, 21), (16, 23), (25, 21), (0, 17), (0, 18)]


def skeleton_adjacency(n_joints):
    """Normalised adjacency with self-loops, D^-1/2 (A + I) D^-1/2; two cameras = two skeletons, not linked."""
    A = torch.eye(n_joints)
    for v in range(n_joints // 26):
        for a, b in HALPE_BONES:
            A[a + 26 * v, b + 26 * v] = A[b + 26 * v, a + 26 * v] = 1
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]


class GCNBlock(nn.Module):
    def __init__(self, cin, cout, A, kt=9, drop=0.1):
        super().__init__()
        self.register_buffer('A', A)
        self.edge = nn.Parameter(torch.ones_like(A))          # learned importance of each bone (as in ST-GCN)
        self.gcn = nn.Linear(cin, cout)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(), nn.Conv2d(cout, cout, (kt, 1), padding=(kt // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(drop))
        self.res = nn.Identity() if cin == cout else nn.Linear(cin, cout)

    def forward(self, h):                                       # h [B, T, J, C]
        g = torch.einsum('ij,btjc->btic', self.A * self.edge, self.gcn(h))
        g = self.tcn(g.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # conv over time: [B, C, T, J]
        return F.relu(g + self.res(h))


class STGCN(nn.Module):
    def __init__(self, n_joints=26, in_ch=5, n_classes=6, channels=(64, 64, 128, 128, 256), drop=0.1, n_meas=3, **_):
        super().__init__()
        A = skeleton_adjacency(n_joints)
        self.bn = nn.BatchNorm1d(n_joints * in_ch)
        chans = (in_ch,) + tuple(channels)
        self.blocks = nn.ModuleList([GCNBlock(a, b, A, drop=drop) for a, b in zip(chans[:-1], chans[1:])])
        d = channels[-1]
        self.phase, self.stance, self.meas = nn.Linear(d, 2), nn.Linear(d, n_classes), nn.Linear(d, n_meas)

    def forward(self, x):
        B, T, J, C = x.shape
        h = self.bn(x.reshape(B * T, J * C)).reshape(B, T, J, C)
        for blk in self.blocks:
            h = blk(h)
        f = h.mean(2)                                           # average over joints -> one vector per frame
        return {'phase': self.phase(f), 'stance': self.stance(f), 'meas': self.meas(f), 'feat': f}
