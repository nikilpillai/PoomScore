"""Train and evaluate PoomNet with leave-one-form-out cross-validation.

For each of the 8 Mendeley forms: train on the other 7, then predict the held-out form frame by frame
(overlapping windows, averaged) and score it at the level that matters for judging, the stop:
  stance    the stop's class = argmax of the stance probabilities averaged over its frames
  meas      the stop's length, width and knee bend = median of the frame predictions
  phase     predicted stops (runs of frames with P(holding) > 0.5, at least 0.15 s) matched to the
            reference stops by overlap (IoU >= 0.5): precision, recall, F1, start/end error in ms

    python -m poomscore.nn.train --kp-dir <npz dir> --holds-dir <holds csv dir> --view lateral --out results/nn
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .augment import augment
from .data import CLASSES, MEAS, MEAS_SCALE, load_mendeley, lofo_splits, subsample, windows
from .net import STGCN, PoomNet, loss_fn, n_params

# GPU defaults (Colab). CPU = smaller model on body-part tokens at 15 fps, for runs in the cloud workspace.
DEFAULT = dict(size=64, stride=16, step=1, d=128, depth=6, heads=4, drop=0.1, epochs=40, batch=32, lr=1e-3,
               wd=0.05, w_meas=0.5, parts=False)
CPU = dict(DEFAULT, size=32, stride=8, step=2, d=64, depth=3, epochs=40, parts=True)


def make_windows(forms, view, size, stride):
    X, P, S, M = [], [], [], []
    for f in forms:
        x = f.x(view)
        for a in windows(f.T, size, stride):
            X.append(x[a:a + size]); P.append(f.phase[a:a + size]); S.append(f.stance[a:a + size])
            M.append(f.meas[a:a + size])
    return np.stack(X), np.stack(P), np.stack(S), np.stack(M)


def class_weights(forms):
    s = np.concatenate([f.stance for f in forms])
    s = s[s >= 0]
    n = np.bincount(s, minlength=len(CLASSES)).astype(np.float32)
    w = np.where(n > 0, n.sum() / (len(CLASSES) * np.maximum(n, 1)), 0.0)
    return torch.tensor(np.sqrt(w), dtype=torch.float32)          # square root: softened inverse frequency


def train_model(train_forms, view, cfg, seed=0, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, P, S, M = make_windows(train_forms, view, cfg['size'], cfg['stride'])
    if cfg.get('arch', 'poomnet') == 'stgcn':
        model = STGCN(n_joints=X.shape[2], n_classes=len(CLASSES), drop=cfg['drop'])
    else:
        model = PoomNet(n_joints=X.shape[2], n_classes=len(CLASSES), d=cfg['d'], depth=cfg['depth'],
                        heads=cfg['heads'], drop=cfg['drop'], parts=cfg['parts'], geo=cfg.get('geo', False))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    steps = cfg['epochs'] * int(np.ceil(len(X) / cfg['batch']))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=steps, pct_start=0.1)
    cw = class_weights(train_forms).to(dev)
    history = []
    for ep in range(cfg['epochs']):
        model.train()
        order = rng.permutation(len(X))
        tot = []
        for i in range(0, len(X), cfg['batch']):
            idx = order[i:i + cfg['batch']]
            xb, pb, sb, mb = [], [], [], []
            for j in idx:
                x, (p, s, m) = augment(X[j], [P[j], S[j], M[j]], rng)
                xb.append(x); pb.append(p); sb.append(s); mb.append(m)
            t = lambda a: torch.from_numpy(np.stack(a)).to(dev)
            out = model(t(xb))
            loss, parts = loss_fn(out, t(pb), t(sb), t(mb), cw, cfg['w_meas'])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot.append([loss.item(), parts['phase'], parts['stance'], parts['meas']])
        history.append(np.mean(tot, axis=0).tolist())
        if log and (ep % 10 == 9 or ep == cfg['epochs'] - 1):
            log(f'  epoch {ep + 1}: loss {history[-1][0]:.3f} (phase {history[-1][1]:.3f}, '
                f'stance {history[-1][2]:.3f}, meas {history[-1][3]:.3f})')
    return model, history


@torch.no_grad()
def predict_form(model, form, view, size=64, stride=8):
    model.eval()
    x = form.x(view)
    T = form.T
    acc = {'phase': np.zeros((T, 2)), 'stance': np.zeros((T, len(CLASSES))), 'meas': np.zeros((T, 3))}
    n = np.zeros(T)
    for a in windows(T, size, stride):
        dev = next(model.parameters()).device
        out = model(torch.from_numpy(x[a:a + size][None]).to(dev))
        acc['phase'][a:a + size] += torch.softmax(out['phase'][0], -1).cpu().numpy()
        acc['stance'][a:a + size] += torch.softmax(out['stance'][0], -1).cpu().numpy()
        acc['meas'][a:a + size] += out['meas'][0].cpu().numpy()
        n[a:a + size] += 1
    return {k: v / n[:, None] for k, v in acc.items()}


def segments(mask, min_len=5):
    segs, start = [], None
    for t, m in enumerate(np.r_[mask, False]):
        if m and start is None:
            start = t
        elif not m and start is not None:
            if t - start >= min_len:
                segs.append((start, t - 1))
            start = None
    return segs


def stop_detection(pred_phase, form, fps):
    truth = segments(form.phase.astype(bool), 1)
    pred = segments(pred_phase[:, 1] > 0.5, max(2, int(round(0.15 * fps))))   # ignore blips under 0.15 s
    used, matched = set(), []
    for a, b in truth:
        best, bi = 0, None
        for k, (c, d) in enumerate(pred):
            if k in used:
                continue
            inter = max(0, min(b, d) - max(a, c) + 1)
            iou = inter / (max(b, d) - min(a, c) + 1)
            if iou > best:
                best, bi = iou, k
        if bi is not None and best >= 0.5:
            used.add(bi)
            matched.append((a - pred[bi][0], b - pred[bi][1]))
    tp = len(matched)
    err = np.abs(np.array(matched, float)) * 1000 / fps if matched else np.zeros((0, 2))
    return {'n_true': len(truth), 'n_pred': len(pred), 'tp': tp,
            'start_ms': float(np.mean(err[:, 0])) if tp else None, 'end_ms': float(np.mean(err[:, 1])) if tp else None}


def hold_table(pred, form):
    rows = []
    for i, h in form.holds.iterrows():
        fr = np.where(form.hold == i)[0]
        if len(fr) == 0:
            continue
        p = pred['stance'][fr].mean(0)
        m = np.median(pred['meas'][fr], 0) * MEAS_SCALE
        rows.append({'form': form.name, 'hold': i, 'moves': h.moves, 'true': CLASSES[form.stance[fr[0]]],
                     'pred': CLASSES[int(p.argmax())], 'conf': float(p.max()),
                     **{f'{k}_true': float(h[k]) for k in MEAS}, **{f'{k}_pred': float(v) for k, v in zip(MEAS, m)}})
    return rows


def run_lofo(forms, view, cfg, seeds=(0,), log=print, on_fold=None, done=None):
    """on_fold(holds_df, stops_df): called after every form, so a run that is cut short keeps finished forms.
    done: (holds_df, stops_df) from an earlier cut-short run; their forms are skipped and kept."""
    forms = [subsample(f, cfg['step']) for f in forms]
    holds, stops, hist = [], [], {}
    skip = set()
    if done is not None:
        holds, stops = done[0].to_dict('records'), done[1].to_dict('records')
        skip = set(done[1].form)
        log(f'resuming: {len(skip)} forms already done ({", ".join(sorted(skip))})')
    model = None
    for name, train_forms, test in lofo_splits(forms):
        if name in skip:
            continue
        t0 = time.time()
        preds = []
        for seed in seeds:
            model, h = train_model(train_forms, view, cfg, seed, log)
            hist[f'{name}_s{seed}'] = h
            preds.append(predict_form(model, test, view, cfg['size'], cfg['stride']))
        pred = {k: np.mean([p[k] for p in preds], 0) for k in preds[0]}     # seed ensemble
        holds += hold_table(pred, test)
        stops.append({'form': name, **stop_detection(pred['phase'], test, test.fps)})
        log(f'{name}: done in {time.time() - t0:.0f} s, running stance accuracy '
            f'{np.mean([h["true"] == h["pred"] for h in holds]):.3f}')
        if on_fold:
            on_fold(pd.DataFrame(holds), pd.DataFrame(stops))
    return pd.DataFrame(holds), pd.DataFrame(stops), hist, (n_params(model) if model is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kp-dir', required=True)
    ap.add_argument('--holds-dir', required=True)
    ap.add_argument('--checked-dir', default=None)
    ap.add_argument('--view', default='lateral', choices=['frontal', 'lateral', 'both'])
    ap.add_argument('--arch', default='poomnet', choices=['poomnet', 'stgcn'])
    ap.add_argument('--geo', action='store_true', help='add a stance-geometry token (knee angles, foot spacing and direction)')
    ap.add_argument('--cpu', action='store_true', help='small CPU configuration (body-part tokens, 15 fps)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--out', default='results/nn')
    a = ap.parse_args()
    cfg = dict(CPU if a.cpu else DEFAULT)
    if a.epochs:
        cfg['epochs'] = a.epochs
    cfg['arch'], cfg['geo'] = a.arch, a.geo
    tag = f'{a.arch}{"geo" if a.geo else ""}_{a.view}'          # file names: poomnet_both_holds.csv, stgcn_both_holds.csv, ...
    forms = load_mendeley(a.kp_dir, a.holds_dir, a.checked_dir)
    os.makedirs(a.out, exist_ok=True)

    def partial(h, s):      # forms finished so far; replaced by the full tables at the end
        h.to_csv(os.path.join(a.out, f'{tag}_holds_partial.csv'), index=False)
        s.to_csv(os.path.join(a.out, f'{tag}_stops_partial.csv'), index=False)
    ph, ps = (os.path.join(a.out, f'{tag}_{k}_partial.csv') for k in ('holds', 'stops'))
    done = (pd.read_csv(ph), pd.read_csv(ps)) if os.path.exists(ph) and os.path.exists(ps) else None
    holds, stops, hist, n = run_lofo(forms, a.view, cfg, tuple(range(a.seeds)),
                                     log=lambda m: print(m, flush=True), on_fold=partial, done=done)
    holds.to_csv(os.path.join(a.out, f'{tag}_holds.csv'), index=False)
    stops.to_csv(os.path.join(a.out, f'{tag}_stops.csv'), index=False)
    for k in ('holds', 'stops'):
        pp = os.path.join(a.out, f'{tag}_{k}_partial.csv')
        if os.path.exists(pp):
            os.remove(pp)
    with open(os.path.join(a.out, f'{tag}_run.json'), 'w') as f:
        json.dump({'cfg': cfg, 'params': n, 'history': hist}, f)
    print('stance accuracy', round((holds.true == holds.pred).mean(), 3), 'params', n)


if __name__ == '__main__':
    main()
