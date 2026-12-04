"""Human judging panels: how much judges agree, and where PoomScore's Accuracy sits against them.

Two data sources, one format (one row per performance of one form, judge columns acc_<seat> / pre_<seat>):
  - USATKD 2026 National Championships databases (scripts/nationals_import.py): ~3,200 recognized-poomsae
    form performances, 5-judge panels (referee + J1-J4), Accuracy and Presentation per judge. No video match yet.
    Used for the human baseline: how far one judge sits from the rest of the panel.
  - World Championships clips (scripts/clips.csv): fewer performances, but each one has video, so PoomScore's
    Accuracy can be compared with the same panel.

    python -m poomscore.judges --panel data/nationals2026_judge_scores_clean.csv --out results/nationals_panel.json
    python -m poomscore.judges --clips scripts/clips.csv --results results/worlds --out results/worlds_vs_judges.csv

Official score: with 5 or more judges the highest and lowest are dropped and the rest averaged (WT Art. 15;
USATKD Referee Education slide 29); with 3 judges nothing is dropped. Checked against the Nationals databases'
own Acc_Avg column (largest difference 0.003, i.e. rounding).

The yardstick for PoomScore is the panel itself: if a single judge is typically 0.15 away from the other judges'
mean, a model that is 0.15 away is judging like one more judge. Being closer than that is not expected, and would
need a larger, video-matched set to show.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

SEATS = ['R', 'J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7']


def official(M):
    """Row-wise official score of a judge matrix (n, k), NaN for absent seats."""
    M = np.asarray(M, float)
    out = np.full(len(M), np.nan)
    for i, row in enumerate(M):
        r = np.sort(row[np.isfinite(row)])
        if len(r) >= 5:
            r = r[1:-1]
        if len(r):
            out[i] = r.mean()
    return out


def judge_cols(df, part='acc'):
    return [f'{part}_{s}' for s in SEATS if f'{part}_{s}' in df.columns and df[f'{part}_{s}'].notna().any()]


def icc(M):
    """ICC(2,1) and ICC(2,k): two-way random effects, absolute agreement (Shrout & Fleiss 1979).
    Rows with a missing judge are dropped."""
    M = np.asarray(M, float)
    M = M[np.isfinite(M).all(1)]
    n, k = M.shape
    if n < 3 or k < 2:
        return float('nan'), float('nan')
    gm = M.mean()
    msr = k * ((M.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((M.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    single = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    avg = (msr - mse) / (msr + (msc - mse) / n)
    return float(single), float(avg)


def leave_one_out_errors(M):
    """|judge - mean of the other judges|, for every judge seat of every performance (flattened)."""
    M = np.asarray(M, float)
    errs = []
    for j in range(M.shape[1]):
        others = np.nanmean(np.delete(M, j, 1), 1)
        e = np.abs(M[:, j] - others)
        errs.append(e[np.isfinite(e)])
    return np.concatenate(errs) if errs else np.array([])


def panel_stats(df, part='acc'):
    cols = judge_cols(df, part)
    M = df[cols].to_numpy(float)
    off = official(M)
    loo = leave_one_out_errors(M)
    s, a = icc(M)
    return {'n': int(len(df)), 'judges': len(cols), 'mean_official': round(float(np.nanmean(off)), 3),
            'sd_official': round(float(np.nanstd(off)), 3),
            'judge_vs_other_judges_MAE': round(float(loo.mean()), 3),
            'judge_vs_other_judges_P90': round(float(np.quantile(loo, 0.9)), 3),
            'judge_vs_official_MAE': round(float(np.nanmean(np.abs(M - off[:, None]))), 3),
            'panel_range_mean': round(float(np.nanmean(np.nanmax(M, 1) - np.nanmin(M, 1))), 3),
            'share_of_judges_0.3_or_more_off_official': round(float(np.nanmean(np.abs(M - off[:, None]) >= 0.3 - 1e-9)), 3),
            'ICC_single_judge': round(s, 3), 'ICC_panel': round(a, 3)}


def halo(df):
    """Within-panel link between a judge's Accuracy and Presentation: after removing each performance's panel
    mean, does a judge who is high on one also go high on the other? 0 = independent criteria."""
    A, P = df[judge_cols(df, 'acc')].to_numpy(float), df[judge_cols(df, 'pre')].to_numpy(float)
    ra, rp = (A - np.nanmean(A, 1, keepdims=True)).ravel(), (P - np.nanmean(P, 1, keepdims=True)).ravel()
    ok = np.isfinite(ra) & np.isfinite(rp)
    return round(float(np.corrcoef(ra[ok], rp[ok])[0, 1]), 3)


def panel_matrix(df, part='acc'):
    """Judge matrix for a table that may hold only the published panel score for some rows.

    Rows with judge columns use them; rows without any use `published_accuracy` / `published_presentation`
    as a one-column 'panel' (official score known, spread between judges unknown)."""
    cols = judge_cols(df, part)
    M = df[cols].to_numpy(float) if cols else np.full((len(df), 1), np.nan)
    pub = f'published_{"accuracy" if part == "acc" else "presentation"}'
    if pub in df.columns:
        none = ~np.isfinite(M).any(1)
        if none.any():
            M = np.c_[M, np.where(none, df[pub].to_numpy(float), np.nan)]
    return M


def compare(model, M):
    """Model score vs each panel (Accuracy or Presentation). With 2+ judges in a row: the model's distance from
    the panel mean next to each judge's distance from the other judges, and whether the model sits inside the
    panel's range. With only the published panel score: the distance from it, the rest left empty."""
    M = np.asarray(M, float)
    model = np.asarray(model, float)
    off = official(M)
    rows = []
    for i in range(len(M)):
        row = M[i][np.isfinite(M[i])]
        r = {'model': model[i], 'official': round(off[i], 3), 'model_minus_official': round(model[i] - off[i], 3),
             'n_judges': len(row)}
        if len(row) >= 2:
            loo = [abs(row[j] - np.delete(row, j).mean()) for j in range(len(row))]
            err = abs(model[i] - row.mean())
            r.update({'model_vs_panel_mean': round(err, 3), 'judge_vs_others_mean': round(float(np.mean(loo)), 3),
                      'inside_panel_range': bool(row.min() - 1e-9 <= model[i] <= row.max() + 1e-9),
                      'judges_further_out_than_model': int(sum(l > err for l in loo))})
        else:
            r.update({'model_vs_panel_mean': round(abs(model[i] - off[i]), 3), 'judge_vs_others_mean': np.nan,
                      'inside_panel_range': np.nan, 'judges_further_out_than_model': np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


def load_results(results_dir):
    """{short_name: accuracy} from score.py's .json outputs."""
    out = {}
    for p in glob.glob(os.path.join(results_dir, '*.json')):
        with open(p) as f:
            d = json.load(f)
        if 'accuracy' in d:
            out[os.path.splitext(os.path.basename(p))[0]] = d['accuracy']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--panel', help='judge-score CSV (acc_<seat>, pre_<seat> columns) for panel statistics')
    ap.add_argument('--clips', help='clips CSV with judge columns and a short_name per clip')
    ap.add_argument('--results', help='folder of score.py .json results named <short_name>.json')
    ap.add_argument('--by', default='form', help='column to break panel statistics down by')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.panel:
        df = pd.read_csv(a.panel)
        res = {'all': {'accuracy': panel_stats(df), 'presentation': panel_stats(df, 'pre'), 'halo': halo(df)}}
        if a.by in df.columns:
            for k, g in df.groupby(a.by):
                if len(g) >= 30:
                    res[str(k)] = {'accuracy': panel_stats(g), 'presentation': panel_stats(g, 'pre')}
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res['all'], indent=1))
    if a.clips:
        df = pd.read_csv(a.clips)
        got = load_results(a.results)
        df = df[df['short_name'].isin(got)].copy().reset_index(drop=True)
        if df.empty:
            print('no clip has both judge scores and a PoomScore result yet'); return
        df['poomscore'] = df['short_name'].map(got)
        cmp = compare(df['poomscore'], panel_matrix(df))
        out = pd.concat([df[['short_name', 'form']], cmp], axis=1)
        out.to_csv(a.out, index=False)
        print(out.to_string(index=False))
        print(f"\nmodel vs panel mean: {out.model_vs_panel_mean.mean():.3f} | "
              f"a judge vs the other judges: {out.judge_vs_others_mean.mean():.3f} | "
              f"inside panel range: {pd.to_numeric(out.inside_panel_range, errors='coerce').mean():.0%}")


if __name__ == '__main__':
    main()
