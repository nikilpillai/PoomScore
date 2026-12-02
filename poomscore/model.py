"""The learned layer: from PoomScore's measurements to the score a judging panel gives.

Two targets per performance, both the official panel score (drop highest and lowest judge, average the rest):
  Accuracy      features: the rule-based score and its deductions by rule, the review flags, how much of the form
                could be measured, stance depth and balance. The rule-based score stays the explanation (every
                deduction has a timestamp and a rule); the learned layer corrects its systematic bias, e.g. judges
                deducting for hands and kicks that the rules engine doesn't check yet.
  Presentation  features: the motion measures for speed and power, rhythm and tempo, expression of energy and
                balance (features.py). There is no rule list for Presentation, so this part is learned only.

Method: ridge regression (linear, with a penalty that keeps weights small) on standardised features, chosen
because the number of judged clips will be in the tens: a model with few, interpretable weights is the honest
choice. The penalty is picked by inner cross-validation. Accuracy is reported with leave-one-ATHLETE-out
cross-validation (both forms of one athlete are held out together, so the model never sees the person it is
tested on), next to two references:
  - predicting the average of the training clips (what any model must beat), and
  - how far a single judge is from the other judges on the same clips (the human yardstick; 0.157 for
    Accuracy over 2,695 Nationals performances).

    python -m poomscore.model --dataset results/worlds/dataset.csv --out results/worlds/model
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import judges as JG

ACC_FEATURES = ['poomscore_accuracy', 'n_S01', 'n_S02', 'n_D02', 'n_T03', 'n_HK01', 'flag_stance_partial',
                'flag_stance_unmeasured', 'flag_missing_hold', 'flag_extra_hold', 'flag_double_step',
                'share_measured', 'apgubi_knee_deg_median', 'apgubi_length_z', 'hold_sway_tl']
PRE_FEATURES = ['hand_speed_p95', 'hand_snap_ratio', 'hand_accel_p95', 'foot_speed_p99', 'kick_height_max_tl',
                'hand_path_per_s', 'form_duration_s', 'stop_s_median', 'stop_s_cv', 'transition_s_median',
                'transition_s_cv', 'slow_in_window_share', 'apgubi_knee_deg_median', 'juchum_knee_deg_median',
                'hold_sway_tl']
ALPHAS = [0.1, 0.3, 1, 3, 10, 30, 100]
MIN_CLIPS = 10


class Ridge:
    """Ridge regression on standardised features; missing values are filled with the training mean."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu = np.nanmean(X, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        Xf = np.where(np.isfinite(X), X, self.mu)
        self.sd = Xf.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = (Xf - self.mu) / self.sd
        self.b0 = float(np.mean(y))
        k = Z.shape[1]
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(k), Z.T @ (np.asarray(y, float) - self.b0))
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        Z = (np.where(np.isfinite(X), X, self.mu) - self.mu) / self.sd
        return self.b0 + Z @ self.w

    def to_dict(self, names):
        return {'alpha': self.alpha, 'intercept': self.b0, 'features': names, 'mean': self.mu.tolist(),
                'sd': self.sd.tolist(), 'weights_per_sd': self.w.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls(d['alpha'])
        m.b0, m.mu, m.sd, m.w = d['intercept'], np.array(d['mean']), np.array(d['sd']), np.array(d['weights_per_sd'])
        return m


def _folds(groups):
    g = np.asarray(groups)
    for u in pd.unique(g):
        yield np.where(g != u)[0], np.where(g == u)[0]


def pick_alpha(X, y, groups):
    if len(pd.unique(groups)) < 4:
        return 10.0
    best, best_err = ALPHAS[0], np.inf
    for a in ALPHAS:
        err = []
        for tr, te in _folds(groups):
            err.extend(np.abs(Ridge(a).fit(X[tr], y[tr]).predict(X[te]) - y[te]))
        if np.mean(err) < best_err:
            best, best_err = a, float(np.mean(err))
    return best


def cross_validate(X, y, groups):
    """Leave-one-group-out predictions (alpha chosen inside each training fold) and the mean-only baseline."""
    pred, base = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in _folds(groups):
        a = pick_alpha(X[tr], y[tr], np.asarray(groups)[tr])
        pred[te] = Ridge(a).fit(X[tr], y[tr]).predict(X[te])
        base[te] = y[tr].mean()
    return pred, base


def usable(df, names):
    return [c for c in names if c in df.columns and df[c].notna().mean() >= 0.5 and df[c].nunique() > 1]


def evaluate(df, target='acc'):
    """Cross-validated report for one target ('acc' or 'pre') on a dataset with judge columns."""
    M = JG.panel_matrix(df, target)
    y = JG.official(M)
    ok = np.isfinite(y)
    df, M, y = df[ok].reset_index(drop=True), M[ok], y[ok]
    names = usable(df, ACC_FEATURES if target == 'acc' else PRE_FEATURES)
    groups = df['athlete'].fillna(df['short_name']).to_numpy() if 'athlete' in df else df['short_name'].to_numpy()
    rep = {'target': 'Accuracy' if target == 'acc' else 'Presentation', 'n_performances': int(len(df)),
           'n_athletes': int(len(pd.unique(groups))), 'features': names}
    loo = JG.leave_one_out_errors(M) if M.shape[1] >= 2 else np.array([])
    rep['judge_vs_other_judges_MAE'] = round(float(loo.mean()), 3) if len(loo) else None
    if target == 'acc' and 'poomscore_accuracy' in df:
        rep['rules_only_MAE'] = round(float(np.mean(np.abs(df['poomscore_accuracy'] - y))), 3)
        rep['rules_only_bias'] = round(float(np.mean(df['poomscore_accuracy'] - y)), 3)
    if len(df) < MIN_CLIPS or len(pd.unique(groups)) < 3 or not names:
        rep['note'] = f'too few judged performances to fit a model (have {len(df)}, need {MIN_CLIPS}+ from 3+ athletes)'
        return rep, None, None
    X = df[names].to_numpy(float)
    pred, base = cross_validate(X, y, groups)
    rep['model_MAE_cv'] = round(float(np.mean(np.abs(pred - y))), 3)
    rep['mean_baseline_MAE_cv'] = round(float(np.mean(np.abs(base - y))), 3)
    rep['model_corr_cv'] = round(float(np.corrcoef(pred, y)[0, 1]), 3) if np.std(pred) > 0 else None
    final = Ridge(pick_alpha(X, y, groups)).fit(X, y)
    order = np.argsort(-np.abs(final.w))
    rep['top_weights_per_sd'] = {names[i]: round(float(final.w[i]), 3) for i in order[:6]}
    per = df[['short_name']].copy()
    per['official'], per['predicted_cv'] = np.round(y, 3), np.round(pred, 3)
    return rep, final.to_dict(names), per


def predict(model_json, features_row):
    with open(model_json) as f:
        d = json.load(f)
    m = Ridge.from_dict(d)
    return float(m.predict(np.array([[features_row.get(k, np.nan) for k in d['features']]], float))[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, help='features + judge columns, one row per performance (worlds.py)')
    ap.add_argument('--out', required=True, help='output folder')
    a = ap.parse_args()
    df = pd.read_csv(a.dataset)
    os.makedirs(a.out, exist_ok=True)
    report = {}
    for t in ('acc', 'pre'):
        rep, model, per = evaluate(df, t)
        report[rep['target']] = rep
        if model:
            with open(os.path.join(a.out, f'model_{t}.json'), 'w') as f:
                json.dump(model, f, indent=1)
            per.to_csv(os.path.join(a.out, f'cv_predictions_{t}.csv'), index=False)
    with open(os.path.join(a.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
