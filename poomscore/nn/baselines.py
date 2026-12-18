"""Baselines on the same leave-one-form-out splits as PoomNet, at the stop level.

rules   PoomScore's current rule-based answer: the stance whose ranges best fit the stop's two-camera
        measurements (the best_stance column of the hold tables).
gbm     gradient boosting (scikit-learn HistGradientBoostingClassifier) on the same four hand-made
        measurements: length, width, knee bend, lift. Classic machine learning, not a neural network.
"""
import numpy as np
import pandas as pd

from .data import CLASSES, stance_class

FEATURES = ['length_fl', 'width_fl', 'knee_deg', 'lift_tl']


def hold_frame(forms):
    rows = []
    for f in forms:
        for i, h in f.holds.iterrows():
            rows.append({'form': f.name, 'hold': i, 'moves': h.moves, 'true': CLASSES[stance_class(h.expected_stance)],
                         'rules': CLASSES[stance_class(h.best_stance)], **{k: h.get(k, np.nan) for k in FEATURES}})
    return pd.DataFrame(rows)


def gbm_lofo(df, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = df.copy()
    out['gbm'] = None
    feats = [k for k in FEATURES if df[k].notna().any()]      # lift is only measured for crane stances
    for name in df.form.unique():
        tr, te = df.form != name, df.form == name
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                             class_weight='balanced', random_state=seed)
        clf.fit(df.loc[tr, feats].astype(float), df.loc[tr, 'true'])
        out.loc[te, 'gbm'] = clf.predict(df.loc[te, feats].astype(float))
    return out
