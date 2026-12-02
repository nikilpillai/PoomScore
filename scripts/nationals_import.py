"""USATKD 2026 Nationals scoring databases (Access .accdb) -> one judge-score CSV, no names.

    pip install access-parser
    python scripts/nationals_import.py "path/to/2026 Nationals Results" data/nationals2026_judge_scores.csv

Source: USA Taekwondo events team / Poomsae Referee Chair (email, Nov 30 2026), six PP_ScoresV4c databases
(Days 1-5, plus a separate Day 3 Ring 8 file). Each database holds the whole event's draw; only the rings scored on
that computer are filled in, so rows are taken where judge scores exist. Nothing overlaps between files.

Kept: ring, round, division, gender, belt category, order of performance, competitor NUMBER (not name), form,
per-judge Accuracy and Presentation (referee seat R and J1-J6; 2026 Nationals used R + J1-J4), penalties, and the
database's own averages. The Competitors table (names, schools, DOB) is never read.

Writes <out>.csv (everything) and <out>_clean.csv: recognized poomsae only (no Freestyle / Demo Team /
Traditional, which use other scales) and no row with a corrupt cell (a handful of 10000-90000 values and blank
zeros in the source).
"""
import os
import sys

import numpy as np
import pandas as pd

SEATS = ['R', 'J1', 'J2', 'J3', 'J4', 'J5', 'J6']
TABLES = ('Poomsae Scores', 'Division Names', 'Category', 'Round')


def read_tables(path):
    from access_parser import AccessParser
    db = AccessParser(path)
    out = {}
    for n in TABLES:
        t = db.parse_table(n)
        out[n] = pd.DataFrame({k: list(v) for k, v in t.items()})
    return out


def tidy(src_dir):
    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith('.accdb'))
    rows = []
    for fn in files:
        tag = fn.replace('PP_ScoresV4c - ', '').replace('.accdb', '')
        t = read_tables(os.path.join(src_dir, fn))
        d = t['Poomsae Scores']
        dn = t['Division Names'].set_index('Division_ID')['Division']
        cat = t['Category'].set_index('Category_ID')['Category']
        rnd = t['Round'].set_index('Round_ID')['Round']
        for slot in ('A', 'B', 'T'):           # first form, second form, tiebreak
            acc = d[[f'Acc_{j}_{slot}' for j in SEATS]].to_numpy(float)
            pre = d[[f'Pre_{j}_{slot}' for j in SEATS]].to_numpy(float)
            for i in range(len(d)):
                form = d[f'FormName_{slot}'].iloc[i]
                if not isinstance(form, str) or np.nansum(acc[i] > 0) < 3:
                    continue
                r = {'db': tag, 'perf_id': int(d.Performance_ID.iloc[i]), 'ring': d.RingNbr.iloc[i],
                     'competitor': d.CompetitorNbr.iloc[i], 'order': d.OrderOfPerform.iloc[i],
                     'round': rnd.get(d.RoundName.iloc[i], d.RoundName.iloc[i]),
                     'division': dn.get(d.Division.iloc[i], d.Division.iloc[i]), 'gender': d.Gender.iloc[i],
                     'category': cat.get(d.Category.iloc[i], d.Category.iloc[i]), 'slot': slot,
                     'form': form.split(' [')[0], 'pen_ot': d[f'Pen_OT_{slot}'].iloc[i],
                     'pen_oob': d[f'Pen_OOB_{slot}'].iloc[i], 'acc_avg_official': d[f'Acc_Avg_{slot}'].iloc[i],
                     'pre_avg_official': d[f'Pre_Avg_{slot}'].iloc[i]}
                for j, av, pv in zip(SEATS, acc[i], pre[i]):
                    r[f'acc_{j}'] = av if av >= 0 else np.nan    # -1 = seat not used
                    r[f'pre_{j}'] = pv if pv >= 0 else np.nan
                rows.append(r)
        print(f'{tag}: {sum(1 for r in rows if r["db"] == tag)} scored form performances')
    df = pd.DataFrame(rows)
    df['n_judges'] = df[[f'acc_{j}' for j in SEATS]].notna().sum(axis=1)
    df['kind'] = np.where(df.division.str.startswith('Pairs'), 'pair',
                          np.where(df.division.str.startswith('Teams'), 'team', 'individual'))
    return df


def clean(df):
    rec = ~df.form.isin(['Freestyle', 'Demo Team', 'Traditional'])
    seats = [j for j in SEATS if df[f'acc_{j}'].notna().any()]
    A, P = df[[f'acc_{j}' for j in seats]], df[[f'pre_{j}' for j in seats]]
    ok = (((A > 0) & (A <= 4)) | A.isna()).all(axis=1) & (((P > 0) & (P <= 6)) | P.isna()).all(axis=1)
    print(f'dropped {int((~rec).sum())} non-recognized rows and {int((rec & ~ok).sum())} rows with corrupt cells')
    return df[rec & ok].copy()


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    df = tidy(src)
    df.to_csv(out, index=False)
    c = clean(df)
    c.to_csv(out.replace('.csv', '_clean.csv'), index=False)
    print(f'{len(df)} rows -> {out}; {len(c)} clean rows')
