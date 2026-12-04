"""Turn reference performances into stance tolerances (the plan from Presentation 1, slide 8).

The Mendeley demonstrators are treated as "correct". For each stance type, collect the per-hold
measurements PoomScore produced (results/*_holds.csv) and set the range to median +/- k robust SDs
(1.4826 x median absolute deviation, so a few mis-measured stops don't widen it), never tighter than the
keypoint noise. Writes config/stances_calibrated.yaml for review; it does NOT overwrite stances.yaml,
because a human should compare the two (and cite the change in the journal).

    python -m poomscore.calibrate --holds results/*_holds.csv              # ranges from these holds
    python -m poomscore.calibrate --loo --kp-dir keypoints/ --out results/  # leave-one-form-out test

Leave-one-form-out: each form is scored with ranges learned from the OTHER forms only, so a demonstrator
is never graded against its own measurements. That is the honest estimate of how often PoomScore would
deduct from a clean performance it has not seen.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import yaml

from .score import CFG, load_stances

FEATURES = ('length_fl', 'width_fl', 'knee_deg', 'lift_tl')
MIN_HALF_WIDTH = {'length_fl': 0.25, 'width_fl': 0.15, 'knee_deg': 8.0, 'lift_tl': 0.1}
MAD_TO_SD = 1.4826


def ranges_from(df, base, k=3.0, min_n=6):
    """New stance specs from a table of per-hold measurements (one row per matched hold)."""
    df = df[~df['moves'].astype(str).isin(['junbi', 'baro'])]
    out, info = {}, {}
    for st, spec in base['stances'].items():
        rows = df[df.expected_stance == st]
        new = dict(spec)
        for f in FEATURES:
            if f not in rows or (f == 'lift_tl') != (spec.get('kind') == 'crane'):
                continue    # crane height only for the crane stance; older hold tables have no lift_tl column
            vals = rows[f].dropna().values.astype(float)
            if len(vals) >= min_n:
                med = float(np.median(vals))
                sd = MAD_TO_SD * float(np.median(np.abs(vals - med)))
                half = max(k * sd, MIN_HALF_WIDTH[f])
                lo, hi = med - half, med + half
                if f == 'knee_deg':
                    hi = min(hi, 181.0)
                new[f] = [round(max(lo, 0.0), 2), round(hi, 2)]
                info[f'{st}.{f}'] = {'n': int(len(vals)), 'median': round(med, 3), 'robust_sd': round(sd, 3),
                                     'old': spec.get(f)}
        out[st] = new
    return out, info


def calibrate(paths, k=3.0, min_n=6):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    base = load_stances()
    stances, info = ranges_from(df, base, k, min_n)
    res = {key: v for key, v in base.items() if key not in ('stances', 'sources')}
    res['stances'] = stances
    res['calibration'] = {'files': [os.path.basename(p) for p in paths], 'k_robust_sd': k, **info}
    res['sources'] = base.get('sources', [])
    return res


def leave_one_form_out(kp_dir, out_dir, k=3.0, min_n=6):
    """Score every form twice: with the textbook ranges, and with ranges learned from the other forms."""
    from . import score as S
    base = load_stances()
    pairs = [(f, a, b) for f, a, b in S.pair_views(kp_dir)
             if f and os.path.exists(os.path.join(CFG, 'forms', f'{f}.yaml'))]
    rows, textbook = {}, {}
    for form, fr, la in pairs:
        log, r = S.run(fr, la, form, os.path.join(out_dir, 'textbook', form), stances=base)
        rows[form], textbook[form] = pd.DataFrame(r), log
    table = []
    for form, fr, la in pairs:
        others = pd.concat([rows[g] for g in rows if g != form], ignore_index=True)
        learned, _ = ranges_from(others, base, k, min_n)
        st = dict(base, stances=learned)
        log, _ = S.run(fr, la, form, os.path.join(out_dir, 'loo', form), stances=st)
        table.append({'form': form, 'stops_scored': len([x for x in rows[form].to_dict('records')
                                                         if x['moves'] not in ('junbi', 'baro')]),
                      'textbook': textbook[form].accuracy, 'textbook_n': len(textbook[form].deductions),
                      'loo': log.accuracy, 'loo_n': len(log.deductions),
                      'loo_rules': ' '.join(f'{d.rule_id}@{"/".join(map(str, d.moves))}' for d in log.deductions)})
    return pd.DataFrame(table)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--holds', nargs='+', help='results/*_holds.csv to learn ranges from')
    ap.add_argument('--loo', action='store_true', help='leave-one-form-out evaluation (needs --kp-dir, --out)')
    ap.add_argument('--kp-dir'); ap.add_argument('--out')
    ap.add_argument('--k', type=float, default=3.0, help='half-width in robust SDs (default 3)')
    a = ap.parse_args()
    if a.loo:
        t = leave_one_form_out(a.kp_dir, a.out, a.k)
        print(t.to_string(index=False))
        t.to_csv(os.path.join(a.out, 'leave_one_form_out.csv'), index=False)
        return
    paths = sorted({p for pat in a.holds for p in glob.glob(pat)})
    res = calibrate(paths, a.k)
    path = os.path.join(CFG, 'stances_calibrated.yaml')
    with open(path, 'w') as f:
        f.write('# GENERATED by python -m poomscore.calibrate from the reference performances listed under\n'
                '# calibration.files. Review against config/stances.yaml before using (--stances).\n')
        yaml.safe_dump(res, f, sort_keys=False)
    for key, v in res['calibration'].items():
        if isinstance(v, dict):
            print(f"{key:<24} n={v['n']:<3} median={v['median']:<7} robust_sd={v['robust_sd']:<6} was {v['old']}")
    print('wrote', path)


if __name__ == '__main__':
    main()
