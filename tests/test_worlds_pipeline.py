"""The Worlds pipeline end to end on synthetic clips, the motion features, the learned layer and the
slow-movement timing check."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import features as FT, judges as JG, model as MD, score, synth, worlds  # noqa: E402

PLANTS = [{}, {5: {'length_fl': 2.0}}, {8: {'facing': 'N'}}, {5: {'length_fl': 2.0}, 15: {'length_fl': 3.0}},
          {15: {'length_fl': 3.0}}, {}]


def _clips(tmp_path, n_athletes=6, judge_sd=0.08, seed=0):
    """Synthetic 'competition' clips: Taegeuk 1 with planted errors, one calibrated camera, 7 judges whose
    Accuracy is the planted truth plus judge noise, rounded to 0.1 as real judges enter it."""
    rng = np.random.default_rng(seed)
    kp_dir, rows = tmp_path / 'kp', []
    kp_dir.mkdir()
    form = score.load_form('taegeuk_1')
    pts = {0.1: ('S01',), 0.3: ('S02', 'D02')}
    for a in range(n_athletes):
        for k in range(2):
            plant = PLANTS[(a + k) % len(PLANTS)]
            world, *_ = synth.make_performance(form, errors=plant, seed=a * 10 + k)
            name = f'ath{a}_f{k}'
            synth.write_npz(world, 'S', str(kp_dir / f'{name}__rtmpose_halpe26.npz'), seed=a * 10 + k)
            mat = tmp_path / f'mat_{name}.yaml'
            with open(mat, 'w') as fh:
                yaml.safe_dump({'camera_look': 'S', 'points': synth.mat_points(world, 'S')}, fh)
            truth = 4.0 - sum(0.3 if 'facing' in e or e.get('length_fl', 9) < 2.5 else 0.1 for e in plant.values())
            judges = np.round(truth - 0.4 + rng.normal(0, judge_sd, 7), 1)   # judges also take off for hands etc.
            r = {'short_name': name, 'form': 'taegeuk_1', 'athlete': f'ath{a}', 'athlete_side': 'left',
                 'mat': str(mat), 'camera_look': 'S'}
            r.update({f'acc_J{j + 1}': judges[j] for j in range(7)})
            r.update({f'pre_J{j + 1}': round(5.0 + rng.normal(0, 0.1), 1) for j in range(7)})
            rows.append(r)
    pd.DataFrame(rows).to_csv(tmp_path / 'clips.csv', index=False)
    return tmp_path / 'clips.csv', kp_dir


def test_worlds_pipeline_end_to_end(tmp_path):
    clips, kp_dir = _clips(tmp_path)
    out = tmp_path / 'out'
    summary = worlds.run(str(clips), str(tmp_path / 'videos'), str(kp_dir), str(out), skip_extract=True)
    assert summary['performances_scored'] == 12
    ds = pd.read_csv(out / 'dataset.csv')
    for col in ('poomscore_accuracy', 'n_S02', 'hand_speed_p95', 'form_duration_s', 'hold_sway_tl', 'acc_J7'):
        assert col in ds.columns, col
    vs = pd.read_csv(out / 'vs_judges.csv')
    assert len(vs) == 12 and vs['n_judges'].eq(7).all()
    rep = json.load(open(out / 'model' / 'report.json'))['Accuracy']
    # judges here take 0.4 more than the rules engine sees, every time: the rules alone are off by ~0.4,
    # the learned layer removes that bias, and beats predicting the average
    assert rep['rules_only_bias'] == pytest.approx(0.4, abs=0.1)
    assert rep['model_MAE_cv'] < rep['rules_only_MAE']
    assert rep['model_MAE_cv'] < rep['mean_baseline_MAE_cv']
    assert os.path.exists(out / 'model' / 'model_acc.json')


def test_pipeline_skips_forms_without_a_file(tmp_path, capsys):
    clips, kp_dir = _clips(tmp_path, n_athletes=1)
    df = pd.read_csv(clips)
    df.loc[0, 'form'] = 'taebaek'
    df.to_csv(clips, index=False)
    worlds.run(str(clips), str(tmp_path / 'v'), str(kp_dir), str(tmp_path / 'o'), skip_extract=True)
    assert 'no config/forms/taebaek.yaml' in capsys.readouterr().out


def test_ridge_recovers_a_linear_rule():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = 3.0 + 0.2 * X[:, 0] - 0.1 * X[:, 2]
    m = MD.Ridge(0.01).fit(X, y)
    assert np.allclose(m.predict(X), y, atol=1e-3)
    d = m.to_dict(['a', 'b', 'c'])
    assert np.allclose(MD.Ridge.from_dict(d).predict(X), y, atol=1e-3)


def test_features_on_a_scored_performance(tmp_path):
    form = score.load_form('taegeuk_8')
    world, *_ = synth.make_performance(form)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), seed=1)
    log, rows = score.run(f, l, 'taegeuk_8', str(tmp_path / 'r'))
    feats = FT.compute(f, log.to_dict(), rows, form, score.load_stances())
    assert feats['poomscore_accuracy'] == 4.0
    assert feats['stops_matched'] == len(form['holds']) - 2
    assert feats['kick_height_max_tl'] > 0.5          # Taegeuk 8 has kicks: the ankle rises well above the hips
    assert 0 < feats['hand_speed_p95'] < 50
    assert feats['form_duration_s'] > 10


def test_panel_only_rows_compare_to_the_published_score():
    df = pd.DataFrame({'published_accuracy': [3.48, 3.24]})
    cmp = JG.compare([3.5, 3.0], JG.panel_matrix(df))
    assert list(cmp['model_vs_panel_mean']) == [0.02, 0.24]
    assert cmp['judge_vs_others_mean'].isna().all()


def test_slow_movement_done_fast_is_flagged(tmp_path):
    form = score.load_form('taegeuk_6')

    def run(stops):
        world, *_ = synth.make_performance(form, stops=stops)
        f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
        l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), seed=1)
        return score.run(f, l, 'taegeuk_6', str(tmp_path / 'r'))

    log, _ = run({10: 1.0})
    assert any(fl.kind == 'slow_too_fast' for fl in log.flags), log.table()
    log, rows = run({10: 5.5})
    assert not any(fl.kind == 'slow_too_fast' for fl in log.flags), log.table()
    assert [r['slow_s'] for r in rows if 'slow_s' in r][0] == pytest.approx(5.5, abs=0.3)


def test_injected_short_stance_is_caught_and_video_renders(tmp_path):
    """validate.inject on a two-camera synthetic performance: a 50% shorter stance is deducted at that move,
    and the Demo 2 video renders."""
    from poomscore import report as RP, validate as VA
    form = score.load_form('taegeuk_1')
    world, *_ = synth.make_performance(form)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F__rtmpose_halpe26.npz'))
    l = synth.write_npz(world, 'W', str(tmp_path / 'L__rtmpose_halpe26.npz'), seed=1)
    log0, rows = score.run(f, l, 'taegeuk_1', str(tmp_path / 'clean'))
    assert log0.accuracy == 4.0
    h = [r for r in rows if r['expected_stance'] == 'ap_gubi'][1]
    lead = {x['hold']: x.get('lead') for x in form['holds']}[h['hold']]
    F, L = np.load(f)['common'].astype(float), np.load(l)['common'].astype(float)
    ed = VA.inject(F, L, dict(h, expected_lead=lead), 'very_short')
    VA._save(f, ed[0], str(tmp_path / 'F2.npz')); VA._save(l, ed[1], str(tmp_path / 'L2.npz'))
    log, _ = score.run(str(tmp_path / 'F2.npz'), str(tmp_path / 'L2.npz'), 'taegeuk_1', str(tmp_path / 'inj'))
    assert any(d.hold == h['hold'] and d.rule_id in ('S01', 'S02') for d in log.deductions), log.table()
    out = RP.demo_video(str(tmp_path / 'F2.npz'), str(tmp_path / 'L2.npz'), log.to_dict(), str(tmp_path / 'demo.mp4'))
    assert os.path.getsize(out) > 10_000


def test_stance_diagrams(tmp_path):
    """Task 8: the stance reference sheet and expected-vs-measured cards render."""
    from poomscore import diagrams as DG
    assert os.path.getsize(DG.sheet(str(tmp_path / 'sheet.png'))) > 20_000
    res = {'deductions': [{'rule_id': 'S01', 'points': 0.1, 'moves': [8], 'timestamp': '0:10.87',
                           'note': 'ap_gubi length 2.1 foot lengths (range 3.3-4.8)', 'measured': {'length_fl': 2.1}}]}
    assert os.path.getsize(DG.cards(res, str(tmp_path / 'cards.png'))) > 10_000
    assert DG.cards({'deductions': []}, str(tmp_path / 'none.png')) is None
