"""Koryo / Keumgang form files, the crane stance, single-camera competition video (mat calibration), and the
judge-panel statistics used against the Nationals and World Championships scores."""
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import extract, judges, mat as MAT, score, synth  # noqa: E402

STANCES = score.load_stances()['stances']


@pytest.mark.parametrize('name,n_moves,kihap', [('koryo', 30, [11, 30]), ('keumgang', 27, [11, 21])])
def test_black_belt_form_files_are_consistent(name, n_moves, kihap):
    form = score.load_form(name)
    assert form['movements'] == n_moves and form['kihap_moves'] == kihap
    assert [h['hold'] for h in form['holds']] == list(range(len(form['holds'])))
    assert form['holds'][0]['moves'] == ['junbi'] and form['holds'][-1]['moves'] == ['baro']
    moves = sorted({m for h in form['holds'] for m in h['moves'] if isinstance(m, int)})
    assert moves == list(range(1, n_moves + 1))          # every movement belongs to a stop
    for h in form['holds']:
        assert h['stance'] in STANCES, h
        assert h['facing'] in 'NESW'


def _two_cam(tmp_path, name, errors=None):
    form = score.load_form(name)
    world, truth, _, _ = synth.make_performance(form, errors=errors)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), seed=1)
    return form, world, f, score.run(f, l, name, str(tmp_path / 'r'))


@pytest.mark.parametrize('name', ['koryo', 'keumgang'])
def test_black_belt_forms_run_clean(tmp_path, name):
    form, _, _, (log, rows) = _two_cam(tmp_path, name)
    assert log.accuracy == 4.0, log.table()
    assert not [f for f in log.flags if f.kind == 'missing_hold'], log.table()


def test_crane_stance_errors(tmp_path):
    # Keumgang 8: raised foot only to mid-shin -> "lifted foot is below the knee" (WT guideline p. 61), 0.1
    _, _, _, (log, _) = _two_cam(tmp_path, 'keumgang', {8: {'lift_m': 0.12}})
    assert [(d.rule_id, d.hold) for d in log.deductions] == [('S01', 8)], log.table()
    assert 'lift' in log.deductions[0].note
    # Keumgang 15: foot never lifted -> HK01 (raised foot on the ground), 0.3, and no extra 0.1 for the same move
    _, _, _, (log, _) = _two_cam(tmp_path, 'keumgang', {15: {'lift_m': 0.0}})
    assert [(d.rule_id, d.hold) for d in log.deductions] == [('HK01', 15)], log.table()


def test_homography_recovers_floor_points():
    floor = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5], [0, 0]], float)
    H_true = np.array([[80, 25, 960], [-5, -30, 700], [0.002, 0.02, 1.0]])
    q = (H_true @ np.c_[floor, np.ones(5)].T).T
    img = q[:, :2] / q[:, 2:]
    H = MAT.fit_homography(img[:4], floor[:4])
    assert np.allclose(MAT.to_floor(H, img), floor, atol=1e-6)


def _mat_run(tmp_path, name, errors=None):
    form = score.load_form(name)
    world, *_ = synth.make_performance(form, errors=errors)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    with open(tmp_path / 'mat.yaml', 'w') as fh:
        yaml.safe_dump({'camera_look': 'S', 'points': synth.mat_points(world, 'S')}, fh)
    return score.run(f, None, name, str(tmp_path / 'r'), mat=str(tmp_path / 'mat.yaml'))


def test_one_camera_with_mat_finds_what_two_cameras_find(tmp_path):
    # same planted errors as test_pipeline: short stance, wrong stance type, wrong direction
    log, rows = _mat_run(tmp_path, 'taegeuk_1', {5: {'length_fl': 2.0}, 8: {'facing': 'N'}, 15: {'length_fl': 3.0}})
    assert {(d.rule_id, d.hold) for d in log.deductions} == {('S02', 5), ('D02', 8), ('S01', 15)}, log.table()
    assert log.meta['mat']['foot_samples'] >= 10
    assert abs(log.meta['mat']['foot_m'] - synth.FOOT) < 0.03          # foot length measured from the video
    # North-South stances, invisible to an uncalibrated front camera, are measured
    assert all(r['length_fl'] is not None for r in rows if r['expected_stance'] == 'ap_gubi')


@pytest.mark.parametrize('name', ['koryo', 'keumgang'])
def test_one_camera_with_mat_black_belt_clean(tmp_path, name):
    log, _ = _mat_run(tmp_path, name)
    assert log.accuracy == 4.0, log.table()


def test_single_uncalibrated_camera_flags_direction_instead_of_deducting(tmp_path):
    form = score.load_form('taegeuk_1')
    world, *_ = synth.make_performance(form, errors={3: {'facing_deg': 40}})
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    log, _ = score.run(f, None, 'taegeuk_1', str(tmp_path / 'r'))
    assert not [d for d in log.deductions if d.rule_id in ('D01', 'D02')], log.table()
    assert any(fl.kind == 'direction_unverified' for fl in log.flags), log.table()


def test_official_score_drops_high_and_low_with_five_judges():
    M = np.array([[3.6, 3.4, 3.4, 3.4, 3.4], [3.6, 3.5, 3.6, 3.5, 3.6], [3.0, 3.3, 3.6, np.nan, np.nan]])
    assert np.allclose(judges.official(M), [3.4, (3.6 + 3.6 + 3.5) / 3, 3.3])


def test_panel_statistics_and_model_comparison():
    rng = np.random.default_rng(0)
    truth = rng.uniform(2.5, 3.8, 300)
    M = np.round(truth[:, None] + rng.normal(0, 0.12, (300, 5)), 1)
    s, a = judges.icc(M)
    assert 0.6 < s < a < 1.0
    perfect = np.repeat(truth[:, None], 5, 1)
    assert judges.icc(perfect)[0] == pytest.approx(1.0)
    cmp = judges.compare(truth, M)                    # a model that knows the truth judges like one more judge
    assert cmp.inside_panel_range.mean() > 0.9
    assert cmp.model_vs_panel_mean.mean() < cmp.judge_vs_others_mean.mean()


def test_extract_can_follow_the_left_or_right_athlete():
    def person(x, scale):
        c = np.full((16, 3), np.nan, np.float32)
        c[:, 0], c[:, 1], c[:, 2] = x + scale * np.linspace(-1, 1, 16), 500 + scale * np.linspace(0, 4, 16), 0.9
        return c
    cps = [person(1400, 40), person(500, 38), person(960, 10)]   # right athlete, left athlete, small referee
    assert extract.pick_index(cps, None, 'left') == 1
    assert extract.pick_index(cps, None, 'right') == 0
    assert extract.pick_index(cps, None) == 0
