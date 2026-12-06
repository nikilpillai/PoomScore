"""End-to-end checks on synthetic Taegeuk 1 with planted errors (each has a known right answer)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import geometry as G, score, synth  # noqa: E402

FORM = score.load_form('taegeuk_1')
ERRORS = {3: {'facing_deg': 40}, 5: {'length_fl': 2.0}, 8: {'facing': 'N'},
          9: {'double_step': True}, 15: {'length_fl': 3.0}}
STOPS = {12: 3.5}


def _run(tmp_path, errors=None, stops=None, lateral=True, noise=0.6, seed=0):
    world, truth, _, _ = synth.make_performance(FORM, errors=errors, stops=stops)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'), noise_px=noise, seed=seed)
    l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), noise_px=noise, seed=seed + 1) if lateral else None
    log, rows = score.run(f, l, 'taegeuk_1', str(tmp_path / 'out' / 'r'))
    return log, rows, truth


def test_image_right_convention():
    # frontal camera looks S: athlete facing N has their left (W) on image right
    assert np.allclose(G.image_right('S'), G.vec('W'))
    assert np.allclose(G.image_right('W'), G.vec('N'))


def test_clean_performance_scores_full(tmp_path):
    log, rows, _ = _run(tmp_path)
    assert log.accuracy == 4.0, log.table()
    assert len(rows) == 18
    assert log.meta['cameras'] == {'frontal': 'S', 'lateral': 'W'}


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_clean_with_more_jitter_has_no_false_alarms(tmp_path, seed):
    log, _, _ = _run(tmp_path, noise=1.2, seed=seed)
    assert log.accuracy == 4.0, log.table()


def test_planted_errors_found_at_the_right_moves(tmp_path):
    log, _, truth = _run(tmp_path, ERRORS, STOPS)
    got = {(d.rule_id, d.hold) for d in log.deductions}
    # hold 3's 40-degree tilt is NOT scored with two cameras (D01 needs perspective-corrected widths), and
    # the double step at hold 9 is a review flag until checked against a judge (F02 is flag-only for now)
    want = {('S02', 5), ('D02', 8), ('T03', 12), ('S01', 15)}
    assert got == want, log.table()
    assert any(f.kind == 'double_step' and 'moves 10' in f.note for f in log.flags), log.table()
    for d in log.deductions:   # timestamp within 0.3 s of the planted hold's start
        assert abs(d.t_start - truth[d.hold] / 30.0) < 0.3, (d.rule_id, d.t_start, truth[d.hold] / 30)
    assert log.accuracy == pytest.approx(4.0 - (0.3 + 0.3 + 0.3 + 0.1))
    assert log.meta['floor_calibration']['ok']


def test_single_frontal_camera_cannot_see_north_south_stances(tmp_path):
    log, _, _ = _run(tmp_path, lateral=False)
    # Ap-gubi holds 5/6, 11/12, 17, 18 face N or S, i.e. toward/away from the frontal camera: their length
    # can't be seen, so they must be reported as unchecked (never silently passed)
    unchecked = [f for f in log.flags if f.kind in ('stance_partial', 'stance_unmeasured')]
    assert len(unchecked) >= 4, log.table()
    assert log.accuracy == 4.0


def test_taegeuk_2_draft_config_runs_clean(tmp_path):
    form = score.load_form('taegeuk_2')
    world, *_ = synth.make_performance(form)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), seed=1)
    log, rows = score.run(f, l, 'taegeuk_2', str(tmp_path / 'r'))
    assert log.accuracy == 4.0 and len(rows) == len(form['holds']), log.table()


def test_turning_the_wrong_way_is_caught(tmp_path):
    # move 13 should turn left to face W; the athlete turns to E instead, left foot still in front.
    # The stance lies on the right line, so only the toes show the mistake.
    log, _, truth = _run(tmp_path, {11: {'facing': 'E'}})
    d02 = [d for d in log.deductions if d.rule_id == 'D02']
    assert len(d02) == 1 and d02[0].hold == 11, log.table()


def _run_form(tmp_path, name, errors=None, stops=None):
    form = score.load_form(name)
    world, truth, _, _ = synth.make_performance(form, errors=errors, stops=stops)
    f = synth.write_npz(world, 'S', str(tmp_path / 'F.npz'))
    l = synth.write_npz(world, 'W', str(tmp_path / 'L.npz'), seed=1)
    log, rows = score.run(f, l, name, str(tmp_path / 'r'))
    return form, log, rows, truth


@pytest.mark.parametrize('n', range(1, 9))
def test_every_taegeuk_form_runs_clean(tmp_path, n):
    # each form file, performed correctly: every stop matched to its move, nothing deducted
    form, log, rows, _ = _run_form(tmp_path, f'taegeuk_{n}')
    assert log.accuracy == 4.0 and len(rows) == len(form['holds']), log.table()
    assert not [f for f in log.flags if f.kind in ('missing_hold', 'feet_out_of_view')], log.table()


def test_slow_movement_is_not_a_forgotten_move(tmp_path):
    # Taegeuk 6 move 10 is done slowly (~5 s, 4-9 s permitted): only stillness past 9 + 3 s counts as a T03 stop
    for s in (5.5, 8.6):
        _, log, _, _ = _run_form(tmp_path, 'taegeuk_6', stops={10: s})
        assert not [d for d in log.deductions if d.rule_id == 'T03'], log.table()
    _, log, _, _ = _run_form(tmp_path, 'taegeuk_6', stops={10: 12.6})
    assert [(d.rule_id, d.hold) for d in log.deductions] == [('T03', 10)], log.table()


def test_narrow_riding_stance_is_caught(tmp_path):
    # Juchum-seogi's feet lie ACROSS the facing direction, so its width (not length) is scored
    _, log, _, truth = _run_form(tmp_path, 'taegeuk_7', errors={19: {'width_fl': 1.2}})
    got = [(d.rule_id, d.hold) for d in log.deductions]
    assert got == [('S01', 19)], log.table()
    assert 'width' in log.deductions[0].note
