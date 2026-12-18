"""Quick checks of the PoomNet code on synthetic inputs (no data files needed)."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from poomscore.nn import augment as A
from poomscore.nn import data as D
from poomscore.nn import net as N
from poomscore.nn import train as TR


def fake_form(T=200, name='taegeuk_9'):
    rng = np.random.default_rng(0)
    native = rng.normal(500, 50, (T, 26, 3)).astype(np.float32)
    native[..., 2] = 0.9
    x = D.normalise(native)
    holds = pd.DataFrame({'moves': ['1', '2'], 't_start': [1.0, 4.0], 't_end': [2.0, 5.0],
                          'expected_stance': ['ap_gubi', 'beom_seogi'], 'length_fl': [3.5, 1.2],
                          'width_fl': [1.0, 0.4], 'knee_deg': [120.0, 140.0]})
    phase = np.zeros(T, np.int64); stance = np.full(T, -1); meas = np.full((T, 3), np.nan, np.float32)
    hold = np.full(T, -1)
    for i, h in holds.iterrows():
        a, b = int(h.t_start * 30), int(h.t_end * 30)
        phase[a:b + 1] = 1; stance[a:b + 1] = D.stance_class(h.expected_stance); hold[a:b + 1] = i
        meas[a:b + 1] = np.array([h.length_fl, h.width_fl, h.knee_deg]) / D.MEAS_SCALE
    return D.Form(name, {'frontal': x, 'lateral': x.copy()}, phase, stance, meas, hold, holds, 30.0)


def test_normalise_shape_and_centre():
    f = fake_form()
    x = f.x('lateral')
    assert x.shape == (200, 26, 5) and np.isfinite(x).all()
    assert f.x('both').shape == (200, 52, 5)


def test_mirror_twice_is_identity():
    x = fake_form().x('both')[:32]
    assert np.allclose(A.mirror(A.mirror(x)), x)


def test_windows_cover_every_frame():
    for T in (10, 64, 65, 200):
        cover = np.zeros(T, bool)
        for a in D.windows(T, 64, 16):
            cover[a:a + 64] = True
        assert cover.all()


@pytest.mark.parametrize('parts', [False, True])
def test_net_shapes_and_loss(parts):
    m = N.PoomNet(n_joints=52, d=32, depth=1, heads=2, parts=parts)
    x = torch.randn(2, 16, 52, 5)
    out = m(x)
    assert out['phase'].shape == (2, 16, 2) and out['stance'].shape == (2, 16, len(D.CLASSES))
    meas = torch.full((2, 16, 3), float('nan')); meas[:, :4] = 1.0
    loss, _ = N.loss_fn(out, torch.zeros(2, 16, dtype=torch.long), torch.full((2, 16), -1), meas)
    loss.backward()
    assert torch.isfinite(loss)


def test_perfect_phase_finds_every_stop():
    f = fake_form()
    pred = np.stack([1 - f.phase, f.phase], 1).astype(float)
    r = TR.stop_detection(pred, f, f.fps)
    assert r['tp'] == r['n_true'] == r['n_pred'] == 2 and r['start_ms'] == 0


def test_subsample_keeps_labels_aligned():
    f = D.subsample(fake_form(), 2)
    assert f.T == 100 and f.fps == 15.0 and (f.hold >= 0).sum() == (f.phase == 1).sum()


def test_stgcn_shapes():
    m = N.STGCN(n_joints=52, channels=(8, 16))
    out = m(torch.randn(2, 16, 52, 5))
    assert out['stance'].shape == (2, 16, len(D.CLASSES)) and out['phase'].shape == (2, 16, 2)


def test_geo_token():
    m = N.PoomNet(n_joints=52, d=32, depth=1, heads=2, parts=True, geo=True)
    assert m(torch.randn(2, 16, 52, 5))['stance'].shape == (2, 16, len(D.CLASSES))
    g = N.geo_features(torch.randn(2, 4, 26, 5))
    assert g.shape == (2, 4, 8) and torch.isfinite(g).all()
