"""Extraction plumbing (caching, naming, npz format) with a fake pose model, and calibration on synthetic holds."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import calibrate, extract, score, synth  # noqa: E402


class FakeRunner:
    name = 'rtmpose_halpe26'

    def __init__(self):
        self.calls = 0

    def start_video(self):
        pass

    def __call__(self, frame, t_ms):
        self.calls += 1
        return [np.tile([100.0, 200.0, 0.9], (26, 1)).astype(np.float32)]


def _video(path, n=12):
    import cv2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
    for _ in range(n):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()


def test_mendeley_layout_naming_and_cache(tmp_path):
    vdir = tmp_path / 'videos'
    _video(str(vdir / 'Data/video/Taegeuk_3rd/Frontal/3rd_Frontal.mp4'))
    _video(str(vdir / 'Data/video/Taegeuk_3rd/Lateral/3rd_Lateral.mp4'))
    out = tmp_path / 'kp'
    r = FakeRunner()
    done = extract.run_all(str(vdir), str(out), runner=r)
    assert len(done) == 2 and r.calls == 24
    name = 'Data__video__Taegeuk_3rd__Frontal__3rd_Frontal__rtmpose_halpe26.npz'
    d = np.load(out / name)
    assert d['common'].shape == (12, 16, 3) and d['native'].shape == (12, 26, 3)
    assert extract.form_of(name) == 'taegeuk_3'
    assert extract.run_all(str(vdir), str(out), runner=r) == [] and r.calls == 24   # cached
    pairs = score.pair_views(str(out))
    assert pairs[0][0] == 'taegeuk_3' and pairs[0][2].endswith('3rd_Lateral__rtmpose_halpe26.npz')


def test_calibration_tightens_to_reference(tmp_path):
    form = score.load_form('taegeuk_1')
    paths = []
    for seed in range(3):
        world, *_ = synth.make_performance(form, seed=seed)
        f = synth.write_npz(world, 'S', str(tmp_path / f'F{seed}.npz'), seed=seed)
        l = synth.write_npz(world, 'W', str(tmp_path / f'L{seed}.npz'), seed=seed + 10)
        score.run(f, l, 'taegeuk_1', str(tmp_path / f'r{seed}'))
        paths.append(str(tmp_path / f'r{seed}_holds.csv'))
    res = calibrate.calibrate(paths)
    lo, hi = res['stances']['ap_gubi']['length_fl']
    assert lo < 4.0 < hi and hi - lo < 1.5   # synthetic Ap-gubi is 4.0 fl
