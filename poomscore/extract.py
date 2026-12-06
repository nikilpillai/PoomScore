"""Batch keypoint extraction (Task 1: full Mendeley Taegeuk 1-8 set).

Runs anywhere: Colab, a laptop, or a server. Nothing here imports google.colab.
Output format matches the M0.3 bake-off notebook, so existing .npz files are reused:
    <out_dir>/<video_id>__<model>.npz  with keys common, native, found, fps, width, height, runtime_fps

Usage:
    python -m poomscore.extract --video-dir /content/drive/MyDrive/CSL_Poomsae/videos \
        --out-dir /content/drive/MyDrive/CSL_Poomsae/pose_bakeoff/keypoints
Rerun the same command after a disconnect; finished videos are skipped.
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np

from .joints import COMMON, J, MAPS

VIDEO_EXTS = ('*.mp4', '*.MP4', '*.mov', '*.MOV')


# ---------- video discovery / naming (same convention as the notebook) ----------
def find_videos(video_dir, filt=''):
    vids = sorted({p for e in VIDEO_EXTS for p in glob.glob(f'{video_dir}/**/{e}', recursive=True)})
    if filt:
        vids = [v for v in vids if filt.lower() in v.lower()]
    return vids


def video_id(path, video_dir):
    rel = os.path.splitext(os.path.relpath(path, video_dir))[0]
    return rel.replace(os.sep, '__').replace('/', '__').replace(' ', '_')


def view_of(path):
    p = path.lower()
    return 'frontal' if 'frontal' in p else 'lateral' if 'lateral' in p else 'other'


def form_of(path):
    """'Data/video/Taegeuk_3rd/...' -> 'taegeuk_3'. Returns None if not a Taegeuk file."""
    m = re.search(r'taegeuk[_\s-]*(\d)', path.lower())
    return f'taegeuk_{m.group(1)}' if m else None


def kp_path(out_dir, vid, model):
    return os.path.join(out_dir, f'{vid}__{model}.npz')


# ---------- device ----------
def onnx_device():
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
    except ImportError:
        return 'cpu'
    except AttributeError as e:   # half-removed install: CPU and GPU builds share one folder
        raise RuntimeError('onnxruntime is broken (usually after uninstalling onnxruntime with onnxruntime-gpu '
                           'present). Fix: pip uninstall -y onnxruntime onnxruntime-gpu && '
                           'pip install --force-reinstall --no-deps onnxruntime-gpu') from e
    if os.environ.get('POOMSCORE_DEVICE'):   # override: cpu, cuda or mps
        return os.environ['POOMSCORE_DEVICE']
    if 'CUDAExecutionProvider' in prov:
        return 'cuda'
    # Apple silicon: CPU, not CoreML. onnxruntime's CoreML provider fails on the YOLOX detector
    # ("CoreML static output shape ({1,1,1,8400,8400}) and inferred shape ({1,8400}) have different ranks").
    return 'cpu'


# ---------- runners ----------
class RTMPoseRunner:
    """Top-down YOLOX person detector + RTMPose-x trained on Halpe26 (body + feet).

    det_every: run the person detector every N frames and, in between, take each person's box from their pose
    in the previous frame (expanded 25%). The detector (YOLOX-x) is the heavier model, so on a laptop CPU this
    roughly doubles the speed. Default: every frame on a GPU, every 5th frame on a CPU; override with
    POOMSCORE_DET_EVERY or --det-every."""
    name = 'rtmpose_halpe26'

    def __init__(self, mode='performance', device=None, det_every=None):
        self.device = device or onnx_device()
        from rtmlib import BodyWithFeet
        if self.device == 'cpu' and sys.platform != 'darwin':
            print('WARNING: RTMPose on CPU runs ~0.3 fps (the 40-minute problem). '
                  'In Colab: Runtime > Change runtime type > T4 GPU, then '
                  'pip uninstall onnxruntime && pip install onnxruntime-gpu')
        self.model = BodyWithFeet(mode=mode, backend='onnxruntime', device=self.device)
        env = os.environ.get('POOMSCORE_DET_EVERY')
        self.det_every = int(det_every or env or (1 if self.device == 'cuda' else 5))
        self.start_video()

    def start_video(self):
        self.frame_i, self.boxes = 0, []

    def __call__(self, frame_bgr, t_ms):
        if self.det_every <= 1:
            kps, scores = self.model(frame_bgr)  # (N, 26, 2), (N, 26)
        else:
            if self.frame_i % self.det_every == 0 or not self.boxes:
                self.boxes = list(self.model.det_model(frame_bgr))
            self.frame_i += 1
            if not self.boxes:
                return []
            kps, scores = self.model.pose_model(frame_bgr, bboxes=self.boxes)
            from rtmlib.tools.solution.pose_tracker import pose_to_bbox
            self.boxes = [pose_to_bbox(k[s > 0.3]) for k, s in zip(kps, scores) if (s > 0.3).sum() >= 5]
        if kps is None or len(kps) == 0:
            return []
        return [np.concatenate([kps[i], scores[i][:, None]], axis=1).astype(np.float32)
                for i in range(len(kps))]


RUNNERS = {'rtmpose_halpe26': RTMPoseRunner}


# ---------- tracking the athlete ----------
def to_common(person, model):
    out = np.full((len(COMMON), 3), np.nan, np.float32)
    for j, idx in enumerate(MAPS[model]):
        if idx is not None:
            out[j] = person[idx]
    return out


def hip_center(c):
    return np.nanmean(c[[J['l_hip'], J['r_hip']], :2], axis=0)


def bbox_area(c):
    xy = c[:, :2][np.isfinite(c[:, 0])]
    return 0.0 if len(xy) < 2 else float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]))


def pick_index(cps, prev_center, athlete='largest'):
    """First frame: the largest person, or with athlete='left'/'right' the leftmost/rightmost of the people at
    least 40% as large as the largest (two athletes perform side by side in WT/USATKD elimination rounds; the
    referees and coaches are smaller in frame). Then whoever is closest to the previous hip position."""
    if not cps:
        return None
    if prev_center is None:
        areas = np.array([bbox_area(c) for c in cps])
        if athlete in ('left', 'right'):
            big = [i for i in range(len(cps)) if areas[i] >= 0.4 * areas.max() and np.all(np.isfinite(hip_center(cps[i])))]
            if big:
                xs = [hip_center(cps[i])[0] for i in big]
                return big[int(np.argmin(xs) if athlete == 'left' else np.argmax(xs))]
        return int(np.argmax(areas))
    d = []
    for c in cps:
        hc = hip_center(c)
        d.append(np.linalg.norm(hc - prev_center) if np.all(np.isfinite(hc)) else np.inf)
    return int(np.argmin(d))


# ---------- extraction ----------
def extract(runner, path, out_path, max_frames=None, progress=True, athlete='largest'):
    return extract_multi(runner, path, {athlete: out_path}, max_frames, progress)[athlete]


def extract_multi(runner, path, outs, max_frames=None, progress=True):
    """One pass over the video for several athletes: outs = {'left': path, 'right': path} (or {'largest': path}).
    Two athletes perform side by side in elimination rounds; the pose model already runs on every person in the
    frame, so tracking both costs the same as tracking one. A person picked for one athlete is not offered to
    the other in the same frame."""
    import cv2
    todo = {a: o for a, o in outs.items() if not os.path.exists(o)}
    if not todo:
        return outs
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    runner.start_video()
    tr = {a: {'common': [], 'native': [], 'found': [], 'prev': None} for a in todo}
    i, t0 = 0, time.time()
    it = range(total)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc=os.path.basename(next(iter(todo.values()))), leave=False)
        except ImportError:
            pass
    for _ in it:
        ok, frame = cap.read()
        if not ok:
            break
        people = runner(frame, int(round(i * 1000.0 / fps)))
        cps = [to_common(p, runner.name) for p in people]
        taken = set()
        for a, d in tr.items():
            avail = [j for j in range(len(cps)) if j not in taken]
            k = pick_index([cps[j] for j in avail], d['prev'], a)
            k = None if k is None else avail[k]
            if k is None:
                d['common'].append(np.full((len(COMMON), 3), np.nan, np.float32)); d['native'].append(None)
                d['found'].append(False)
            else:
                taken.add(k)
                d['common'].append(cps[k]); d['native'].append(people[k]); d['found'].append(True)
                hc = hip_center(cps[k])
                if np.all(np.isfinite(hc)):
                    d['prev'] = hc
        i += 1
    cap.release()
    elapsed = time.time() - t0
    for a, d in tr.items():
        out_path = todo[a]
        shape = next((n.shape for n in d['native'] if n is not None), (1, 3))
        native = np.stack([n if n is not None else np.full(shape, np.nan, np.float32) for n in d['native']])
        tmp = out_path + '.tmp.npz'   # write then rename, so a disconnect never leaves a half file "cached"
        np.savez_compressed(tmp, common=np.stack(d['common']), native=native, found=np.array(d['found']),
                            fps=fps, width=W, height=H, runtime_fps=i / max(elapsed, 1e-6))
        os.replace(tmp, out_path)
    return outs
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    runner.start_video()
    common, native, found = [], [], []
    prev, i, t0 = None, 0, time.time()
    it = range(total)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc=os.path.basename(out_path), leave=False)
        except ImportError:
            pass
    for _ in it:
        ok, frame = cap.read()
        if not ok:
            break
        people = runner(frame, int(round(i * 1000.0 / fps)))
        cps = [to_common(p, runner.name) for p in people]
        k = pick_index(cps, prev, athlete)
        if k is None:
            common.append(np.full((len(COMMON), 3), np.nan, np.float32)); native.append(None); found.append(False)
        else:
            common.append(cps[k]); native.append(people[k]); found.append(True)
            hc = hip_center(cps[k])
            if np.all(np.isfinite(hc)):
                prev = hc
        i += 1
    cap.release()
    elapsed = time.time() - t0
    shape = next((n.shape for n in native if n is not None), (1, 3))
    native = np.stack([n if n is not None else np.full(shape, np.nan, np.float32) for n in native])
    tmp = out_path + '.tmp.npz'   # write then rename, so a disconnect never leaves a half file "cached"
    np.savez_compressed(tmp, common=np.stack(common), native=native, found=np.array(found),
                        fps=fps, width=W, height=H, runtime_fps=i / max(elapsed, 1e-6))
    os.replace(tmp, out_path)
    return out_path


def run_all(video_dir, out_dir, model='rtmpose_halpe26', filt='', max_videos=None, max_frames=None,
            runner=None, athlete='largest'):
    os.makedirs(out_dir, exist_ok=True)
    vids = find_videos(video_dir, filt)
    if max_videos:
        vids = vids[:max_videos]
    todo = [v for v in vids if not os.path.exists(kp_path(out_dir, video_id(v, video_dir), model))]
    print(f'{len(vids)} videos found, {len(vids) - len(todo)} already cached, {len(todo)} to run')
    if not todo:
        return []
    runner = runner or RUNNERS[model]()
    done = []
    for v in todo:
        out = extract(runner, v, kp_path(out_dir, video_id(v, video_dir), model), max_frames, athlete=athlete)
        d = np.load(out)
        print(f'  {video_id(v, video_dir)} | {form_of(v)} | {view_of(v)} | '
              f'{len(d["found"])} frames | {float(d["runtime_fps"]):.1f} fps | '
              f'person found {100 * d["found"].mean():.0f}%')
        done.append(out)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--model', default='rtmpose_halpe26', choices=list(RUNNERS))
    ap.add_argument('--filter', default='', help="substring filter, e.g. 'Taegeuk_3' or 'Frontal'")
    ap.add_argument('--max-videos', type=int)
    ap.add_argument('--max-frames', type=int, help='e.g. 300 for a quick smoke test')
    ap.add_argument('--device', choices=['cpu', 'cuda', 'mps'], help='default: cuda if available, else cpu')
    ap.add_argument('--det-every', type=int, help='run the person detector every N frames (default 1 on GPU, 5 on CPU)')
    ap.add_argument('--athlete', default='largest', choices=['largest', 'left', 'right'],
                    help='which person to track when two athletes perform side by side (as seen on screen)')
    a = ap.parse_args()
    if a.device:
        os.environ['POOMSCORE_DEVICE'] = a.device
    if a.det_every:
        os.environ['POOMSCORE_DET_EVERY'] = str(a.det_every)
    run_all(a.video_dir, a.out_dir, a.model, a.filter, a.max_videos, a.max_frames, athlete=a.athlete)


if __name__ == '__main__':
    main()
