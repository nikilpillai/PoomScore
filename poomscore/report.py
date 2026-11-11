"""Demo outputs (Tasks 8, 9): a floor-pattern diagram with the deductions marked, and an overlay video
with the skeleton plus a banner at each deduction's timestamp.

    python -m poomscore.report --result results/t1.json --kp F.npz [--video F.mp4] --out results/t1
"""
import argparse
import json
import os

import numpy as np

from . import synth
from .joints import J
from .score import load_form

INK, INK2, MUTED, MUTED_DARK = '#0b0b0b', '#52514e', '#b8b6ae', '#8a8880'
SURFACE = '#fcfcfb'
SEV = {0.1: ('#ec835a', '^', 'minor -0.1'), 0.3: ('#d03b3b', 'X', 'major -0.3')}   # status: serious / critical


def ideal_positions(form):
    """Center of the feet for each hold of a correct performance, in stance-step units on the mat."""
    prev, out = None, []
    for h in form['holds']:
        feet = synth.place_feet(prev, h, {})
        out.append((feet['l'] + feet['r']) / 2 / synth.FOOT); prev = feet
    return np.array(out)


def floor_diagram(form, result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if all('floor' in h for h in form['holds']):
        pos = np.array([h['floor'] for h in form['holds']], float) * [1.0, 1.6]
        ys = sorted({round(y, 2) for x, y in pos if abs(x) >= 1})
        # the form's lines (Taegeuk 1: the three bars of the Keon trigram) + the center line
        draw_lines = [(pos[:, 0].min(), pos[:, 0].max(), y) for y in ys]
    else:
        pos = ideal_positions(form)
        draw_lines = []
    fig, ax = plt.subplots(figsize=(6.4, 6.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    if draw_lines:
        for x0, x1, y in draw_lines:
            ax.plot([x0, x1], [y, y], '-', color=MUTED, lw=6, solid_capstyle='round', zorder=1)
        ax.plot([0, 0], [pos[:, 1].min(), max(y for *_, y in draw_lines)], '-', color=MUTED, lw=6,
                solid_capstyle='round', zorder=1)
    else:
        ax.plot(pos[:, 0], pos[:, 1], '-', color=MUTED, lw=2, zorder=1)
    meta = result.get('meta', {})
    missing, hidden = set(meta.get('missing_holds', [])), set(meta.get('hidden_holds', []))
    by_hold = {}
    for d in result['deductions']:
        by_hold.setdefault(d['hold'], []).append(d)
    def label(h, p):
        if isinstance(h['moves'][0], int):
            txt = '/'.join(map(str, h['moves']))
        elif h['moves'][0] == 'junbi':
            txt = 'start / end'
        else:
            return
        left = abs(p[0]) < 0.2   # the trip up the center line: label on the left, clear of the trip back
        ax.annotate(txt, p, xytext=(-6 if left else 6, 6), textcoords='offset points', fontsize=8, color=INK2,
                    ha='right' if left else 'left')

    for k, (h, p) in enumerate(zip(form['holds'], pos)):
        ds = by_hold.get(h['hold'], [])
        if ds:
            worst = max(x['points'] for x in ds)
            color, marker, _ = SEV[worst]
            ax.scatter(*p, s=170, marker=marker, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
            label(h, p)   # one rule per line, centered underneath
            txt = '\n'.join(f"{x['rule_id']} -{x['points']:.1f}" for x in ds)
            # stops squeezed between two others on a line (kick and set back, pivots): rule text above
            above = 1.2 < abs(p[0]) < 1.8
            ax.annotate(txt, p, xytext=(0, 18 if above else -11), textcoords='offset points', ha='center',
                        va='bottom' if above else 'top', fontsize=7.5, color=INK, linespacing=1.2)
        elif h['hold'] in missing:
            ax.scatter(*p, s=60, facecolor=SURFACE, edgecolor=INK2, linewidth=1.5, zorder=2)
            label(h, p)
        elif h['hold'] in hidden:
            ax.scatter(*p, s=55, marker='s', facecolor=SURFACE, edgecolor=MUTED_DARK, linewidth=1.5, zorder=2)
            label(h, p)
        else:
            ax.scatter(*p, s=60, color=INK2, edgecolor=SURFACE, linewidth=2, zorder=2)
            label(h, p)
    for _, (color, marker, label) in SEV.items():
        ax.scatter([], [], marker=marker, color=color, s=90, label=label)
    ax.scatter([], [], color=INK2, s=40, label='no deduction')
    if missing:
        ax.scatter([], [], facecolor=SURFACE, edgecolor=INK2, s=40, label='stop not found (not scored)')
    if hidden:
        ax.scatter([], [], marker='s', facecolor=SURFACE, edgecolor=MUTED_DARK, s=36,
                   label='feet out of camera view (not scored)')
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8)
    top = pos[:, 1].max() + 0.9
    ax.annotate('front (judges)', xy=(0, top + 0.5), xytext=(0, top), ha='center', va='top', fontsize=9,
                color=INK2, arrowprops=dict(arrowstyle='->', color=INK2))
    lost = result['accuracy_deducted']
    n_moves = len([h for h in form['holds'] if isinstance(h['moves'][0], int)])
    scored = n_moves - len(missing) - len(hidden)
    ax.set_title(f"{form['name']}: {lost:.1f} of 4.0 accuracy points lost\n"
                 f"{scored} of {n_moves} stops scored, deductions at {len(by_hold)}", fontsize=11, color=INK,
                 loc='left')
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_xlim(pos[:, 0].min() - 0.8, pos[:, 0].max() + 0.8)
    ax.set_ylim(pos[:, 1].min() - 0.6, pos[:, 1].max() + 1.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


EDGES = [('l_hip', 'l_knee'), ('l_knee', 'l_ankle'), ('r_hip', 'r_knee'), ('r_knee', 'r_ankle'),
         ('l_shoulder', 'l_elbow'), ('l_elbow', 'l_wrist'), ('r_shoulder', 'r_elbow'), ('r_elbow', 'r_wrist'),
         ('l_shoulder', 'r_shoulder'), ('l_hip', 'r_hip'), ('l_shoulder', 'l_hip'), ('r_shoulder', 'r_hip'),
         ('l_ankle', 'l_heel'), ('l_heel', 'l_toe'), ('r_ankle', 'r_heel'), ('r_heel', 'r_toe')]


def overlay_video(kp_npz, result, out_path, video=None, banner_s=1.5, scale=0.5):
    """Skeleton + timestamped deduction banners. Without a source video, draws on a blank frame."""
    import cv2
    d = np.load(kp_npz)
    kp, fps = d['common'], float(d['fps'])
    W, H = int(d['width']), int(d['height'])
    cap = cv2.VideoCapture(video) if video else None
    w, h = int(W * scale), int(H * scale)
    tmp = out_path + '.tmp.mp4'
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    events = sorted(result['deductions'], key=lambda x: x['t_start'])
    running = 4.0
    for t in range(len(kp)):
        if cap:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = np.full((H, W, 3), 245, np.uint8)
        now = t / fps
        hit = [e for e in events if e['t_start'] <= now < e['t_start'] + banner_s]
        color = (59, 59, 208) if any(e['points'] >= 0.3 for e in hit) else (90, 131, 236) if hit else (80, 80, 80)
        for a, b in EDGES:
            pa, pb = kp[t, J[a]], kp[t, J[b]]
            if np.all(np.isfinite(pa[:2])) and np.all(np.isfinite(pb[:2])):
                cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 4, cv2.LINE_AA)
        running = 4.0 - sum(e['points'] for e in events if e['t_start'] <= now)
        cv2.rectangle(frame, (0, 0), (W, 70), (255, 255, 255), -1)
        cv2.putText(frame, f'{int(now // 60)}:{now % 60:05.2f}   Accuracy {max(running, 0):.1f} / 4.0',
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
        for k, e in enumerate(hit):
            y = 130 + 60 * k
            txt = f"move {'/'.join(map(str, e['moves']))}  {e['rule_id']} -{e['points']:.1f}  {e['note']}"
            cv2.rectangle(frame, (20, y - 42), (W - 20, y + 14), (255, 255, 255), -1)
            cv2.putText(frame, txt[:90], (35, y), cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 3, cv2.LINE_AA)
        wr.write(cv2.resize(frame, (w, h)))
    wr.release()
    if cap:
        cap.release()
    # re-encode to H.264 so it plays in Drive and Slides
    os.system(f'ffmpeg -loglevel error -y -i "{tmp}" -c:v libx264 -preset veryfast -pix_fmt yuv420p "{out_path}"')
    if os.path.exists(out_path):
        os.remove(tmp)
    else:
        os.replace(tmp, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--result', required=True, help='JSON from poomscore.score')
    ap.add_argument('--kp', required=True, help='keypoint npz of the view to draw (usually frontal)')
    ap.add_argument('--video', help='matching mp4; omit to draw on a blank background')
    ap.add_argument('--out', required=True, help='output stem')
    a = ap.parse_args()
    with open(a.result) as f:
        res = json.load(f)
    form = load_form(res['form'])
    print(floor_diagram(form, res, a.out + '_floor.png'))
    print(overlay_video(a.kp, res, a.out + '_overlay.mp4', a.video))


if __name__ == '__main__':
    main()
