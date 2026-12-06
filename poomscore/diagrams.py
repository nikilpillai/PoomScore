"""Stance diagrams (Task 8): where the feet should be for each WT stance, and where PoomScore measured them.

Top view, in foot lengths (fl), with the back foot at the origin pointing forward (up the page).
The shaded box is where the front foot may land for the stance to be correct: its length range forward and its
width range sideways, from config/stances.yaml (WT/Kukkiwon descriptions, tuned on the Mendeley reference
performances). The front-knee bend range is printed under each stance.

    python -m poomscore.diagrams sheet docs/figures/stance_reference.png
    python -m poomscore.diagrams cards results/worlds/<clip>.json results/worlds/<clip>_stances.png
"""
import json
import os
import sys

import numpy as np

from . import score as SC

NAMES = {'ap_seogi': 'Walking stance (ap seogi)', 'ap_gubi': 'Front stance (ap kubi)',
         'dwit_gubi': 'Back stance (dwit kubi)', 'beom_seogi': 'Tiger stance (beom seogi)',
         'juchum_seogi': 'Horse-riding stance (juchum seogi)', 'naranhi': 'Ready stance (naranhi seogi)',
         'moa_seogi': 'Feet together (moa seogi)', 'oen_seogi': 'Left/right stance (oen seogi)',
         'kkoa_seogi': 'Cross stance (kkoa seogi)'}
SHEET = ['ap_seogi', 'ap_gubi', 'dwit_gubi', 'beom_seogi', 'juchum_seogi', 'naranhi']
OK, BAD, ZONE, FOOT, INK, MUTED = '#257de0', '#d62728', '#cfe2f8', '#6b6b6b', '#2b2b2b', '#6b6b6b'
FOOT_L, FOOT_W = 1.0, 0.38


def _foot(ax, x, y, angle_deg=0.0, color=FOOT, filled=True, lw=1.5, z=3):
    """A footprint: heel at (x, y), toes toward angle (0 = forward/up)."""
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.transforms as T
    p = FancyBboxPatch((-FOOT_W / 2, 0), FOOT_W, FOOT_L, boxstyle='round,pad=0,rounding_size=0.17',
                       facecolor=color if filled else 'none', edgecolor=color, lw=lw, zorder=z)
    p.set_transform(T.Affine2D().rotate_deg(-angle_deg).translate(x, y) + ax.transData)
    ax.add_patch(p)


def _back_angle(stance):
    return 90.0 if stance == 'dwit_gubi' else (0.0)   # back stance: back foot turned out ~90 deg


def draw_stance(ax, stance, spec, measured=None, title=None, sizes=(18, 16)):
    """One stance: allowed front-foot zone, back foot at the origin, and (if given) the measured front foot."""
    from matplotlib.patches import Rectangle
    L0, L1 = spec.get('length_fl', [0, 0])
    W0, W1 = spec.get('width_fl', [0, 0])
    line = spec.get('line')
    if line == 'across':          # feet side by side: the gap is the width
        zone = (W0, -0.15, W1 - W0, 0.3 + L1)
        fx, fy = (W0 + W1) / 2, 0.0
    else:
        zone = (W0, L0, max(W1 - W0, 0.06), L1 - L0)
        fx, fy = (W0 + W1) / 2, (L0 + L1) / 2
    ax.add_patch(Rectangle(zone[:2], zone[2], zone[3], facecolor=ZONE, edgecolor=OK, lw=1.2, ls='--', zorder=1))
    _foot(ax, 0, 0, _back_angle(stance))
    _foot(ax, fx, fy, 0, color=FOOT, filled=False, lw=1.5)
    if measured is not None:
        mx = measured.get('width_fl', fx)
        my = measured.get('length_fl', fy) if line != 'across' else 0.0
        inside = (W0 <= mx <= W1) and (line == 'across' or L0 <= my <= L1)
        _foot(ax, mx, my, 0, color=OK if inside else BAD, filled=True, z=4)
    ax.set_xlim(-1.2, 3.4)
    ax.set_ylim(-2.3, 6.0)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title or NAMES.get(stance, stance), loc='left', fontsize=sizes[0], color=INK)
    rng = []
    if line != 'across' and 'length_fl' in spec:
        rng.append(f'length {L0:g}-{L1:g} fl')
    if 'width_fl' in spec:
        rng.append(f'width {W0:g}-{W1:g} fl')
    if 'knee_deg' in spec:
        k0, k1 = spec['knee_deg']
        rng.append(f'knee {k0:g}-{k1:g}\u00b0' if k1 < 180 else 'knees straight')
    ax.text(-1.15, -0.65, '\n'.join(rng), va='top', ha='left', fontsize=sizes[1], color=MUTED)


def sheet(out, stances=None, figsize=(16, 6.2)):
    """Reference sheet of the main stances (one panel each)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = (stances or SC.load_stances())['stances']
    fig, axes = plt.subplots(1, len(SHEET), figsize=figsize)
    for ax, k in zip(axes, SHEET):
        draw_stance(ax, k, st[k], title=NAMES[k].split(' (')[0] + '\n(' + NAMES[k].split(' (')[1])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.12)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def cards(result_json, out, stances=None, max_cards=4, figsize=None):
    """Expected vs measured, one panel per stance deduction (S01/S02) in a scored performance."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = (stances or SC.load_stances())['stances']
    res = json.load(open(result_json)) if isinstance(result_json, str) else result_json
    ds = [d for d in res['deductions'] if d['rule_id'] in ('S01', 'S02')][:max_cards]
    if not ds:
        return None
    fig, axes = plt.subplots(1, len(ds), figsize=figsize or (4.0 * len(ds), 6.4))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        stance = d.get('expected_stance') or d['note'].split()[0]
        if stance not in st:
            stance = next((k for k in st if k in d.get('name', '') + d.get('note', '')), stance)
        meas = {k: v for k, v in (d.get('measured') or {}).items() if isinstance(v, (int, float))}
        mv = '/'.join(map(str, d['moves']))
        draw_stance(ax, stance, st.get(stance, {}), measured=meas,
                    title=f"{d['timestamp']}  move {mv}\n{d['rule_id']} -{d['points']:.1f}  {stance}")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02, wspace=0.12)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == 'sheet':
        print(sheet(sys.argv[2]))
    elif len(sys.argv) >= 4 and sys.argv[1] == 'cards':
        print(cards(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
