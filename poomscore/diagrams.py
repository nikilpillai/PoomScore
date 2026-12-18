"""Stance diagrams (Task 8): what each WT stance should look like, and what PoomScore measured.

Drawn as a stick figure seen from the SIDE (or from the FRONT for the stances whose feet are side by side),
because that is how people picture a stance. Everything is in the athlete's own foot lengths (fl):
  * a row of foot outlines under the floor shows the stance length in feet ("about 4 of your own feet");
  * the shaded strip on the floor is where the front foot must land for the stance to be correct
    (its length range, from config/stances.yaml);
  * the arc at the bent knee shows the knee angle (180 deg = a straight leg).
In a deduction card the figure is posed with the MEASURED length and knee angle; whatever is out of range is red.

    python -m poomscore.diagrams sheet docs/figures/stance_reference.png        # all six main stances
    python -m poomscore.diagrams one ap_gubi docs/figures/stance_ap_gubi.png     # one stance, no text
    python -m poomscore.diagrams cards results/worlds/<clip>.json results/worlds/<clip>_stances.png
"""
import json
import math
import sys

import numpy as np

from . import score as SC

NAMES = {'ap_seogi': ('Walking stance', 'ap seogi'), 'ap_gubi': ('Front stance', 'ap kubi'),
         'dwit_gubi': ('Back stance', 'dwit kubi'), 'beom_seogi': ('Tiger stance', 'beom seogi'),
         'juchum_seogi': ('Horse-riding stance', 'juchum seogi'), 'naranhi': ('Ready stance', 'naranhi seogi'),
         'moa_seogi': ('Feet together', 'moa seogi'), 'oen_seogi': ('Left/right stance', 'oen seogi'),
         'kkoa_seogi': ('Cross stance', 'kkoa seogi')}
SHEET = ['ap_seogi', 'ap_gubi', 'dwit_gubi', 'beom_seogi', 'juchum_seogi', 'naranhi']

INK, BACK, MUTED = '#11151C', '#8A8F99', '#5B6270'
ACCENT, ZONE, BAD, BAD_ZONE, RULER = '#1F5FAE', '#B9D1F1', '#C0392B', '#F6D5D1', '#E4DFD3'
YTOP = 7.4
YBOT = -1.75
SEG = 1.75          # thigh = shin, in foot lengths (adult proportions: foot ~15% of height, shin ~25%)
ANKLE_H = 0.28
TORSO, HEAD_R = 2.25, 0.46

# The typical pose drawn for each stance: length (fl), knee angles (front, back) in degrees, and which knee
# the stance's knee range is about ('front' or 'back'). Front-view stances use width instead of length.
POSE = {'ap_seogi': dict(L=2.0, kf=170, kb=178, knee='front'),
        'ap_gubi': dict(L=4.0, kf=115, kb=178, knee='front'),
        'dwit_gubi': dict(L=2.1, kf=158, kb=125, knee='back'),
        'beom_seogi': dict(L=1.2, kf=135, kb=125, knee='back', tiptoe=True),
        'juchum_seogi': dict(W=2.3, k=120, front=True),
        'naranhi': dict(W=0.9, k=178, front=True),
        'moa_seogi': dict(W=0.2, k=178, front=True),
        'oen_seogi': dict(L=1.1, kf=175, kb=175, knee='front'),
        'kkoa_seogi': dict(L=0.4, kf=125, kb=125, knee='front')}


def _font():
    """Use IBM Plex Sans if it is installed (it matches the presentation); otherwise matplotlib's default."""
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import glob
    import os
    for f in glob.glob(os.path.expanduser('~/.fonts/*.ttf')) + glob.glob('/usr/share/fonts/**/*Plex*.ttf', recursive=True):
        try:
            fm.fontManager.addfont(f)
        except Exception:
            pass
    if any(f.name == 'IBM Plex Sans' for f in fm.fontManager.ttflist):
        plt.rcParams['font.family'] = 'IBM Plex Sans'


def _knee_point(hip, ank, forward=1.0):
    """Knee for a leg of two SEG-long bones from hip to ankle; it bends toward the facing direction."""
    hip, ank = np.asarray(hip, float), np.asarray(ank, float)
    v = ank - hip
    d = min(np.linalg.norm(v), 2 * SEG - 1e-6)
    u = v / np.linalg.norm(v)
    mid = hip + u * d / 2
    h = math.sqrt(max(SEG ** 2 - (d / 2) ** 2, 0.0))
    n = np.array([-u[1], u[0]])
    a, b = mid + h * n, mid - h * n
    return a if (a[0] - b[0]) * forward >= 0 else b


def _hip_point(ab, af, db, df):
    """Hip where the back leg reaches db and the front leg df (upper intersection of two circles)."""
    ab, af = np.asarray(ab, float), np.asarray(af, float)
    L = np.linalg.norm(af - ab)
    db, df = min(db, 2 * SEG), min(df, 2 * SEG)
    if L >= db + df:                          # legs cannot reach: straighten both, hip on the line
        return ab + (af - ab) * db / (db + df) + np.array([0, 0.01])
    if L <= abs(db - df):                     # feet nearly together: hip above the nearer foot
        return (ab if db < df else af) + np.array([0, min(db, df)])
    a = (db ** 2 - df ** 2 + L ** 2) / (2 * L)
    h = math.sqrt(max(db ** 2 - a ** 2, 0.0))
    u = (af - ab) / L
    p = ab + a * u
    return p + h * np.array([-u[1], u[0]]) if u[0] >= 0 else p - h * np.array([-u[1], u[0]])


def _reach(k_deg):
    return 2 * SEG * math.sin(math.radians(min(k_deg, 179.5)) / 2)


def _shoe(ax, heel_x, color, tilt=0.0, lw=0, z=3, length=1.0, alpha=1.0):
    """A side-view foot: heel at heel_x on the floor, toes forward; tilt lifts the heel (tiger stance)."""
    from matplotlib.patches import Polygon
    pts = np.array([[0, 0], [length, 0], [length, 0.16], [0.55 * length, 0.3], [0.12, 0.42], [0, 0.3]])
    if tilt:
        t = math.radians(tilt)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        pts = (pts - [length, 0]) @ R.T + [length, 0]
    ax.add_patch(Polygon(pts + [heel_x, 0], closed=True, fc=color, ec=color, lw=lw, zorder=z, alpha=alpha))


def _ruler(ax, x0, x1, y=-0.62, label=None, color=RULER, text_color=MUTED, fs=15):
    """Foot outlines laid heel to toe between x0 and x1, under the floor."""
    from matplotlib.patches import FancyBboxPatch
    x = x0
    while x < x1 - 0.05:
        w = min(1.0, x1 - x)
        ax.add_patch(FancyBboxPatch((x + 0.04, y - 0.16), max(w - 0.08, 0.02), 0.32,
                                    boxstyle='round,pad=0,rounding_size=0.14', fc=color, ec='none', zorder=2))
        x += 1.0
    ax.plot([x0, x0], [y - 0.3, 0.0], color=MUTED, lw=1, ls=':', zorder=1)
    ax.plot([x1, x1], [y - 0.3, 0.0], color=MUTED, lw=1, ls=':', zorder=1)
    if label:
        ax.text((x0 + x1) / 2, y - 0.42, label, ha='center', va='top', fontsize=fs, color=text_color)


def _knee_arc(ax, hip, knee, ank, color, label=True, fs=15, r=0.55):
    from matplotlib.patches import Arc
    a1 = math.degrees(math.atan2(*(np.asarray(hip) - knee)[::-1]))
    a2 = math.degrees(math.atan2(*(np.asarray(ank) - knee)[::-1]))
    lo, hi = sorted([a1, a2])
    if hi - lo > 180:
        lo, hi = hi, lo + 360
    ang = (hi - lo) % 360
    ax.add_patch(Arc(knee, 2 * r, 2 * r, theta1=lo, theta2=hi, color=color, lw=2.6, zorder=6))
    if label:
        mid = math.radians((lo + hi) / 2)
        p = np.asarray(knee) - 1.15 * r * np.array([math.cos(mid), math.sin(mid)])
        p = np.asarray(knee) + np.array([0.75, 0.05]) if p[0] < knee[0] else p + [0.15, 0]
        ax.text(p[0], p[1], f'{ang:.0f}°', fontsize=fs, color=color, fontweight='bold',
                ha='left', va='center', zorder=7)
    return ang


def _upper_body(ax, hip, lw):
    sh = hip + np.array([0.05, TORSO])
    ax.plot(*zip(hip, sh), color=INK, lw=lw, solid_capstyle='round', zorder=5)
    ax.add_patch(__import__('matplotlib.patches', fromlist=['Circle']).Circle(
        sh + [0.05, 0.38 + HEAD_R], HEAD_R, fc='white', ec=INK, lw=lw * 0.8, zorder=5))
    el = sh + np.array([1.0, -0.12])          # a middle punch: arm straight out in front
    fist = el + np.array([1.0, -0.08])
    ax.plot(*zip(sh, el, fist), color=INK, lw=lw * 0.85, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    return sh


def draw_side(ax, stance, spec=None, length=None, knee=None, fs=15, show_zone=True, ruler=True,
              show_knee=True, ok=None):
    """One stance seen from the side, facing right. length/knee override the typical pose (a measurement)."""
    spec = spec or {}
    P = POSE.get(stance, POSE['ap_seogi'])
    if P.get('front'):
        return draw_front(ax, stance, spec, width=length, knee=knee, fs=fs, show_zone=show_zone,
                          ruler=ruler, show_knee=show_knee, ok=ok)
    L = P['L'] if length is None else float(length)
    kf, kb = P['kf'], P['kb']
    if knee is not None:
        if P['knee'] == 'front':
            kf = float(knee)
        else:
            kb = float(knee)
    lw = 7
    ok = ok or {}
    len_ok, knee_ok = ok.get('length', True), ok.get('knee', True)
    ab = np.array([0.22, ANKLE_H])                     # back ankle; back heel at x = 0
    af = ab + np.array([L, 0.0])
    tiptoe = P.get('tiptoe')
    if tiptoe:
        af = af + np.array([0.15, 0.32])
    hip = _hip_point(ab, af, _reach(kb), _reach(kf))
    knee_b, knee_f = _knee_point(hip, ab), _knee_point(hip, af)
    # floor, allowed zone, ruler
    ax.plot([-0.9, 6.3], [0, 0], color=MUTED, lw=1.5, zorder=1)
    if show_zone and 'length_fl' in spec:
        L0, L1 = spec['length_fl']
        ax.add_patch(__import__('matplotlib.patches', fromlist=['Rectangle']).Rectangle(
            (ab[0] + L0, -0.2), L1 - L0, 0.2, fc=ZONE, ec=ACCENT, lw=1.5, zorder=1))
    if ruler:
        lab = f'{L:.1f} foot lengths' if length is not None else f'about {L:g} foot lengths'
        _ruler(ax, ab[0], af[0] - (0.15 if tiptoe else 0), label=lab, fs=fs,
               color=RULER if len_ok else BAD_ZONE, text_color=MUTED if len_ok else BAD)
    # back leg (lighter, behind), feet, front leg
    back_turned = stance == 'dwit_gubi'
    _shoe(ax, ab[0] - 0.22, BACK, length=0.45 if back_turned else 1.0, z=2)
    ax.plot(*zip(hip, knee_b, ab), color=BACK, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=3)
    foot_col = INK if len_ok else BAD
    _shoe(ax, af[0] - 0.22 - (0.1 if tiptoe else 0), foot_col, tilt=-30 if tiptoe else 0, z=4)
    ax.plot(*zip(hip, knee_f, af), color=INK, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    _upper_body(ax, hip, lw)
    ang = None
    if show_knee:
        bent = (hip, knee_f, af) if P['knee'] == 'front' else (hip, knee_b, ab)
        ang = _knee_arc(ax, *bent, color=ACCENT if knee_ok else BAD, fs=fs)
    ax.set_xlim(-0.9, 6.3)
    ax.set_ylim(YBOT, YTOP)
    ax.set_aspect('equal')
    ax.axis('off')
    return ang


def draw_front(ax, stance, spec=None, width=None, knee=None, fs=15, show_zone=True, ruler=True,
               show_knee=True, ok=None):
    """A stance whose feet are side by side, seen from the front: the gap between the feet is what counts."""
    from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
    spec = spec or {}
    P = POSE.get(stance, POSE['naranhi'])
    W = P['W'] if width is None else float(width)
    k = P['k'] if knee is None else float(knee)
    ok = ok or {}
    w_ok = ok.get('length', True)
    lw = 7
    cx = 2.7
    al, ar = np.array([cx - W / 2, ANKLE_H]), np.array([cx + W / 2, ANKLE_H])
    hip_y = ANKLE_H + (0.82 if k < 170 else 1.0) * math.sqrt(max(_reach(k) ** 2 - (max(W / 2 - 0.45, 0)) ** 2, 0.5))
    hl, hr = np.array([cx - 0.45, hip_y]), np.array([cx + 0.45, hip_y])
    out = 0.15 + (180 - k) / 110          # bent knees are pushed outward over the toes
    kl = (hl + al) / 2 + np.array([-out, 0]); kr = (hr + ar) / 2 + np.array([out, 0])
    ax.plot([-0.9, 6.3], [0, 0], color=MUTED, lw=1.5, zorder=1)
    rng = spec.get('width_fl') if spec.get('line') == 'across' else spec.get('length_fl')
    if show_zone and rng:
        g0, g1 = rng
        for s in (-1, 1):
            x0 = cx + s * g0 / 2
            ax.add_patch(Rectangle((min(x0, cx + s * g1 / 2), -0.12), abs(g1 - g0) / 2, 0.12,
                                   fc=ZONE if w_ok else BAD_ZONE, ec='none', zorder=1))
    for a in (al, ar):
        ax.add_patch(FancyBboxPatch((a[0] - 0.2, 0), 0.4, 0.3, boxstyle='round,pad=0,rounding_size=0.12',
                                    fc=INK if w_ok else BAD, ec='none', zorder=4))
    for h, kk, a in ((hl, kl, al), (hr, kr, ar)):
        ax.plot(*zip(h, kk, a), color=INK, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    ax.plot(*zip(hl, hr), color=INK, lw=lw, solid_capstyle='round', zorder=5)
    neck = np.array([cx, hip_y + TORSO])
    ax.plot([cx, cx], [hip_y, neck[1]], color=INK, lw=lw, solid_capstyle='round', zorder=5)
    ax.add_patch(Circle(neck + [0, 0.38 + HEAD_R], HEAD_R, fc='white', ec=INK, lw=lw * 0.8, zorder=5))
    for s in (-1, 1):
        sh = neck + np.array([s * 0.65, -0.1])
        ax.plot(*zip(neck + [0, -0.1], sh, sh + [s * 0.15, -1.05], sh + [s * -0.35, -1.7]), color=INK,
                lw=lw * 0.85, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    if ruler:
        lab = f'{W:.1f} foot lengths apart' if width is not None else f'about {W:g} foot lengths apart'
        _ruler(ax, al[0], ar[0], label=lab, fs=fs, color=RULER if w_ok else BAD_ZONE,
               text_color=MUTED if w_ok else BAD)
    if show_knee and k < 170:
        ax.text(kr[0] + 0.45, kr[1], 'knees\nbent', fontsize=fs, color=ACCENT, fontweight='bold', va='center')
    ax.set_xlim(-0.9, 6.3)
    ax.set_ylim(YBOT, YTOP)
    ax.set_aspect('equal')
    ax.axis('off')
    return None


def one(stance, out, stances=None, fs=17, px=(560, 680)):
    """One stance figure with no title (the slide or page adds the words)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _font()
    st = (stances or SC.load_stances())['stances']
    fig = plt.figure(figsize=(px[0] / 100, px[1] / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    draw_side(ax, stance, st.get(stance, {}), fs=fs)
    fig.savefig(out, dpi=200, transparent=True)
    plt.close(fig)
    return out


def _range_text(stance, spec):
    P = POSE.get(stance, {})
    rows = []
    if P.get('front'):
        r = spec.get('width_fl') if spec.get('line') == 'across' else spec.get('length_fl')
        if r:
            rows.append(f'feet {r[0]:g}–{r[1]:g} foot lengths apart')
    elif 'length_fl' in spec:
        rows.append(f'length {spec["length_fl"][0]:g}–{spec["length_fl"][1]:g} foot lengths')
    if 'knee_deg' in spec:
        k0, k1 = spec['knee_deg']
        which = 'back knee' if P.get('knee') == 'back' else ('knees' if P.get('front') else 'front knee')
        rows.append(f'{which} {k0:g}–{min(k1, 180):g}°' if k1 < 175 else 'legs straight')
    return rows


def sheet(out, stances=None, figsize=(16, 9.4)):
    """Reference sheet of the six main stances, two rows of three, each with its name and allowed ranges."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _font()
    st = (stances or SC.load_stances())['stances']
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    for ax, k in zip(axes.ravel(), SHEET):
        draw_side(ax, k, st[k], fs=14)
        en, ko = NAMES[k]
        ax.set_title(f'{en}  ({ko})', loc='left', fontsize=18, color=INK, fontweight='bold')
        ax.set_ylim(YBOT, 9.0)
        ax.text(-0.85, 8.95, '\n'.join(_range_text(k, st[k])), fontsize=14, color=MUTED, va='top')
    fig.text(0.01, 0.005, 'Side view, facing right (ready and horse-riding stances: front view). Grey row = the stance '
             'length in the athlete\'s own feet. Blue strip = where the front foot must land.',
             fontsize=12, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.04, wspace=0.05, hspace=0.18)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _card_values(d, st):
    stance = d.get('expected_stance') or d['note'].split()[0]
    if stance not in st:
        stance = next((k for k in st if k in d.get('name', '') + d.get('note', '')), stance)
    spec = dict(st.get(stance, {}))
    for k, v in (d.get('expected') or {}).items():      # the ranges actually applied (may be learned ones)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            spec[k] = list(v)
    meas = {k: v for k, v in (d.get('measured') or {}).items() if isinstance(v, (int, float))}
    return stance, spec, meas


def cards(result_json, out, stances=None, max_cards=4, figsize=None, ncols=None):
    """Expected vs measured, one panel per stance deduction (S01/S02) in a scored performance."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _font()
    st = (stances or SC.load_stances())['stances']
    res = json.load(open(result_json)) if isinstance(result_json, str) else result_json
    ds = [d for d in res['deductions'] if d['rule_id'] in ('S01', 'S02')][:max_cards]
    if not ds:
        return None
    ncols = ncols or len(ds)
    nrows = int(math.ceil(len(ds) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (4.2 * ncols, 5.6 * nrows), squeeze=False)
    for ax in axes.ravel()[len(ds):]:
        ax.axis('off')
    for ax, d in zip(axes.ravel(), ds):
        stance, spec, meas = _card_values(d, st)
        P = POSE.get(stance, {})
        lkey = ('width_fl' if spec.get('line') == 'across' else 'length_fl')
        length = meas.get(lkey)
        knee = meas.get('knee_deg')
        r = spec.get(lkey)
        kr = spec.get('knee_deg')
        ok = {'length': length is None or r is None or r[0] <= length <= r[1],
              'knee': knee is None or kr is None or kr[0] <= knee <= kr[1]}
        draw_side(ax, stance, spec, length=length, knee=knee, fs=13, ok=ok)
        mv = '/'.join(map(str, d['moves']))
        en = NAMES.get(stance, (stance, ''))[0]
        ax.set_title(f"{d['timestamp']} · move {mv} · {d['rule_id']} −{d['points']:.1f}\n{en}",
                     loc='left', fontsize=14, color=INK, fontweight='bold')
        lines = []
        if length is not None and r:
            lines.append((f'length {length:.2f} fl (needs {r[0]:.1f}–{r[1]:.1f})', ok['length']))
        if knee is not None and kr:
            k0, k1 = kr[0], min(kr[1], 180)
            nd = 1 if (not ok['knee'] and round(k0) <= round(knee) <= round(k1)) else 0
            lines.append((f'knee {knee:.{nd}f}° (needs {k0:.{nd}f}–{k1:.{nd}f}°)', ok['knee']))
        if d['rule_id'] == 'S02' and d.get('measured', {}).get('looks_like'):
            ll = NAMES.get(d['measured']['looks_like'], (d['measured']['looks_like'],))[0].lower()
            lines.append((f'looks more like a {ll}', False))
        for i, (t, good) in enumerate(lines):
            ax.set_ylim(YBOT, 9.0)
            ax.text(-0.85, 8.95 - 0.6 * i, t, fontsize=12, color=MUTED if good else BAD, va='top',
                    fontweight='normal' if good else 'bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88 if nrows == 1 else 0.93, bottom=0.02,
                        wspace=0.06, hspace=0.25)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == 'sheet':
        print(sheet(a[1]))
    elif len(a) >= 3 and a[0] == 'one':
        print(one(a[1], a[2]))
    elif len(a) >= 3 and a[0] == 'cards':
        print(cards(a[1], a[2]))
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
