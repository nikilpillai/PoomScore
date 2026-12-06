"""Demo video for one scored Worlds clip: the broadcast with the athlete's skeleton, running Accuracy and a banner
at each deduction. Run after poomscore.worlds has scored the clip.

    python scripts/worlds_demo_video.py worlds26_d4c2_liu_f2
    (optional: --clips scripts/clips.csv --videos videos/competition --keypoints keypoints/competition
               --results results/worlds)
Writes results/worlds/demo_<short_name>.mp4. Needs ffmpeg.
"""
import argparse, json, os, subprocess, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poomscore import report as RP

ap = argparse.ArgumentParser()
ap.add_argument('short_name')
ap.add_argument('--clips', default='scripts/clips.csv')
ap.add_argument('--videos', default='videos/competition')
ap.add_argument('--keypoints', default='keypoints/competition')
ap.add_argument('--results', default='results/worlds')
a = ap.parse_args()
c = pd.read_csv(a.clips)
c = c[c.short_name == a.short_name].iloc[0]
s, e = float(c.perf_start), float(c.perf_end)
src = os.path.join(a.videos, f'{a.short_name}.mp4')
cut = os.path.join(a.results, f'{a.short_name}_perf.mp4')
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-ss', str(s), '-to', str(e), '-i', src, '-c:v', 'libx264',
                '-preset', 'veryfast', '-crf', '20', '-an', cut], check=True)
kp = os.path.join(a.keypoints, 'trimmed', f'{a.short_name}__rtmpose_halpe26.npz')
res = json.load(open(os.path.join(a.results, f'{a.short_name}.json')))
title = f"2026 Worlds, {c.division}, {c['round'].split(' form')[0]}, {c.form.replace('_', ' ').title()} | {c.athlete}"
out = RP.demo_video(kp, None, res, os.path.join(a.results, f'demo_{a.short_name}.mp4'), front_video=cut, title=title)
os.remove(cut)
print(out)
