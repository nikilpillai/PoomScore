"""Download and trim competition clips listed in a CSV (url,start,end,short_name,...).

    python scripts/get_clips.py scripts/clips.csv videos/competition [cookies.txt]
Rows with placeholder times (HH:MM:SS) are skipped. Needs yt-dlp and ffmpeg. One file per distinct clip: rows that
share url, start and end (both athletes of one match) share one download.
If YouTube answers "Sign in to confirm you're not a bot" (common from Colab), export your YouTube cookies to a
cookies.txt file (any "Get cookies.txt" browser extension) and pass it as the third argument.
"""
import csv
import os
import shutil
import subprocess
import sys


def main(csv_path, out_dir, cookies=None):
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    done = {}
    for r in rows:
        if 'HH' in r['start'] or 'HH' in r['end']:
            print('skip (fill in times):', r['short_name']); continue
        out = os.path.join(out_dir, r['short_name'] + '.mp4')
        key = (r['url'], r['start'], r['end'])
        if os.path.exists(out):
            print('have', out); done.setdefault(key, out); continue
        if key in done:          # the other athlete of the same match: same footage
            shutil.copy(done[key], out); print('copied', out); continue
        raw = os.path.join(out_dir, r['short_name'] + '_raw.mp4')
        cmd = ['yt-dlp', '-q', '-f', 'bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]',
               '--download-sections', f"*{r['start']}-{r['end']}", '-o', raw, r['url']]
        if cookies:
            cmd[1:1] = ['--cookies', cookies]
        subprocess.run(cmd, check=True)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', raw, '-c:v', 'libx264', '-preset', 'veryfast',
                        '-c:a', 'aac', out], check=True)   # keep audio: kihap detection (Demo 3) needs it
        os.remove(raw)
        done[key] = out
        print('saved', out)


if __name__ == '__main__':
    main(*sys.argv[1:4])
