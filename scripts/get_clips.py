"""Download and trim competition clips listed in a CSV (url,start,end,short_name,...).

    python scripts/get_clips.py scripts/clips.csv videos/competition
Rows with placeholder times (HH:MM:SS) are skipped. Needs yt-dlp and ffmpeg.
"""
import csv
import os
import subprocess
import sys


def main(csv_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if 'HH' in r['start'] or 'HH' in r['end']:
            print('skip (fill in times):', r['short_name']); continue
        out = os.path.join(out_dir, r['short_name'] + '.mp4')
        if os.path.exists(out):
            print('have', out); continue
        raw = os.path.join(out_dir, r['short_name'] + '_raw.mp4')
        subprocess.run(['yt-dlp', '-q', '-f', 'bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]',
                        '--download-sections', f"*{r['start']}-{r['end']}", '-o', raw, r['url']], check=True)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', raw, '-c:v', 'libx264', '-preset', 'veryfast',
                        '-c:a', 'aac', out], check=True)   # keep audio: kihap detection (Demo 3) needs it
        os.remove(raw)
        print('saved', out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
