"""Save one frame of a clip with a pixel grid, for reading mat-corner positions (config/mats/README.md).

    python scripts/mat_frame.py videos/competition/worlds26_d3c1_01.mp4 2.0 frame.png
"""
import sys

import cv2


def main(video, seconds, out):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000)
    ok, img = cap.read()
    if not ok:
        sys.exit(f'could not read a frame at {seconds}s')
    h, w = img.shape[:2]
    for x in range(0, w, 50):
        cv2.line(img, (x, 0), (x, h), (0, 255, 255) if x % 250 == 0 else (90, 90, 90), 1)
        if x % 250 == 0:
            cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for y in range(0, h, 50):
        cv2.line(img, (0, y), (w, y), (0, 255, 255) if y % 250 == 0 else (90, 90, 90), 1)
        if y % 250 == 0:
            cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(out, img)
    print(f'{out}: {w}x{h}, fps {cap.get(cv2.CAP_PROP_FPS):.1f}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
