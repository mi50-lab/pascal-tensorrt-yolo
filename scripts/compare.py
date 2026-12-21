"""Compare the detections of two bench.py runs, image by image."""
import argparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("reference")
p.add_argument("other")
p.add_argument("--score", type=float, default=0.4)
a = p.parse_args()
R, O = np.load(a.reference), np.load(a.other)
if R.shape != O.shape or not len(R) or not (np.isfinite(R).all() and np.isfinite(O).all()):
    raise SystemExit(f"these runs do not belong together: {R.shape} and {O.shape}")


def iou(a, b):
    h = min(a[4], b[4]) - max(a[2], b[2])
    w = min(a[5], b[5]) - max(a[3], b[3])
    i = max(0, h) * max(0, w)
    u = (a[4] - a[2]) * (a[5] - a[3]) + (b[4] - b[2]) * (b[5] - b[3]) - i
    return i / u if u > 0 else 0


same = missing = extra = total = 0
ds, box = [], []
for r, o in zip(R, O):
    r, o = r[r[:, 1] >= a.score], o[o[:, 1] >= a.score]
    used, m = set(), 0
    for d in r:
        c = [(iou(d, e), j) for j, e in enumerate(o) if j not in used and int(e[0]) == int(d[0])]
        best = max(c, default=(0, -1))
        if best[0] >= 0.5:
            used.add(best[1])
            ds.append(abs(d[1] - o[best[1]][1]))
            box.append(np.abs(d[2:] - o[best[1]][2:]).max())
        else:
            m += 1
    x = len(o) - len(used)
    total, missing, extra, same = total + len(r), missing + m, extra + x, same + (m == 0 and x == 0)
print(f"same detections in {same}/{len(R)} images; {total} detections, {missing} missing, {extra} extra")
print(f"largest difference: score {max(ds, default=0):.2g}, box edge {max(box, default=0):.2g} (of the image size)")
