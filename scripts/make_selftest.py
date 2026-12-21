"""Write the self-test for the patch: one image and what ONNX Runtime detects in it. Needs a bench.py run of the "ort" path."""
import argparse
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("detections", help=".npy from bench.py ort")
p.add_argument("--images", default="work/images.npy")
p.add_argument("--dir", default="/trt86/selftest")
a = p.parse_args()
det = np.load(a.detections)


def clear(d):
    """At least two detections, none close to the 0.4 limit of the check, no near-equal scores (their order may swap)."""
    s = d[d[:, 1] >= 0.4][:, 1]
    return len(s) >= 2 and not ((d[:, 1] > 0.3) & (d[:, 1] < 0.6)).any() and np.abs(np.diff(s)).min() > 0.02


good = [i for i, d in enumerate(det) if clear(d)]
if not good:
    raise SystemExit("no suitable image found, nothing written: your model sees too little in these images, see docs/SETUP.md")
Path(a.dir).mkdir(parents=True, exist_ok=True)
np.save(f"{a.dir}/image.npy", np.load(a.images)[good[0]:good[0] + 1])
np.save(f"{a.dir}/expected.npy", det[good[0]])
print(f"image {good[0]}: {int((det[good[0]][:, 1] >= 0.4).sum())} detections -> {a.dir}")
