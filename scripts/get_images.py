"""Download public COCO val2017 images, check their checksums and pack them as square letterboxed RGB (needs numpy and cv2)."""
import argparse
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--list", default="data/coco-val2017-test.sha256")
p.add_argument("--dir", default="work/jpg")
p.add_argument("--out", default="work/images.npy")
p.add_argument("--size", type=int, default=320)
a = p.parse_args()
images = [line.split() for line in Path(a.list).read_text().splitlines()]
folder = Path(a.dir)
folder.mkdir(parents=True, exist_ok=True)


def fetch(image) -> None:
    checksum, name = image
    f = folder / name
    # The server only offers plain HTTP for these files, so every file is checked before use
    data = f.read_bytes() if f.exists() else urllib.request.urlopen(
        f"http://images.cocodataset.org/val2017/{name}", timeout=60).read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise SystemExit(f"wrong checksum: {name}")
    if not f.exists():
        f.write_bytes(data)


with ThreadPoolExecutor(8) as ex:
    list(ex.map(fetch, images))
out = np.full((len(images), a.size, a.size, 3), 114, np.uint8)
for n, (_, name) in enumerate(images):
    img = cv2.cvtColor(cv2.imread(str(folder / name)), cv2.COLOR_BGR2RGB)
    r = a.size / max(img.shape[:2])
    h, w = round(img.shape[0] * r), round(img.shape[1] * r)
    y, x = (a.size - h) // 2, (a.size - w) // 2
    out[n, y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
np.save(a.out, out)
print(f"{len(images)} images -> {a.out} {out.shape}")
