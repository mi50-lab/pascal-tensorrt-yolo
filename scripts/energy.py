"""Measure the power of the card while one path works, at full speed or at a fixed number of images per second.

The value comes from nvidia-smi and covers the whole card, including other programs on it, but not the CPU.
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np

if len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()) != 1:
    sys.exit("make exactly one card visible, for example with --gpus device=0")
p = argparse.ArgumentParser()
p.add_argument("path", choices=["ort", "trt", "idle"])
p.add_argument("model", nargs="?")
p.add_argument("--images", default="work/images.npy")
p.add_argument("--rate", type=float, default=0, help="images per second, 0 = as fast as possible")
p.add_argument("--seconds", type=float, default=20)
p.add_argument("--frigate", default="/opt/frigate")
a = p.parse_args()

if a.path == "ort":
    sys.path.insert(0, a.frigate)
    from frigate.detectors.detection_runners import get_optimized_runner

    runner = get_optimized_runner(a.model, "AUTO", model_type="yolo-generic")
    name = runner.get_input_names()[0]

    def run(t):
        runner.run({name: t})
elif a.path == "trt":
    from trt86 import Engine

    run = Engine(a.model).run
x = np.ascontiguousarray(np.load(a.images)[:50].transpose(0, 3, 1, 2).astype(np.float32) / 255)


def work(seconds: float):
    n, start = 0, time.perf_counter()
    while (now := time.perf_counter() - start) < seconds:
        if a.path == "idle":
            time.sleep(0.1)
            continue
        if a.rate and n / a.rate > now:
            time.sleep(n / a.rate - now)
            continue
        run(x[n % len(x):n % len(x) + 1])
        n += 1
    return n, time.perf_counter() - start


work(5)  # let clock and power settle
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                       stdout=subprocess.PIPE, text=True)
n, seconds = work(a.seconds)
smi.terminate()
watts = [float(v) for v in smi.communicate()[0].split()]
r = {"path": a.path, "rate": a.rate or "full", "images_per_s": round(n / seconds, 1),
     "watts": round(float(np.mean(watts)), 1), "samples": len(watts)}
if n:
    r["joule_per_image"] = round(float(np.mean(watts)) * seconds / n, 3)
print(json.dumps(r))
