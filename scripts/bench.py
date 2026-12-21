"""Time one path (ONNX Runtime as Frigate runs it, or a TensorRT engine) and save its detections. Run each path in its own process.

Timed: host to GPU, inference, GPU to host. Not timed: image preparation and post-processing.
"""
import argparse
import json
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("path", choices=["ort", "trt"])
p.add_argument("model", help=".onnx for ort, engine for trt")
p.add_argument("--images", default="work/images.npy")
p.add_argument("--out", required=True, help="prefix for the result files")
p.add_argument("--frigate", default="/opt/frigate")
a = p.parse_args()
sys.path.insert(0, a.frigate)
from frigate.util.model import post_process_yolo  # noqa: E402

images = np.load(a.images)
x = np.ascontiguousarray(images.transpose(0, 3, 1, 2).astype(np.float32) / 255)
size = x.shape[-1]
if a.path == "ort":
    import onnxruntime as ort
    from frigate.detectors.detection_runners import get_optimized_runner

    # The runner Frigate itself uses (CUDA graph capture), not a plain session: plain sessions are about 2 ms slower
    runner = get_optimized_runner(a.model, "AUTO", model_type="yolo-generic")
    name, version = runner.get_input_names()[0], f"ONNX Runtime {ort.__version__}, {type(runner).__name__}"

    def run(t):
        return runner.run({name: t})[0]
else:
    from trt86 import Engine, trt

    e, version = Engine(a.model), f"TensorRT {trt.__version__}"
    run = e.run

for i in range(30):
    run(x[i:i + 1])
ms, det = [], []
for i in range(len(x)):
    t = time.perf_counter()
    o = run(x[i:i + 1])
    ms.append((time.perf_counter() - t) * 1000)
    det.append(np.asarray(post_process_yolo([o.copy()], size, size), np.float32))
np.save(f"{a.out}.npy", np.stack(det))
r = {"path": version, "images": len(ms), "median_ms": round(float(np.median(ms)), 2),
     "p90_ms": round(float(np.percentile(ms, 90)), 2), "mean_ms": round(float(np.mean(ms)), 2)}
json.dump(r, open(f"{a.out}.json", "w"))
print(json.dumps(r))
