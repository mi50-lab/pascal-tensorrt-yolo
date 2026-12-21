"""Run the patched detector through the normal case and every fallback case.

Needs the results of steps 4 to 6 of docs/SETUP.md. Run it in the work container:
    docker exec trt86-build python3 tests/test_fallback.py
Each case runs in its own process. The exit code is 0 only if all cases pass.
"""
import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# case: (path after the start, path at the end, text that must appear in the log)
CASES = {
    "normal": ("trt", "trt", "engine active, self-test passed"),
    "variable not set": ("ort", "ort", ""),
    "wrong engine": ("ort", "ort", "engine sha256 does not match"),
    "changed model": ("ort", "ort", "model sha256 does not match"),
    "engine with FP16 input": ("ort", "ort", "must be float32"),
    "engine with FP16 output": ("ort", "ort", "must be float32"),
    "failed self-test": ("ort", "ort", "self-test: detections differ"),
    "missing libraries": ("ort", "ort", "libcudnn.so.8: cannot open shared object file"),
    "error in the middle": ("trt", "ort", "inference failed, switching to ONNX Runtime"),
}
p = argparse.ArgumentParser()
p.add_argument("--model", default="work/model.onnx")
p.add_argument("--engine", default="/trt86/model.engine")
p.add_argument("--detector", default="work/onnx.py", help="the patched onnx.py")
p.add_argument("--images", default="work/images.npy")
p.add_argument("--reference", default="work/ort.npy", help='from "bench.py ort"')
p.add_argument("--base", default="/trt86")
p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
p.add_argument("--make-fp16-engine", nargs=2, help=argparse.SUPPRESS)
a = p.parse_args()


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tiny_fp16_engine(where, path, shape) -> None:
    """An engine that only copies its input. Either the input or the output is FP16, the other one FP32."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from trt86 import trt

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    kinds = (trt.float16, trt.float32) if where == "input" else (trt.float32, trt.float16)
    layer = net.add_cast(net.add_input("images", kinds[0], shape), kinds[1])
    out = layer.get_output(0)
    out.name = "output"
    out.dtype = kinds[1]  # without this, TensorRT quietly turns the output back into FP32
    net.mark_output(out)
    Path(path).write_bytes(bytes(builder.build_serialized_network(net, builder.create_builder_config())))


def run_case(case: str) -> None:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    images, reference = np.load(a.images), np.load(a.reference)
    size = images.shape[1]
    tmp = Path(tempfile.mkdtemp())
    engine, base = a.engine, a.base
    if case.startswith("engine with FP16"):
        engine = tmp / "fp16.engine"
        # In its own process, so that nothing is loaded yet when the detector starts
        subprocess.run([sys.executable, __file__, "--make-fp16-engine", case.split()[-1], str(engine), "--images", a.images], check=True)
    if case == "missing libraries":
        base = tmp
    if case == "failed self-test":
        base = tmp
        for d in ("pylib", "pylib-cudnn8"):
            os.symlink(f"{a.base}/{d}", tmp / d)
        shutil.copytree(f"{a.base}/selftest", tmp / "selftest")
        expected = np.load(tmp / "selftest/expected.npy")
        expected[0, 2] += 0.1
        np.save(tmp / "selftest/expected.npy", expected)
    os.environ.update(
        FRIGATE_TRT86_BASE=str(base),
        FRIGATE_TRT86_ENGINE=str(engine),
        FRIGATE_TRT86_SHA256="0" * 64 if case == "wrong engine" else sha(engine),
        FRIGATE_TRT86_ONNX_SHA256="0" * 64 if case == "changed model" else sha(a.model),
    )
    if case == "variable not set":
        del os.environ["FRIGATE_TRT86_ENGINE"]
    sys.path.insert(0, "/opt/frigate")
    spec = importlib.util.spec_from_file_location("patched_onnx", a.detector)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    det = m.ONNXDetector(m.ONNXDetectorConfig(type="onnx", device="AUTO", model={
        "path": a.model, "model_type": "yolo-generic", "width": size, "height": size,
        "input_tensor": "nchw", "input_dtype": "float"}))
    first, same, broken = "trt" if det._trt else "ort", 0, None
    for i in range(len(images)):
        if case == "error in the middle" and i == len(images) // 3:
            det._trt.X, broken = None, i
        out = np.asarray(det.detect_raw(images[i:i + 1].transpose(0, 3, 1, 2).astype(np.float32) / 255))
        got, want = out[out[:, 1] >= 0.4], reference[i][reference[i][:, 1] >= 0.4]
        # Sorted by box, because objects with nearly the same score may swap places
        got, want = (x[np.lexsort(np.round(x[:, [2, 3, 4, 5, 0]], 3).T)] for x in (got, want))
        equal = got.shape == want.shape and np.allclose(got, want, atol=0.01)
        same += equal
        if i == broken and (det._trt is not None or not equal):
            raise SystemExit("the image with the error got no correct result from ONNX Runtime")
    shutil.rmtree(tmp)
    print(f"RESULT {first} {'trt' if det._trt else 'ort'} {same} {len(images)}")


if a.make_fp16_engine:
    n = np.load(a.images, mmap_mode="r").shape[1]
    tiny_fp16_engine(*a.make_fp16_engine, (1, 3, n, n))
    sys.exit()
if a.case:
    run_case(a.case)
    sys.exit()
failed = 0
for case, (first, last, text) in CASES.items():
    r = subprocess.run([sys.executable, *sys.argv, "--case", case], capture_output=True, text=True)
    result = [line.split()[1:] for line in r.stdout.splitlines() if line.startswith("RESULT ")]
    ok = r.returncode == 0 and bool(result) and result[0][:2] == [first, last] and text in r.stdout
    # With other models, single detections close to the limit of 0.4 may differ
    ok = ok and int(result[0][3]) > 0 and int(result[0][2]) >= 0.99 * int(result[0][3])
    failed += not ok
    print(f"{'ok    ' if ok else 'FAILED'} {case}: " + (f"{result[0][0]} -> {result[0][1]}, same detections in {result[0][2]}/{result[0][3]}" if result else "no result"))
    if not ok:
        print((r.stdout + r.stderr)[-1500:])
sys.exit(1 if failed else 0)
