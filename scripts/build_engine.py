"""Build a TensorRT 8.6 engine from an ONNX model. The engine only fits this GPU model, this TensorRT version and this ONNX file."""
import argparse
import hashlib
import sys
import time

import numpy as np
from trt86 import ck, cudart, trt

p = argparse.ArgumentParser()
p.add_argument("onnx")
p.add_argument("engine")
p.add_argument("--fp16", action="store_true", help="no gain on our GTX 1060")
p.add_argument("--int8", metavar="IMAGES.NPY", help="calibration images; loses detections, see docs/WHAT-DID-NOT-WORK.md")
p.add_argument("--workspace-mb", type=int, default=1024)
a = p.parse_args()

log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, log)
onnx = open(a.onnx, "rb").read()
if not parser.parse(onnx):
    sys.exit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
shape = tuple(network.get_input(0).shape)
if network.num_inputs != 1 or network.num_outputs != 1 or len(shape) != 4 or min(shape) < 1 or shape[0] != 1:
    sys.exit(f"need a model with one output and one fixed input 1x3xHxW, got {network.num_inputs} input(s), first {shape}")
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, a.workspace_mb << 20)
if a.fp16:
    config.set_flag(trt.BuilderFlag.FP16)
if a.int8:
    images = np.load(a.int8)
    if images.dtype != np.uint8 or (1, 3, *images.shape[1:3]) != shape:
        sys.exit(f"calibration images {images.shape} do not fit the model input {shape}")

    class Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.i, self.buf = 0, ck(cudart.cudaMalloc(images[0].size * 4))

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.i >= len(images):
                return None
            x = np.ascontiguousarray(images[self.i:self.i + 1].transpose(0, 3, 1, 2).astype(np.float32) / 255)
            ck(cudart.cudaMemcpy(self.buf, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
            self.i += 1
            return [int(self.buf)]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            pass

    calibrator = Calibrator()
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator
t = time.time()
engine = builder.build_serialized_network(network, config)
if engine is None:
    sys.exit("build failed")
engine = bytes(engine)
open(a.engine, "wb").write(engine)
print(f"TensorRT {trt.__version__}, {len(engine) / 1e6:.1f} MB, built in {time.time() - t:.0f} s")
print("FRIGATE_TRT86_ONNX_SHA256:", hashlib.sha256(onnx).hexdigest())
print("FRIGATE_TRT86_SHA256:", hashlib.sha256(engine).hexdigest())
