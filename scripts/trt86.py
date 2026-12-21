"""Load TensorRT 8.6 and cuDNN 8 from the folder made by get_libs.sh, without touching the libraries of the image."""
import ctypes
import os
import sys

BASE = os.environ.get("FRIGATE_TRT86_BASE", "/trt86")
for lib in ("libcudnn.so.8", "libcudnn_ops_infer.so.8", "libcudnn_cnn_infer.so.8"):
    ctypes.CDLL(f"{BASE}/pylib-cudnn8/nvidia/cudnn/lib/{lib}", mode=ctypes.RTLD_GLOBAL)
sys.path.insert(0, f"{BASE}/pylib")

import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402
from cuda import cudart  # noqa: E402


def ck(r):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return r[1] if isinstance(r, tuple) and len(r) > 1 else None


class Engine:
    """One input, one output, batch size 1."""

    def __init__(self, path: str):
        self._log = trt.Logger(trt.Logger.WARNING)
        self._rt = trt.Runtime(self._log)
        self.engine = self._rt.deserialize_cuda_engine(open(path, "rb").read())
        if self.engine is None:
            raise RuntimeError("engine could not be loaded (other GPU, driver or TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        if self.engine.num_io_tensors != 2:
            raise RuntimeError("the engine must have exactly one input and one output")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inp = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        out = [n for n in names if n != inp][0]
        self.shape = tuple(self.engine.get_tensor_shape(inp))
        if any(self.engine.get_tensor_dtype(n) != trt.float32 for n in names):
            raise RuntimeError("input and output must be float32")
        self.out = np.empty(tuple(self.engine.get_tensor_shape(out)), np.float32)
        self.din = ck(cudart.cudaMalloc(int(np.prod(self.shape)) * 4))
        self.dout = ck(cudart.cudaMalloc(self.out.nbytes))
        self.stream = ck(cudart.cudaStreamCreate())
        self.ctx.set_tensor_address(inp, int(self.din))
        self.ctx.set_tensor_address(out, int(self.dout))

    def run(self, x):
        # The copy below uses the size of x, so a wrong one would write past the end of the buffer
        if x.dtype != np.float32 or x.shape != self.shape or not x.flags.c_contiguous:
            raise ValueError(f"need float32 {self.shape}, got {x.dtype} {x.shape}")
        kind = cudart.cudaMemcpyKind
        ck(cudart.cudaMemcpyAsync(self.din, x.ctypes.data, x.nbytes, kind.cudaMemcpyHostToDevice, self.stream))
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("execute_async_v3 failed")
        ck(cudart.cudaMemcpyAsync(self.out.ctypes.data, self.dout, self.out.nbytes,
                                  kind.cudaMemcpyDeviceToHost, self.stream))
        ck(cudart.cudaStreamSynchronize(self.stream))
        return self.out
