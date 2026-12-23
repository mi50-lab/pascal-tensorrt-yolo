# What did not work

## FP16 and INT8

**FP16 brings nothing here.** The engine took 12.3 ms instead of 12.0, with the same detections. Building it took 332 instead of 154 seconds. TensorRT itself says the card has fast FP16. We did not look into why it does not help.

**INT8 is twice as fast but misses too much.** It took only 6.2 ms. But of the 1,248 objects that ONNX Runtime found, 384 were missing, and 17 new ones appeared. Only 122 of 300 images had the same detections. We calibrated it with 200 other COCO images and TensorRT's standard method (entropy).

We tried to save INT8 with our own model, also a YOLOv9-c at 320×320, and 125 of our own images: another calibration method, the first and last layers in FP32, and scales that we set ourselves. Either detections were still missing, or almost nothing was left of the speed. The fastest variant without losses took 11.1 ms, compared with 11.9 ms in FP32. That was not worth it to us.

To repeat it, use the container from [the setup](SETUP.md):

```
docker exec trt86-build python3 scripts/build_engine.py work/model.onnx work/fp16.engine --fp16
docker exec trt86-build python3 scripts/get_images.py --list data/coco-val2017-calibration.sha256 --out work/calibration.npy
docker exec trt86-build python3 scripts/build_engine.py work/model.onnx work/int8.engine --int8 work/calibration.npy
```

## Getting TensorRT 8.6 to load

Three things stopped us at first. `scripts/get_libs.sh` takes care of all of them.

**cuDNN 9 is not enough.** The Frigate image brings cuDNN 9 for ONNX Runtime. TensorRT 8.6 needs cuDNN 8. We put version 8.9.7 into its own folder and load it only in the process that uses TensorRT. The image's own libraries stay as they are.

**One library asks for an executable stack.** `libnvinfer_builder_resource.so.8.6.1` carries this flag, and glibc 2.41, which the Frigate image uses, refuses to load such a library. The only sign was an unhelpful message, `factory function returned nullptr`. `scripts/clear_execstack.py` clears the flag. The library still built working engines afterwards.

**The wrapper package `tensorrt` was missing.** We install the bindings and the libraries directly. A link gives the bindings the name `tensorrt`.

## An extra service

Our first version ran TensorRT in its own container, and Frigate sent it the images through its ZMQ detector. On its own, the service was fast (12 ms). Inside the running Frigate, with our own model, the median rose to between 24 and 29 ms. ONNX Runtime had shown 20 to 22 ms there. We think the time went into waking up the processes on a busy CPU with four threads, but we have not proven it. So we moved TensorRT into the detector process itself. These results apply to our implementation and hardware. [eric-cgn/inference-engine](https://github.com/eric-cgn/inference-engine) uses the same server approach, but we have not benchmarked it.

## A misleading first comparison

We first measured ONNX Runtime with a plain session: 21.1 ms. Frigate does it better. It uses CUDA graph capture, which brings the same model to 18.6 ms. Our first claim, 43 % less time, was therefore too high. The table in the README compares with Frigate's own way.
