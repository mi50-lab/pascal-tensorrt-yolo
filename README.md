# pascal-tensorrt-yolo: faster, more efficient YOLO on old NVIDIA cards (GTX 10 series), for Frigate NVR

**On our GTX 1060, the model needs 12.0 instead of 18.6 ms per image (−35 %) and about a third less energy. It finds the same objects in all 300 test images.**

NVIDIA marked the Pascal generation as deprecated in TensorRT 8.6, and current versions need a newer card ([support policy](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/support-policies.html)). On our card, Frigate therefore runs YOLO models with ONNX Runtime and CUDA. The old TensorRT 8.6.1 still works on Pascal and is faster. This repository shows how to put it next to the libraries in the Frigate container, build an engine from your model, check it and use it through a small patch.

> **Unofficial.** This project is not connected to Frigate, Inc. or NVIDIA. Please do not report problems with it to them. If something fails, first remove the patch and see whether the problem is still there.

## Result

Measured on 21 December 2026. YOLOv9-c at 320×320 (public COCO weights), 300 images from COCO val2017. Three runs each for ONNX Runtime and FP32, in alternating order, two each for FP16 and INT8. Our Frigate was running on the same card. **The card is limited to 80 W** instead of its normal 120 W. At full speed, both paths come close to this limit. In an earlier test with our own model, it cost about 3 % speed.

| | median per image | 90th percentile | same detections |
|---|---:|---:|---:|
| ONNX Runtime 1.24.4, the way Frigate 0.18.4 runs it | 18.6 ms | 18.7 ms | reference |
| **TensorRT 8.6.1, FP32** | **12.0 ms** | 12.2 ms | **300 of 300** |
| TensorRT 8.6.1, FP16 | 12.3 ms | 12.4 ms | 300 of 300 |
| TensorRT 8.6.1, INT8 | 6.2 ms | 6.3 ms | 122 of 300 |

- **Timed:** copying the image to the card, inference, copying the result back. Together with Frigate's post-processing, the patched detector took 12.3 instead of 18.9 ms (one run each).
- **Repeated once:** we followed our own guide from an empty folder and got 11.9 and 18.5 ms, again with the same detections in all images.
- **Same detections** compares with ONNX Runtime, not with the correct answers of the COCO data set: same class, both scores at least 0.4, boxes overlapping by at least half (IoU 0.5). In FP32 the results were much closer than that. Scores differed by at most 0.0000035. The order of two objects with nearly the same score can swap.
- **Use FP32.** FP16 brought nothing, and INT8 missed 384 of the 1,248 detections of ONNX Runtime. See [what did not work](docs/WHAT-DID-NOT-WORK.md).
- **Card memory:** during the test, the use rose by 226 MiB with TensorRT and by 432 MiB with ONNX Runtime (one run each).

All runs are in [data/results.csv](data/results.csv).

### Power

Same model and card, three runs of 20 seconds each, median. We repeated the first 50 test images:

| | ONNX Runtime | TensorRT 8.6.1, FP32 | difference |
|---|---:|---:|---:|
| Full speed, energy per image | 1.48 J | **0.94 J** | −36.5 % |
| 20 images per second, power of the card | 56.9 W | **39.1 W** | −18 W |

- **This is the whole card,** as reported by `nvidia-smi`, including our Frigate. Before and after the test, with only Frigate on it, the card took 8 W. The CPU is not included.
- **Do not expect 18 W less on your electricity meter.** Frigate only sends images to the detector when something moves. The difference in this test only applies while the detector really gets 20 images per second.

All runs are in [data/energy.csv](data/energy.csv).

## Is this for you?

- **You have a Pascal card** with compute capability 6.x, for example a GTX 1050, 1060, 1070 or 1080. **We have only tested a GTX 1060 6 GB** (driver 580.196.07).
- **You stay on NVIDIA driver 580.** It is the last series that supports Pascal ([NVIDIA's schedule](https://forums.developer.nvidia.com/t/unix-graphics-feature-deprecation-schedule/60588)). Updates within 580 are fine, but do not let your system move to a newer series.
- **You use Frigate 0.18.4** with the `-tensorrt` image and the `onnx` detector. The patch is made for exactly this version.
- **Your model is a YOLO model** with `model_type: yolo-generic`, `input_tensor: nchw` and `input_dtype: float`. It must have one fixed input size and take one image at a time. We only tested YOLOv9-c at 320×320.
- **This is not for newer cards** (RTX 20 series and later). They have better options than a TensorRT from 2023.

Is it worth it? Only if your detector is busy. If your cameras rarely need more than a few detections per second, you will not notice the difference.

### Tested cards

| Card | Driver | Frigate | Model | Median per image, ONNX Runtime → TensorRT 8.6.1 FP32 |
|---|---|---|---|---:|
| GTX 1060 6 GB (80 W limit) | 580.196.07 | 0.18.4 | YOLOv9-c, 320×320 | 18.6 → 12.0 ms |
| yours? | | | | [tell us](https://github.com/mi50-lab/pascal-tensorrt-yolo/issues) |

## How it stays safe

The patch only uses TensorRT if all of these are true. Otherwise Frigate runs as before, with ONNX Runtime:

1. The variable `FRIGATE_TRT86_ENGINE` is set.
2. The hashes of the engine and of the model match. An engine contains its own copy of the weights, so after a model change it would quietly keep using the old model.
3. A self-test at every start finds the expected objects in a test image.

If TensorRT reports an error later, the detector tries to go on with ONNX Runtime until the next restart. The memory of the engine stays in use until then, because freeing it after an error is not safe. If the card has too little memory left, ONNX Runtime cannot start, and Frigate has to restart the detector. You can test all of this yourself. [`tests/test_fallback.py`](tests/test_fallback.py) runs the normal case and eight others: variable not set, wrong engine, changed model, engines with the wrong data type for input or output, failed self-test, missing libraries and an error in the middle of a run. On our card, all nine pass. A crash or a hang inside the driver is not covered.

## Build it

**[docs/SETUP.md](docs/SETUP.md)** goes through it step by step. Plan about 15 minutes, most of it waiting, and about 3 GB of disk space.

## What is not in here

- **NVIDIA's libraries.** The script downloads them from PyPI and from NVIDIA's own server, under NVIDIA's licences, and checks their checksums.
- **Models and engines.** An engine contains the weights of its model, and it only fits the type of card it was built on. Build your own, and do not load engines from strangers.

## Related projects

- **[eric-cgn/inference-engine](https://github.com/eric-cgn/inference-engine)** also uses TensorRT 8.6.1 for Pascal cards. It runs as a separate server and uses Frigate's built-in ZMQ detector, so no changes to Frigate's code are needed. It supports GPUs from Pascal through Blackwell and models including Frigate+, YOLO26 and YOLO11, and has been tested on a GTX 1050 Ti. If you do not want to replace a file in Frigate, look there first.
- **[trantor-org/frigate-cuda-pascal](https://github.com/trantor-org/frigate-cuda-pascal)** is a Frigate image for Pascal cards with ONNX Runtime 1.17.1 and CUDA 11.8, without TensorRT.

This project does one thing: it runs TensorRT 8.6 inside Frigate's own detector process, without a second service.

## Who did what

Felix (mi50-lab) provided the hardware, made the decisions and had the idea to try an old TensorRT version. **Most of the code, the measurements and these texts come from AI models,** Claude and GPT-6.3 Astra. A slightly older version of the patch has been running in our own Frigate since 21 December 2026.

**Nobody except us has rebuilt this yet.** If you try it, please open an issue and say which card you have and how it went, also if it failed.

Our other projects: [Mistral 5 Nano on two MI50](https://github.com/mi50-lab/mistral-5-nano-mi50) and [Flash Next on two MI50](https://github.com/mi50-lab/flash-next-mi50), large language models on two AMD cards from 2018.

## Licence

[MIT](LICENSE). The patch changes a file from [Frigate](https://github.com/blakeblackshear/frigate), which is also under the MIT licence. See [THIRD-PARTY.md](THIRD-PARTY.md).
