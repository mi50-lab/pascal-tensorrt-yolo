# Setup, step by step

The commands are for a Linux host with Docker, the NVIDIA container toolkit and a working Frigate 0.18.4 (`-tensorrt` image). Run them on the host, in the folder of this repository. Your Frigate can keep running until step 6.

```
git clone https://github.com/mi50-lab/pascal-tensorrt-yolo.git
cd pascal-tensorrt-yolo
```

## 1. Check the card

```
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.free --format=csv
```

`compute_cap` must be 6.0, 6.1 or 6.2. For the build, we recommend at least 2 GB of free card memory.

**Keep the driver at 580.** It is the last series for Pascal cards ([NVIDIA's schedule](https://forums.developer.nvidia.com/t/unix-graphics-feature-deprecation-schedule/60588)). We installed ours with NVIDIA's own installer, which does not update by itself. If your driver comes from the package manager, make sure that an update cannot replace it with a newer series. On Debian and Ubuntu, `sudo apt-mark hold` followed by the name of your driver package does that. Remember that a hold also stops security updates within 580.

**More than one NVIDIA card?** Make sure that the container in step 2 and Frigate see only the Pascal card, for example with `--gpus device=0`. The patch always uses the first card it sees and ignores Frigate's `device` setting.

## 2. Start a work container

It uses the same image as Frigate, so everything is built with the libraries that will use it later. `/opt/trt86` is the folder that Frigate gets in step 6.

```
sudo mkdir -p /opt/trt86 && mkdir -p work
docker run -d --rm --name trt86-build --gpus all \
  -v "$PWD":/repo -v /opt/trt86:/trt86 -w /repo -e PYTHONPATH=scripts \
  --entrypoint sleep ghcr.io/blakeblackshear/frigate:0.18.4-tensorrt 7200
docker exec trt86-build sh scripts/get_libs.sh /trt86
```

This downloads TensorRT 8.6.1, the CUDA bindings for Python and cuDNN 8.9.7, together 1.8 GB. It also clears a flag in one library that newer Linux versions refuse to load ([why](WHAT-DID-NOT-WORK.md#getting-tensorrt-86-to-load)).

The container stops by itself after two hours. Files that it writes to `work/` belong to root on the host.

## 3. Put your model in place

Copy the ONNX file that your Frigate uses (`model.path` in its configuration) to `work/model.onnx`.

To repeat our measurement, export YOLOv9-c as described in [Frigate's documentation](https://docs.frigate.video/configuration/object_detectors/), with `MODEL_SIZE=c` and `IMG_SIZE=320`. Then copy the result, `yolov9-c-320.onnx`, to `work/model.onnx`.

## 4. Build the engine

```
docker exec trt86-build python3 scripts/build_engine.py work/model.onnx /trt86/model.engine
```

On our GTX 1060 this took 154 seconds. **Keep the two lines with the hashes.** You need them in step 6.

## 5. Compare it with the normal path

The first command downloads 300 public test pictures (COCO val2017, about 50 MB). If your model does not work with 320×320 pixels, add its size, for example `--size 640`.

```
docker exec trt86-build python3 scripts/get_images.py
docker exec trt86-build python3 scripts/bench.py ort work/model.onnx --out work/ort
docker exec trt86-build python3 scripts/bench.py trt /trt86/model.engine --out work/trt
docker exec trt86-build python3 scripts/compare.py work/ort.npy work/trt.npy
```

**Stop if** detections are missing or extra in more than a few images. A single one close to the limit of 0.4 can happen with other models.

Optional: measure the power of your card with both paths, here at 20 images per second.

```
docker exec trt86-build python3 scripts/energy.py ort work/model.onnx --rate 20
docker exec trt86-build python3 scripts/energy.py trt /trt86/model.engine --rate 20
```

Now write the self-test. It stores one picture and what ONNX Runtime finds in it:

```
docker exec trt86-build python3 scripts/make_selftest.py work/ort.npy
```

If it says `no suitable image found`, your model probably does not know the objects in these pictures, for example because it was trained for something else. Then this guide does not fit without changes.

## 6. Patch Frigate

This takes the original file out of the image, checks that it is the one the patch was made for, and changes a copy:

```
docker run --rm --entrypoint cat ghcr.io/blakeblackshear/frigate:0.18.4-tensorrt \
  /opt/frigate/frigate/detectors/plugins/onnx.py > work/onnx.py &&
echo "7982fab3de44b1a08a388a0bf9bbbac723f1d582b1cbfa05209ac003e2c4f211  work/onnx.py" | sha256sum -c &&
patch work/onnx.py patch/frigate-0.18.4-onnx-trt86.patch
```

**Stop if** the check does not say `OK`. Then you have another version, and the patch may not fit.

Before Frigate gets the file, test it in the work container. This runs the normal case and eight faults, for example a wrong engine, and checks that the detector goes back to ONNX Runtime each time. It takes one to two minutes. Only if everything passes, the file goes to the folder for Frigate:

```
docker exec trt86-build python3 tests/test_fallback.py &&
sudo cp work/onnx.py /opt/trt86/onnx.py && docker stop trt86-build
```

**Stop if** a line begins with `FAILED` or the command ends with another error.

Now go to the folder with your Frigate's `docker-compose.yml` and make a copy of that file. Add these lines to the Frigate service, with your two hashes. If it already has `environment:` and `volumes:`, put them into the existing lists:

```yaml
    environment:
      FRIGATE_TRT86_ENGINE: /trt86/model.engine
      FRIGATE_TRT86_SHA256: "<hash of the engine>"
      FRIGATE_TRT86_ONNX_SHA256: "<hash of the ONNX file>"
    volumes:
      - /opt/trt86:/trt86:ro
      - /opt/trt86/onnx.py:/opt/frigate/frigate/detectors/plugins/onnx.py:ro
```

In the same folder, restart Frigate and look at its log. If your service has another name than `frigate`, change it:

```
docker compose up -d
docker compose logs frigate | grep "ONNX:"
```

- `TensorRT 8.6.1 engine active, self-test passed` means it works.
- `TensorRT engine not used, falling back to ONNX Runtime` means Frigate runs as before. The reason is in the same line.

The inference speed on Frigate's system page should now be lower. When many cameras see movement, it can be a few milliseconds higher than in step 5. Our Frigate, with our own model, showed 14 to 15 ms in the morning and 12 ms in the evening.

## Before every Frigate update

**Remove the line that mounts `onnx.py` before you change the image version.** Otherwise the new version runs with the old file. Afterwards, check with the hash from step 6 whether the file has changed.

If you change the model, build a new engine and a new self-test. Until then the detector uses ONNX Runtime by itself.

## Going back

Remove the lines from step 6 and run `docker compose up -d`. Nothing else in Frigate was changed. You can delete `/opt/trt86` afterwards.
