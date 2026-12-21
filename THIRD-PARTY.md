# Third-party parts

| Part | Based on | Licence |
|---|---|---|
| `patch/frigate-0.18.4-onnx-trt86.patch` | `frigate/detectors/plugins/onnx.py` from [Frigate](https://github.com/blakeblackshear/frigate) 0.18.4 | MIT |
| `data/coco-val2017-*.sha256` | file names and checksums of pictures from [COCO](https://cocodataset.org) val2017. The pictures themselves are not included. The script downloads them, and each has its own licence from Flickr. | our own list |

Not part of this repository, but downloaded by `scripts/get_libs.sh`: TensorRT 8.6.1, cuDNN 8.9.7 and CUDA Python 12.5.0 from NVIDIA, under NVIDIA's own licences. `scripts/clear_execstack.py` changes one flag in your local copy of a TensorRT library. We do not distribute the changed file.

Our measurements use [YOLOv9-c](https://github.com/WongKinYiu/yolov9) (GPL-3.0). Neither the model nor an engine built from it is part of this repository.

Frigate™ is a trademark of Frigate, Inc. NVIDIA, CUDA, GeForce, Pascal and TensorRT are trademarks of NVIDIA Corporation. We only use the names to say what this works with.

## Frigate

```
The MIT License

Copyright (c) 2026 Frigate, Inc. (Frigate™)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
