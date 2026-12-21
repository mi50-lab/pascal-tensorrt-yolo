#!/bin/sh
# Download TensorRT 8.6.1 and the cuDNN 8 it needs into one folder. Run inside the Frigate container (Python 3.11).
# The packages come from PyPI and from NVIDIA's own server, under NVIDIA's licences. They are not part of this repository.
# pip only accepts files with the checksums in the two requirements files.
set -eu
DIR=${1:-/trt86}
HERE=$(cd "$(dirname "$0")" && pwd)
PIP="python3 -m pip install --quiet --disable-pip-version-check --root-user-action=ignore --no-deps --require-hashes --upgrade"
$PIP --target "$DIR/pylib" --extra-index-url https://pypi.nvidia.com -r "$HERE/requirements-tensorrt.txt"
# In a second folder, so that it does not mix with the cuDNN 9 of the image
$PIP --target "$DIR/pylib-cudnn8" -r "$HERE/requirements-cudnn.txt"
# We skip the "tensorrt" wrapper package. A link gives the bindings the name they are imported by.
ln -sfn tensorrt_bindings "$DIR/pylib/tensorrt"
python3 "$HERE/clear_execstack.py" "$DIR"/pylib/tensorrt_libs/*.so* "$DIR"/pylib-cudnn8/nvidia/cudnn/lib/*.so*
du -sh "$DIR"
