#!/bin/bash
# Lädt YOLOX-s (ONNX, Apache-2.0) und baut eine TensorRT-FP16-Engine.
set -e
cd "$(dirname "$0")/.."
. scripts/env.sh
mkdir -p models
[ -f models/yolox_s.onnx ] || curl -sL -f -o models/yolox_s.onnx \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
trtexec --onnx=models/yolox_s.onnx --saveEngine=models/yolox_s_fp16.engine --fp16 "$@"
