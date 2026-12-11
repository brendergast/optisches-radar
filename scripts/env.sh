# Umgebung für TensorRT aus third_party/ (keine Systeminstallation). Nutzung: . scripts/env.sh
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$_R/third_party/tensorrt/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$_R/third_party/tensorrt/usr/lib/python3.8/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$_R/third_party/tensorrt/usr/src/tensorrt/bin:$PATH"
. "$_R/.venv/bin/activate"
