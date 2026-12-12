# Umgebung: JetPack-CUDA 11.4 + System-TensorRT 8.5.2. Nutzung: . scripts/env.sh
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/usr/local/cuda/bin:/usr/src/tensorrt/bin:$PATH"
. "$_R/.venv/bin/activate"
