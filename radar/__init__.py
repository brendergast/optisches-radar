"""Optisches Radar."""
import ctypes

# libGLdispatch (gebraucht von nvv4l2decoder/nvvidconv) braucht statischen TLS-Speicher.
# Wird TensorRT/CUDA zuerst geladen, ist der aufgebraucht ("cannot allocate memory in
# static TLS block") und die NVIDIA-GStreamer-Plugins lassen sich nicht mehr laden.
# Daher hier, beim ersten Import des Pakets, vorab laden.
try:
    ctypes.CDLL("libGLdispatch.so.0", mode=ctypes.RTLD_GLOBAL)
except OSError:
    pass
