"""Objekterkennung mit YOLOX (ONNX -> TensorRT-Engine), GPU-Speicher über ctypes/libcudart.

TensorRT 8.5.2 und CUDA 11.4 kommen aus JetPack (apt: nvidia-tensorrt, python3-libnvinfer).
"""
import ctypes
from pathlib import Path

import cv2
import numpy as np

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

_H2D, _D2H = 1, 2


class _Cuda:
    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so")

    def _chk(self, err, what):
        if err != 0:
            raise RuntimeError(f"CUDA-Fehler {err} bei {what}")

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self._chk(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return p

    def h2d(self, dst, arr):
        self._chk(self.lib.cudaMemcpy(dst, arr.ctypes.data_as(ctypes.c_void_p),
                                      ctypes.c_size_t(arr.nbytes), _H2D), "memcpy H2D")

    def d2h(self, arr, src):
        self._chk(self.lib.cudaMemcpy(arr.ctypes.data_as(ctypes.c_void_p), src,
                                      ctypes.c_size_t(arr.nbytes), _D2H), "memcpy D2H")


def _grids(size, strides=(8, 16, 32)):
    g, s = [], []
    for st in strides:
        n = size // st
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        g.append(np.stack((xv, yv), 2).reshape(-1, 2))
        s.append(np.full((n * n, 1), st))
    return np.concatenate(g).astype(np.float32), np.concatenate(s).astype(np.float32)


class Detector:
    """Liefert Liste von dicts: box (x1,y1,x2,y2 im Originalbild), score, cls (Name)."""

    def __init__(self, engine_path, classes=None, conf=0.4, nms=0.45):
        import tensorrt as trt

        self.conf, self.nms = conf, nms
        self.classes = set(classes) if classes else None
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.cuda = _Cuda()
        self.bufs, self.host_out = [], None
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            n = int(np.prod(shape)) * np.dtype(dtype).itemsize
            self.bufs.append(self.cuda.malloc(n))
            if self.engine.binding_is_input(i):
                self.in_shape = shape
            else:
                self.host_out = np.empty(shape, dtype=dtype)
        self.size = self.in_shape[2]
        self.grids, self.strides = _grids(self.size)
        self.bindings = [b.value for b in self.bufs]

    def _preprocess(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        nh, nw = int(h * r), int(w * r)
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas[:nh, :nw] = small[:, :, :3]  # BGRx -> BGR erst nach dem Verkleinern
        # YOLOX erwartet BGR, 0..255, CHW
        x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        return x, r

    def detect(self, img, classes=None):
        """classes: Menge erlaubter Klassennamen für diesen Aufruf (None = Voreinstellung)."""
        allowed = self.classes if classes is None else set(classes)
        x, r = self._preprocess(img)
        in_idx = [i for i in range(self.engine.num_bindings) if self.engine.binding_is_input(i)][0]
        out_idx = 1 - in_idx
        self.cuda.h2d(self.bufs[in_idx], x)
        self.ctx.execute_v2(self.bindings)
        self.cuda.d2h(self.host_out, self.bufs[out_idx])
        out = self.host_out[0]  # (N, 85)
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        if allowed is not None:  # nicht gewählte Klassen vor NMS entfernen, damit sie nichts verdrängen
            mask = np.array([n in allowed for n in COCO], dtype=np.float32)
            scores = scores * mask
        cls = scores.argmax(1)
        sc = scores[np.arange(len(cls)), cls]
        keep = sc > self.conf
        xy, wh, cls, sc = xy[keep], wh[keep], cls[keep], sc[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r  # x, y, w, h
        res = []
        if len(boxes):
            idx = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), self.conf, self.nms)
            for i in np.array(idx).flatten():
                name = COCO[cls[i]]
                bx, by, bw, bh = boxes[i]
                res.append({"box": [float(bx), float(by), float(bx + bw), float(by + bh)],
                            "score": float(sc[i]), "cls": name})
        return res


def default_engine():
    return Path(__file__).resolve().parent.parent / "models" / "yolox_s_fp16.engine"
