"""YOLO11 detect / pose inference without PyTorch or Ultralytics (Jetson: TensorRT through ctypes cudart; laptop:
ONNX Runtime). Python 3.8 compatible.

Exported with Ultralytics: model.export(format="onnx", opset=16, imgsz=640, simplify=True)  (see export_robot.py)
  detect output (1, 4 + nc, N): cx cy w h (input pixels) + class scores (already sigmoid)
  pose   output (1, 4 + 1 + 51, N): cx cy w h, person score, 17 x (x, y, visibility)
Engine on the Jetson: /usr/src/tensorrt/bin/trtexec --onnx=X.onnx --fp16 --saveEngine=X.engine
"""
import ctypes

import cv2
import numpy as np


def letterbox(img, size=640, color=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), color, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def nms(boxes, scores, iou=0.5):
    """boxes (n, 4) x0 y0 x1 y1 -> kept indices, highest score first."""
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < iou]
    return np.array(keep, dtype=np.int64)


class _Trt:
    def __init__(self, path):
        import tensorrt as trt
        self.cudart = ctypes.CDLL("libcudart.so")
        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.ptrs, self.host = [], []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            p = ctypes.c_void_p()
            self._ok(self.cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(int(np.prod(shape)) * 4)))
            self.ptrs.append(p)
            self.host.append(np.empty(shape, np.float32))
        self.size = self.host[0].shape[2]

    def _ok(self, e):
        if e != 0:
            raise RuntimeError("CUDA error %d" % e)

    def __call__(self, x):
        self._ok(self.cudart.cudaMemcpy(self.ptrs[0], x.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(x.nbytes), 1))
        self.ctx.execute_v2([p.value for p in self.ptrs])
        out = self.host[1]
        self._ok(self.cudart.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p), self.ptrs[1], ctypes.c_size_t(out.nbytes), 2))
        return out


class _Ort:
    def __init__(self, path):
        import onnxruntime as ort
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.s = ort.InferenceSession(path, providers=prov)
        self.inp = self.s.get_inputs()[0].name
        self.size = self.s.get_inputs()[0].shape[2]
        try:                                    # CUDA provider listed but unusable (e.g. no cuDNN): fall back to CPU
            self.s.run(None, {self.inp: np.zeros((1, 3, self.size, self.size), np.float32)})
        except Exception:                       # noqa: BLE001
            self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, x):
        return self.s.run(None, {self.inp: x})[0]


class Yolo:
    """kind "detect" -> list of dict(cls, name, conf, box); kind "pose" -> plus kp (17, 2), kc (17,)."""

    def __init__(self, path, names=None, kind="detect"):
        self.net = _Trt(path) if path.endswith(".engine") else _Ort(path)
        self.size, self.kind, self.names = self.net.size, kind, names or {}

    def __call__(self, rgb, conf=0.35, iou=0.5):
        im, r, left, top = letterbox(rgb, self.size)
        x = np.ascontiguousarray(im.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        out = self.net(x)[0].T                                    # (N, 4 + ...)
        if self.kind == "pose":
            scores, cls = out[:, 4], np.zeros(len(out), np.int64)
        else:
            sc = out[:, 4:]
            cls = sc.argmax(1)
            scores = sc[np.arange(len(sc)), cls]
        m = scores >= conf
        out, scores, cls = out[m], scores[m], cls[m]
        if not len(out):
            return []
        b = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 0] + out[:, 2] / 2,
                      out[:, 1] + out[:, 3] / 2], 1)
        keep = nms(b + cls[:, None] * 4096.0, scores, iou)        # class-aware NMS by offsetting classes
        H, W = rgb.shape[:2]
        res = []
        for i in keep:
            bx = (b[i] - [left, top, left, top]) / r
            bx = [float(np.clip(bx[0], 0, W)), float(np.clip(bx[1], 0, H)), float(np.clip(bx[2], 0, W)),
                  float(np.clip(bx[3], 0, H))]
            d = {"cls": int(cls[i]), "name": self.names.get(int(cls[i]), str(int(cls[i]))), "conf": float(scores[i]),
                 "box": bx}
            if self.kind == "pose":
                k = out[i, 5:].reshape(17, 3)
                d["kp"] = (k[:, :2] - [left, top]) / r
                d["kc"] = k[:, 2]
            res.append(d)
        return res
