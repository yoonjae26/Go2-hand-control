"""Camera picture -> raised hands of the operator: YOLO11s-pose (shoulders, elbows, wrists) + MediaPipe hand landmarks
on a crop around each raised wrist (a hand 2 m away is too small for MediaPipe in the whole picture)."""
import contextlib
import io
import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np

from hand_core import POINT, hand_shape, point_dir

HERE = os.path.dirname(os.path.abspath(__file__))
from yolo_trt import Yolo  # noqa: E402

ARMS = {"L": (5, 7, 9), "R": (6, 8, 10)}                    # COCO: shoulder, elbow, wrist of the person's left / right


class FastNet:
    """The pose network on the graphics card (DirectML). Laptop 2026-12-31: RTX 3060 10 ms, CPU 73 ms, while the built-in
    Intel graphics are slow AND give wrong numbers. So every card is checked against the CPU result, the fastest correct
    one is used, and the CPU stays when there is none."""

    def __init__(self, path):
        import onnxruntime as ort
        cpu = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp, self.size = cpu.get_inputs()[0].name, cpu.get_inputs()[0].shape[2]
        x = np.random.default_rng(0).random((1, 3, self.size, self.size), np.float32)
        want = cpu.run(None, {self.inp: x})[0]
        self.s, self.where = cpu, "CPU"
        self.ms = min(self._time(cpu, x) for _ in range(3))
        for i in range(3 if "DmlExecutionProvider" in ort.get_available_providers() else 0):
            try:
                o = ort.SessionOptions()
                o.enable_mem_pattern, o.log_severity_level = False, 4
                with contextlib.redirect_stdout(io.StringIO()):     # it prints a page when there is no such card
                    s = ort.InferenceSession(path, o, providers=[("DmlExecutionProvider", {"device_id": i})])
                ok = max(float(np.abs(s.run(None, {self.inp: x})[0] - want).max()) for _ in range(3)) < 0.05
                ms = min(self._time(s, x) for _ in range(5))
            except Exception:                               # noqa: BLE001 - no such card
                continue
            if ok and ms < self.ms:
                self.s, self.where, self.ms = s, f"graphics card {i}", ms

    def _time(self, s, x):
        t = time.perf_counter()
        s.run(None, {self.inp: x})
        return 1000 * (time.perf_counter() - t)

    def __call__(self, x):
        return self.s.run(None, {self.inp: x})[0]


class Vision:
    def __init__(self, pose_model=None, hfov_deg=100.0):
        self.hfov = math.radians(hfov_deg)                  # horizontal field of view: only for metres and bearings
        self.pose = Yolo(pose_model or os.path.join(HERE, "models", "yolo11s-pose.onnx"), kind="pose")
        self.pose.net = FastNet(pose_model or os.path.join(HERE, "models", "yolo11s-pose.onnx"))
        print(f"person detection on {self.pose.net.where}: {self.pose.net.ms:.0f} ms", flush=True)
        V = mp.tasks.vision
        with open(os.path.join(HERE, "models", "hand_landmarker.task"), "rb") as f:          # bytes: any path works
            base = mp.tasks.BaseOptions(model_asset_buffer=f.read())
        self.hand = V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(
            base_options=base, running_mode=V.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.4))
        self.last_c = None                                  # shoulder centre of the operator in the last frame

    def operator(self, people):
        """The biggest person with both shoulders visible; the one followed so far is kept unless it is much smaller."""
        c = [p for p in people if p["kc"][5] > 0.5 and p["kc"][6] > 0.5]
        if not c:
            return None
        size = lambda p: float(np.linalg.norm(p["kp"][5] - p["kp"][6]))                      # noqa: E731
        best = max(c, key=size)
        if self.last_c is not None:
            near = min(c, key=lambda p: np.linalg.norm((p["kp"][5] + p["kp"][6]) / 2 - self.last_c))
            d = np.linalg.norm((near["kp"][5] + near["kp"][6]) / 2 - self.last_c)
            if d < 1.0 * size(near) and size(near) > 0.6 * size(best):
                best = near
        return best

    def shape(self, rgb, wrist, elbow, scale):
        c, half = wrist + 0.35 * (wrist - elbow), max(24, 0.7 * scale)
        x0, y0 = np.maximum((c - half).astype(int), 0)
        x1, y1 = (c + half).astype(int)
        crop = rgb[y0:max(y0, y1), x0:max(x0, x1)]
        if min(crop.shape[:2]) < 16:
            return None, None
        f = 320 / max(crop.shape[:2])
        im = np.ascontiguousarray(cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC))
        r = self.hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
        if not r.hand_world_landmarks:
            return None, None
        px = np.array([[p.x * crop.shape[1] + x0, p.y * crop.shape[0] + y0] for p in r.hand_landmarks[0]])
        s = hand_shape([[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]])
        return point_dir(px) if s == POINT else s, px

    def person(self, centre, scale, width):
        """distance from the apparent shoulder width (0.38 m, 0.36-0.42 in adults): rough, but steady for one person"""
        f = width / 2 / math.tan(self.hfov / 2)
        return {"bearing": math.atan2(centre[0] - width / 2, f), "dist": f * 0.38 / max(scale, 1.0),
                "cx": float(centre[0]), "scale": scale}

    def __call__(self, bgr):
        """-> (obs for Gestures.update, drawing info)"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        man = self.operator(self.pose(rgb, conf=0.4))
        if man is None:
            self.last_c = None
            return {}, {}
        kp, kc = man["kp"], man["kc"]
        centre, scale = (kp[5] + kp[6]) / 2, float(np.linalg.norm(kp[5] - kp[6]))
        if kc[11] > 0.5 and kc[12] > 0.5:                   # turned sideways: shoulders look narrow, the trunk does not
            scale = max(scale, 0.6 * float(np.linalg.norm((kp[11] + kp[12]) / 2 - centre)))
        self.last_c = centre
        obs, draw = {}, {"box": man["box"], "centre": centre, "scale": scale, "hands": {},
                     "person": self.person(centre, scale, bgr.shape[1])}
        for side, (_, e, w) in ARMS.items():
            if kc[w] < 0.4 or kc[e] < 0.3:
                continue
            pos = (kp[w] - centre) / max(scale, 1.0)
            if pos[1] > 1.0:                                # hanging down (hip height or lower): not a gesture
                continue
            shape, px = self.shape(rgb, kp[w], kp[e], scale)
            obs[side] = ((float(pos[0]), float(pos[1])), shape)
            draw["hands"][side] = {"wrist": kp[w], "shape": shape, "px": px}
        return obs, draw
