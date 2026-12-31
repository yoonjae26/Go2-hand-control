"""Pictures of people who give no command -> how many commands come out (should be none).
  python check_false.py clip1.mp4 clip2.mp4 ...   (8 pictures/s are analysed, like the live program)"""
import sys

import cv2

from hand_core import Gestures
from vision import Vision

v, n, seen, raised, shapes, events = Vision(), 0, 0, 0, {}, []
for path in sys.argv[1:]:
    cap, g, i, next_t = cv2.VideoCapture(path), Gestures(), 0, 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    v.last_c = None
    while cap.grab():
        t, i = i / fps, i + 1
        if t < next_t:
            continue
        next_t += 1 / 8
        ok, im = cap.retrieve()
        if not ok:
            break
        if im.shape[1] > 1280:
            im = cv2.resize(im, (1280, im.shape[0] * 1280 // im.shape[1]))
        obs, draw = v(im)
        n, seen, raised = n + 1, seen + bool(draw), raised + len(obs)
        for _, s in obs.values():
            shapes[s] = shapes.get(s, 0) + 1
        e = g.update(t, obs)
        if e:
            events.append((path.split("/")[-1], round(t, 1), e))
print(f"{n} pictures, person in {seen}, raised hands {raised} {shapes}, commands: {events or 'none'}")
