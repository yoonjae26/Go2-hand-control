import math

import numpy as np
import pytest

from hand_core import (BACK, CLOSED, FOLLOW, FORWARD, OPEN, POINT, SIT, STAND, STOP, TURN_LEFT, TURN_RIGHT, USER_LEFT,
                       USER_RIGHT, V_SIGN, Follow, Gestures, Step, hand_shape, point_dir)


def play(segs, fps=12, g=None, t=0.0, side="R"):
    """segs: (seconds, (x0, y0), (x1, y1), shape); position None = hand not seen. -> events"""
    g, out = g or Gestures(), []
    for secs, a, b, shape in segs:
        n = max(1, round(secs * fps))
        for i in range(n):
            t += 1 / fps
            pos = None if a is None else tuple(np.array(a) + (np.array(b) - np.array(a)) * (i + 1) / n)
            e = g.update(t, {} if pos is None else {side: (pos, shape)})
            if e:
                out.append(e)
    return out


C, L, R = (0.0, 0.3), (1.0, 0.35), (-1.0, 0.35)             # picture coordinates: +x = the operator's left
HOLD = (0.6, C, C, CLOSED)


@pytest.mark.parametrize("fps", [7, 12, 30])
@pytest.mark.parametrize("end,want", [(L, USER_LEFT), (R, USER_RIGHT)])
def test_swipe(fps, end, want):
    assert play([HOLD, (0.4, C, end, None)], fps) == [want]


def test_return_is_not_a_swipe():
    assert play([HOLD, (0.4, C, L, CLOSED), (0.5, L, L, CLOSED), (0.4, L, C, CLOSED), (0.2, C, C, CLOSED)]) == [USER_LEFT]


def test_two_swipes_after_coming_back():
    one = [HOLD, (0.4, C, L, CLOSED), (0.4, L, C, CLOSED)]
    assert play(one + one) == [USER_LEFT, USER_LEFT]


def test_rearm_after_lowering_the_hand():
    assert play([HOLD, (0.4, C, L, CLOSED), (0.8, None, None, None), HOLD, (0.4, C, R, CLOSED)]) == [USER_LEFT, USER_RIGHT]


@pytest.mark.parametrize("segs", [
    [(0.4, C, L, CLOSED)],                                   # no still hand before
    [(0.6, C, C, None), (0.4, C, L, None)],                  # hand shape never recognised
    [HOLD, (3.0, C, L, CLOSED)],                             # slow drift
    [HOLD, (0.4, C, (0.6, -1.0), CLOSED)],                   # raising the hand
    [HOLD, (0.4, C, (0.4, 0.3), CLOSED)],                    # too short
    [HOLD, (0.05, (3.0, 0.3), (3.0, 0.3), CLOSED)],          # jump to another person
])
def test_no_command(segs):
    assert play(segs) == []


def test_open_hand_stops_and_never_swipes():
    ev = play([(0.6, C, C, OPEN), (0.4, C, L, OPEN)])
    assert ev and set(ev) == {STOP}


def test_one_open_frame_is_not_a_stop():
    assert play([HOLD, (0.05, C, C, OPEN), HOLD]) == []


def test_opposite_hands_are_ignored():
    g, ev = Gestures(), []
    for i in range(20):
        x = 0 if i < 10 else (i - 9) * 0.25
        ev.append(g.update(i / 12, {"L": ((0.5 + x, 0.3), CLOSED), "R": ((-0.5 - x, 0.3), CLOSED)}))
    assert not any(ev)


def fingers(fan_deg, curled=()):
    p = np.zeros((21, 3))
    for k, mcp in enumerate((5, 9, 13, 17)):
        a = math.radians((k / 3 - 0.5) * fan_deg)
        d, base = np.array([math.sin(a), -math.cos(a), 0]), np.array([(k - 1.5) * 0.02, -0.09, 0])
        for j, r in enumerate((0, 0.035, 0.06, 0.08)):
            p[mcp + j] = base + d * r
        if k in curled:
            p[mcp + 2], p[mcp + 3] = base + [0, 0.01, 0.03], base + [0, 0.03, 0.03]
    return p


def test_shapes():
    assert hand_shape(fingers(5)) == CLOSED
    assert hand_shape(fingers(45)) == OPEN
    assert hand_shape(fingers(24)) is None
    assert hand_shape(fingers(0, curled=(0, 1, 2, 3))) == CLOSED
    assert hand_shape(fingers(5, curled=(1, 2, 3))) == POINT
    assert hand_shape(fingers(40, curled=(2, 3))) == V_SIGN
    assert hand_shape(fingers(40, curled=(3,))) is None


def run_step(gesture, yaw=0.0, speed_factor=1.0, odom=True, video_age=0.0, **kw):
    s, x, y, t = Step(**kw), 1.0, 2.0, 0.0
    s.start(gesture, t, (x, y, yaw, t) if odom else None)
    while t < 10:
        t += 0.05
        v = s.tick(t, (x, y, yaw, t) if odom else None, video_age)
        if v is None:
            break
        x, y = x - math.sin(yaw) * v[1] * speed_factor * 0.05, y + math.cos(yaw) * v[1] * speed_factor * 0.05
    return s, (-math.sin(yaw) * (x - 1) + math.cos(yaw) * (y - 2)), t


@pytest.mark.parametrize("yaw", [0, 1.0, -2.5])
def test_step_direction_and_length(yaw):
    s, d, _ = run_step(USER_LEFT, yaw)                       # robot's right = negative y
    assert s.result == "done" and -0.32 < d < -0.25
    s, d, _ = run_step(USER_RIGHT, yaw)
    assert s.result == "done" and 0.25 < d < 0.32
    assert run_step(USER_LEFT, yaw, invert=True)[1] > 0.25


def test_step_always_ends():
    s, d, t = run_step(USER_LEFT, speed_factor=0.0)          # blocked
    assert "limit" in s.result and t < Step.MIN_TIME + 0.2
    s, d, t = run_step(USER_LEFT, odom=False)
    assert "time" in s.result and t < 1.7
    s, d, t = run_step(USER_LEFT, video_age=1.0)
    assert s.result == "no camera picture" and d == 0


@pytest.mark.parametrize("tip,want", [((0, -9), "POINT_UP"), ((1, 9), "POINT_DOWN"), ((9, 2), "POINT_LEFT"),
                                      ((-9, -2), "POINT_RIGHT"), ((9, -9), None)])
def test_point_dir(tip, want):
    px = np.zeros((21, 2))
    px[8] = tip
    assert point_dir(px) == want


@pytest.mark.parametrize("fps", [7, 12, 30])
@pytest.mark.parametrize("sign,want", [("POINT_UP", FORWARD), ("POINT_DOWN", BACK), ("POINT_LEFT", TURN_LEFT),
                                       ("POINT_RIGHT", TURN_RIGHT), (V_SIGN, FOLLOW)])
def test_sign_once_until_taken_away(fps, sign, want):
    show, away = (1.5, C, C, sign), (0.7, C, C, CLOSED)
    assert play([show], fps) == [want]
    assert play([show, away, show], fps) == [want, want]


def test_short_or_moving_sign_is_nothing():
    assert play([HOLD, (0.3, C, C, "POINT_UP"), HOLD]) == []
    assert play([(1.0, R, L, "POINT_UP")]) == []


def two_hands(dy, fps=12, late=0.0):
    g, out = Gestures(), []
    for i in range(int(1.6 * fps)):
        t = i / fps
        y = [0.35 + dy * min(1, max(0, (t - 0.6 - d) / 0.4)) for d in (0, late)]
        out.append(g.update(t, {"L": ((0.6, y[0]), CLOSED), "R": ((-0.6, y[1]), CLOSED)}))
    return [e for e in out if e]


@pytest.mark.parametrize("fps", [7, 12, 30])
def test_sit_stand(fps):
    assert two_hands(0.6, fps) == [SIT] and two_hands(-0.8, fps) == [STAND]
    assert two_hands(0.6, fps, late=0.2) == [SIT]


def test_one_hand_down_is_not_sit():
    assert play([HOLD, (0.4, C, (0.0, 0.95), CLOSED), (0.5, None, None, None)]) == []


@pytest.mark.parametrize("ev,want", [(FORWARD, (0.3, 0)), (BACK, (-0.3, 0)), (TURN_LEFT, (0, -30)), (TURN_RIGHT, (0, 30))])
def test_forward_back_turn(ev, want):
    s, x, yaw, t = Step(), 0.0, 3.1, 0.0                     # yaw goes through +-180 deg
    s.start(ev, t, (0, 0, yaw, t))
    y = 0.0
    while True:
        t += 0.05
        v = s.tick(t, (x, y, (yaw + math.pi) % (2 * math.pi) - math.pi, t), 0.0)
        if v is None or t > 9:
            break
        x, y, yaw = x + math.cos(yaw) * v[0] * 0.05, y + math.sin(yaw) * v[0] * 0.05, yaw + v[2] * 0.05
    assert s.result == "done"
    assert math.cos(3.1) * x + math.sin(3.1) * y == pytest.approx(want[0], abs=0.05)
    assert math.degrees(yaw - 3.1) == pytest.approx(want[1], abs=5)


def person(d, b=0.0, scale=None):
    f = 537
    return {"bearing": b, "dist": d, "cx": 640 + f * math.tan(b), "scale": scale or f * 0.38 / d}


def follow_sim(walk, secs=12, seen=lambda t: True, d0=2.0):
    """walk(t) -> operator (x, y); the robot starts at 0, 0 looking along x"""
    f, x, y, yaw, t, log = Follow(), 0.0, 0.0, 0.0, 0.0, []
    f.start(0, person(d0))
    k = 0
    while t < secs:
        t, k = t + 0.05, k + 1
        px, py = walk(t)
        d, b = math.hypot(px - x, py - y), -((math.atan2(py - y, px - x) - yaw + math.pi) % (2 * math.pi) - math.pi)
        if k % 3 == 0:
            f.update(t, person(d, b) if seen(t) else None)
        v = f.tick(t, 0.0)
        if v is None:
            break
        x, y, yaw = x + math.cos(yaw) * v[0] * 0.05, y + math.sin(yaw) * v[0] * 0.05, yaw + v[2] * 0.05
        log.append((t, d, b, v))
    return f, log


def test_follow_keeps_the_distance():
    f, log = follow_sim(lambda t: (2.0 + 0.3 * min(t, 9), 0.0))
    assert all(1.9 < d < 3.0 for _, d, _, _ in log) and abs(log[-1][1] - 2.0) < 0.35 and log[-1][3][0] == 0


def test_follow_turns_to_a_person_walking_around():
    f, log = follow_sim(lambda t: (2.0 * math.cos(0.15 * t), 2.0 * math.sin(0.15 * t)))
    assert f.active and max(abs(b) for _, _, b, _ in log) < math.radians(20)


def test_follow_never_reverses_and_waits():
    f, log = follow_sim(lambda t: (max(0.8, 2.0 - 0.3 * t), 0.0))
    assert all(v == (0.0, 0.0, 0.0) for *_, v in log)


def test_follow_lost_person():
    f, log = follow_sim(lambda t: (2.0 + 0.3 * t, 0.0), seen=lambda t: t < 4)
    assert f.result == "person lost" and all(not any(v) for t, _, _, v in log if t > 4.8) and log[-1][0] < 6.2


def test_follow_ignores_another_person():
    f = Follow()
    f.start(0, person(2.0))
    for i in range(1, 30):
        f.update(i * 0.1, person(2.0, 0.6))
        v = f.tick(i * 0.1, 0.0)
        assert v is None or not any(v)
    assert f.result == "person lost"


@pytest.mark.parametrize("free_after,result", [(99, "blocked by an obstacle"), (6, None)])
def test_follow_blocked(free_after, result):
    f, t, x, seen = Follow(), 0.0, 0.0, []
    f.start(0, person(2.0))
    while t < 25:
        t += 0.05
        f.update(t, person(3.0))
        v = f.tick(t, 0.0, (x, 0.0, 0.0, t))
        if v is None:
            break
        x += v[0] * 0.05 if t > free_after else 0.0
        seen.append((t, f.blocked))
    first = next(t for t, b in seen if b)
    assert 3.0 < first < 4.5 and f.result == result
    if result is None:
        assert not seen[-1][1]
    else:
        assert t < 17
