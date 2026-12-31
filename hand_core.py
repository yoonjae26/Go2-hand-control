"""Hand gestures -> commands of the Go2. Pure logic (no camera, no robot), tested in test_hand_core.py.

The operator stands IN FRONT of the robot and faces it. The robot camera is not mirrored, so
    the operator's left = picture right (+x) = the robot's right (Sport API Move y < 0, yaw < 0).
The robot goes the way the hand goes: hand to the operator's left -> the robot steps / turns to ITS right.

One hand, SWIPE (HandTrack):
  IDLE   -> the hand is raised, CLOSED (fingers together, or a fist) and still for still_s         -> READY
  READY  -> it moves sideways >= swipe_min shoulder widths within swipe_s, mostly horizontal       -> side step, REARM
  REARM  -> everything is ignored until the hand is back near its start and still, or lowered / out of view
            (so bringing the hand back is never read as a swipe the other way)
Two hands: both READY, then both down -> SIT, both up -> STAND (one hand alone up / down is nothing: that is just
  raising or lowering the hand).
One hand, SIGN held still for sign_s: index finger alone pointing up -> FORWARD (come to me), down -> BACK, to a side
  -> turn to that side; V (index + middle finger) -> FOLLOW. One command per sign: take the sign away to repeat it.
STOP: a raised OPEN hand (all fingers spread) for open_s. It wins over everything.
Hand positions are measured from the middle of the shoulders in shoulder widths: the distance to the robot and the
camera shake of the walking robot cancel out.
"""
import math
from collections import deque

import numpy as np

CLOSED, OPEN, POINT, V_SIGN = "CLOSED", "OPEN", "POINT", "V"
USER_LEFT, USER_RIGHT, STOP = "USER_LEFT", "USER_RIGHT", "STOP"
FORWARD, BACK, TURN_LEFT, TURN_RIGHT = "FORWARD", "BACK", "TURN_LEFT", "TURN_RIGHT"      # LEFT / RIGHT: the operator's
SIT, STAND, FOLLOW = "SIT", "STAND", "FOLLOW"
SIGNS = {"POINT_UP": FORWARD, "POINT_DOWN": BACK, "POINT_LEFT": TURN_LEFT, "POINT_RIGHT": TURN_RIGHT, V_SIGN: FOLLOW}


def hand_shape(pts):
    """21 MediaPipe hand landmarks (metric 3D) -> CLOSED, OPEN, POINT, V_SIGN or None (not clear). Thumb not used."""
    p = np.asarray(pts, float)
    wrist, dirs = p[0], {}
    for k, (mcp, pip, tip) in enumerate(((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))):
        if np.linalg.norm(p[tip] - wrist) > 1.15 * np.linalg.norm(p[pip] - wrist):          # finger stretched
            v = p[tip] - p[mcp]
            dirs[k] = v / (np.linalg.norm(v) + 1e-9)
    if len(dirs) < 4:
        return {(): CLOSED, (0,): POINT, (0, 1): V_SIGN}.get(tuple(dirs))                   # (): fist
    fan = math.degrees(math.acos(float(np.clip(dirs[0] @ dirs[3], -1, 1))))                 # index to little finger
    return OPEN if fan >= 28 else CLOSED if fan <= 20 else None


def point_dir(px, tol_deg=30):
    """picture landmarks of a POINT hand -> POINT_UP / DOWN / LEFT / RIGHT (the operator's left / right) or None"""
    v = np.asarray(px[8], float) - np.asarray(px[5], float)
    a = math.degrees(math.atan2(-v[1], v[0]))                # 0 = picture right = the operator's left, 90 = up
    for name, want in (("POINT_LEFT", 0), ("POINT_UP", 90), ("POINT_RIGHT", 180), ("POINT_DOWN", -90)):
        if abs((a - want + 180) % 360 - 180) <= tol_deg:
            return name
    return None


class HandParams:
    def __init__(self, still_s=0.3, still_move=0.18, ready_keep_s=0.35, swipe_min=0.6, swipe_s=0.9, max_slope=0.6,
                 back_near=0.4, lost_s=0.5, open_s=0.2, jump=1.6,
                 vert_min=0.4, both_s=0.6, sign_s=0.45, sign_off_s=0.4):
        self.still_s, self.still_move, self.ready_keep_s = still_s, still_move, ready_keep_s
        self.swipe_min, self.swipe_s, self.max_slope = swipe_min, swipe_s, max_slope
        self.back_near, self.lost_s, self.open_s, self.jump = back_near, lost_s, open_s, jump
        self.vert_min, self.both_s, self.sign_s, self.sign_off_s = vert_min, both_s, sign_s, sign_off_s


class HandTrack:
    """One hand. update(now, pos, shape): pos = (x, y) in shoulder widths, or None when not raised / not seen."""

    def __init__(self, params=None):
        self.p = params or HandParams()
        self.reset()

    def reset(self):
        self.state, self.hist = "IDLE", deque()            # hist: (t, x, y, shape)
        self.anchor, self.t_anchor, self.t_seen, self.t_open = None, None, None, None
        self.fired, self.t_fired = None, 0.0               # sign already used, last time it was seen

    def _still(self, now):
        """the hand stayed within still_move for the last still_s"""
        w = [h for h in self.hist if now - h[0] <= self.p.still_s + 1e-6]
        if len(w) < 3 or now - w[0][0] < 0.7 * self.p.still_s:
            return None
        xs, ys = [h[1] for h in w], [h[2] for h in w]
        if max(xs) - min(xs) > self.p.still_move or max(ys) - min(ys) > self.p.still_move:
            return None
        return w

    def _sign(self, now, shape):
        """the same sign for sign_s on a still hand -> its command, once"""
        if self.fired and shape == self.fired:
            self.t_fired = now
        elif self.fired and now - self.t_fired > self.p.sign_off_s:
            self.fired = None
        if shape not in SIGNS or shape == self.fired:
            return None
        w = [h for h in self.hist if now - h[0] <= self.p.sign_s + 1e-6]
        n = sum(h[3] == shape for h in w)
        if len(w) < 4 or now - w[0][0] < 0.75 * self.p.sign_s or n < 0.8 * len(w):
            return None
        if any(max(h[i] for h in w) - min(h[i] for h in w) > 1.5 * self.p.still_move for i in (1, 2)):
            return None
        self.fired, self.t_fired, self.state = shape, now, "IDLE"
        return SIGNS[shape]

    def update(self, now, pos, shape):
        p = self.p
        if pos is None:
            self.t_open = None
            if self.t_seen is not None and now - self.t_seen > p.lost_s:
                self.reset()
            return None
        if self.hist and math.hypot(pos[0] - self.hist[-1][1], pos[1] - self.hist[-1][2]) > p.jump:
            self.reset()                                   # another person / a wrong detection, not a hand movement
        self.t_seen = now
        self.hist.append((now, pos[0], pos[1], shape))
        while now - self.hist[0][0] > 1.5:
            self.hist.popleft()

        if shape == OPEN:
            self.t_open = now if self.t_open is None else self.t_open
            if now - self.t_open >= p.open_s:
                self.state, self.anchor = "REARM", None    # after a stop: lower or close the hand and hold it still
                return STOP
            return None
        if shape is not None:
            self.t_open = None
        if self.state != "REARM":
            sign = self._sign(now, shape)
            if sign:
                return sign

        still = self._still(now)
        if self.state == "REARM":
            if still and (self.anchor is None or abs(pos[0] - self.anchor[0]) <= p.back_near):
                self.state = "IDLE"
            else:
                return None
        if self.state == "IDLE":
            if still:
                n_closed = sum(h[3] == CLOSED for h in still)
                if n_closed >= max(2, 0.5 * len(still)):
                    self.state, self.anchor, self.t_anchor = "READY", pos, now
            return None
        # READY: one frame of blur (shape None) during the movement does not matter, the shape was checked before
        if still:
            self.anchor, self.t_anchor = pos, now
            return None
        dx, dy, dt = pos[0] - self.anchor[0], pos[1] - self.anchor[1], now - self.t_anchor
        if abs(dx) >= p.swipe_min and abs(dy) <= p.max_slope * abs(dx) and dt <= p.swipe_s:
            self.state = "REARM"
            return USER_LEFT if dx > 0 else USER_RIGHT     # picture right = the operator's left
        if abs(dy) >= p.vert_min and abs(dx) <= p.max_slope * abs(dy) and dt <= p.swipe_s:
            self.state = "REARM"
            return "DOWN" if dy > 0 else "UP"              # only a command when both hands do it (Gestures)
        if dt > p.swipe_s + p.ready_keep_s:
            self.state = "IDLE"
        return None


class Gestures:
    """Both hands. update(now, {"L": (pos, shape), "R": ...}) -> one command (STOP, USER_LEFT, FORWARD ...) or None."""

    def __init__(self, params=None):
        self.p = params or HandParams()
        self.hands = {"L": HandTrack(self.p), "R": HandTrack(self.p)}
        self.vert = {}                                     # hand -> ("UP" / "DOWN", time)

    def update(self, now, obs):
        ev = {k: h.update(now, *obs.get(k, (None, None))) for k, h in self.hands.items()}
        if STOP in ev.values():
            self.vert = {}
            return STOP
        for k, e in ev.items():
            if e in ("UP", "DOWN"):
                self.vert[k] = (e, now)
        self.vert = {k: v for k, v in self.vert.items() if now - v[1] <= self.p.both_s}
        if len(self.vert) == 2:
            (a, _), (b, _) = self.vert.values()
            self.vert = {}
            if a == b:
                return SIT if a == "DOWN" else STAND
        got = {e for e in ev.values() if e and e not in ("UP", "DOWN")}
        return got.pop() if len(got) == 1 else None        # both hands say different things: not a command

    def reset(self):
        self.vert = {}
        for h in self.hands.values():
            h.reset()


class Step:
    """One finite movement (step to a side / forward / back, or a turn).
    tick() -> (vx, vy, wz) to send now, or None when there is nothing to do (finished: self.result)."""

    MAX_SPEED, MIN_TIME = 0.5, 4.0      # m/s; s before a slow movement is given up

    def __init__(self, step_m=0.3, speed=0.4, turn_deg=30, turn_speed=0.8, invert=False):
        self.step_m, self.speed = min(step_m, 0.6), min(speed, self.MAX_SPEED)
        self.turn, self.turn_speed = math.radians(min(turn_deg, 90)), min(turn_speed, 1.0)
        self.sign = -1 if invert else 1
        self.active, self.result, self.moved, self.cmd = False, None, 0.0, (0.0, 0.0, 0.0)

    def start(self, gesture, now, pose):
        """pose = (x, y, yaw, t) of the robot odometry or None"""
        v, w = self.speed, self.turn_speed                 # ROS signs: + y = robot's left, + yaw = turn left
        self.cmd = {FORWARD: (v, 0.0, 0.0), BACK: (-v, 0.0, 0.0),
                    USER_LEFT: (0.0, -v * self.sign, 0.0), USER_RIGHT: (0.0, v * self.sign, 0.0),
                    TURN_LEFT: (0.0, 0.0, -w * self.sign), TURN_RIGHT: (0.0, 0.0, w * self.sign)}[gesture]
        self.turning = self.cmd[2] != 0
        self.t0, self.pose0, self.active, self.result, self.moved = now, pose, True, None, 0.0

    def stop(self, why):
        if self.active:
            self.active, self.result = False, why

    def describe(self):
        vx, vy, wz = self.cmd
        if self.turning:
            return "turns to its %s %.0f deg" % ("LEFT" if wz > 0 else "RIGHT", math.degrees(self.turn))
        return "steps %s %.2f m" % ("FORWARD" if vx > 0 else "BACK" if vx < 0 else
                                    "to its LEFT" if vy > 0 else "to its RIGHT", self.step_m)

    def progress(self):
        return "%.0f deg" % math.degrees(self.moved) if self.turning else "%.2f m" % self.moved

    def tick(self, now, pose, video_age):
        if not self.active:
            return None
        if video_age > 0.6:                                # the operator's STOP hand could not be seen any more
            self.stop("no camera picture")
            return None
        goal, rate, early = ((self.turn, self.turn_speed, 0.06) if self.turning else (self.step_m, self.speed, 0.03))
        fresh = pose is not None and self.pose0 is not None and now - pose[3] < 0.5
        t, t_nominal = now - self.t0, goal / rate
        if fresh:
            yaw0 = self.pose0[2]
            if self.turning:
                d = (pose[2] - yaw0 + math.pi) % (2 * math.pi) - math.pi
                self.moved = d * math.copysign(1, self.cmd[2])
            else:
                dx, dy = pose[0] - self.pose0[0], pose[1] - self.pose0[1]
                fwd, left = math.cos(yaw0) * dx + math.sin(yaw0) * dy, -math.sin(yaw0) * dx + math.cos(yaw0) * dy
                self.moved = (fwd * self.cmd[0] + left * self.cmd[1]) / rate
            if self.moved >= goal - early:                 # it rolls out a little after the stop
                self.stop("done")
            elif t > max(2.0 * t_nominal, self.MIN_TIME):
                self.stop("time limit (blocked?)")
        elif t >= t_nominal:
            self.stop("done (by time, no odometry)")
        return self.cmd if self.active else None


class Follow:
    """Follow the operator and keep the distance there was at the sign (at least min_dist). Turns towards the person,
    walks forward when the person goes away, stands still when the person comes closer: it never walks backwards
    (nothing looks behind the robot). Person out of the picture: stop at once, end after lost_s."""

    V_WALK = 0.3        # m/s; 2026-12-31 on the robot: at 0.2 it hardly moves with the avoidance on, at 0.3 it walks

    def __init__(self, vmax=0.4, min_dist=1.5, wmax=0.8, dead_m=0.25, accel=0.8, lost_s=2.0, stale_s=0.6, blocked_s=3.0,
                 give_up_s=15.0):
        self.vmax, self.min_dist, self.wmax, self.dead_m = min(vmax, 0.6), min_dist, wmax, dead_m
        self.accel, self.lost_s, self.stale_s = accel, lost_s, stale_s
        self.blocked_s, self.give_up_s, self.blocked = blocked_s, give_up_s, False
        self.active, self.result, self.d = False, None, None

    def start(self, now, person):
        self.active, self.result, self.v, self.t_tick, self.walking = True, None, 0.0, now, False
        self.target = max(self.min_dist, person["dist"])
        self.recent = deque([person["dist"]], maxlen=5)
        self.blocked, self.t_prog, self.p_prog = False, now, None
        self._take(now, person)

    def stop(self, why):
        if self.active:
            self.active, self.result, self.v = False, why, 0.0

    def _take(self, now, person):
        self.last, self.t_seen = person, now
        self.recent.append(person["dist"])
        self.d = float(np.median(self.recent))

    def update(self, now, person):
        """every analysed picture; person = {"bearing" (rad, + = right), "dist" (m), "cx", "scale" (pixels)} or None"""
        if not self.active or person is None:
            return
        jump = abs(person["cx"] - self.last["cx"]) > 1.2 * max(person["scale"], self.last["scale"])
        if jump or not 1 / 1.6 < person["dist"] / self.d < 1.6:
            return                                         # somebody else: do not follow them
        self._take(now, person)

    def _progress(self, now, pose):
        """blocked: walking forward is commanded, but the odometry does not move (avoidance in front of an obstacle)"""
        if pose is None or now - pose[3] > 0.5:
            return
        if self.v < 0.08 or self.p_prog is None or math.hypot(pose[0] - self.p_prog[0], pose[1] - self.p_prog[1]) > 0.12:
            self.t_prog, self.p_prog, self.blocked = now, pose, False
        elif now - self.t_prog > self.give_up_s:
            self.stop("blocked by an obstacle")
        elif now - self.t_prog > self.blocked_s:
            self.blocked = True

    def tick(self, now, video_age, pose=None):
        """pose = (x, y, yaw, t) of the robot odometry or None -> (vx, vy, wz) or None (not following)"""
        if not self.active:
            return None
        gone = now - self.t_seen
        if gone > self.lost_s:
            self.stop("person lost")
            return None
        dt, self.t_tick = min(0.2, now - self.t_tick), now
        if gone > self.stale_s or video_age > self.stale_s:
            self.v = 0.0
            return 0.0, 0.0, 0.0
        b, err = self.last["bearing"], self.d - self.target
        self.walking = err > (0.1 if self.walking else self.dead_m) and abs(b) < math.radians(25)     # far aside: turn first
        want = min(self.vmax, max(self.V_WALK, 0.8 * err)) if self.walking else 0.0
        self.v = min(want, self.v + self.accel * dt)       # start softly, slow down at once
        wz = 0.0 if abs(b) < math.radians(5) else -math.copysign(min(self.wmax, max(0.25, 1.2 * abs(b))), b)
        self._progress(now, pose)
        return (self.v, 0.0, wz) if self.active else None
