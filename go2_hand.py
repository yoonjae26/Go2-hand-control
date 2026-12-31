"""Command the Go2 with hand gestures, seen by the robot's own front camera (laptop on the Go2 WiFi, WebRTC).

  .venv\\Scripts\\python go2_hand.py --webcam 0          no robot: laptop camera, a simulated robot (try this first)
  .venv\\Scripts\\python go2_hand.py --video clip.mp4    no robot: a recorded clip
  .venv\\Scripts\\python go2_hand.py --dry-run           robot camera, NO motion command is sent
  .venv\\Scripts\\python go2_hand.py                     robot camera, the robot moves (after you press g)
  .venv\\Scripts\\python go2_hand.py --release         only give the steering back to the remote (after a crash)
  options: --step 0.3 (m per command, max 0.6)  --speed 0.4 (m/s, max 0.5)  --turn 30 (deg per command)
           --follow-speed 0.4 (m/s, max 0.6)  --invert (swap left / right)  --hfov 100 (camera angle, for distances)
           --no-avoid (WITHOUT the obstacle avoidance of the Go2)  --ip 192.168.12.1  --no-window

Stand 2 - 3 m in front of the robot, facing it, shoulders and hand in the picture:
  SWIPE   one hand, fingers TOGETHER (or a fist), hold still ~0.3 s -> READY (short beep), then
            swipe to YOUR left / right      robot steps the way your hand went (your left = ITS right)
          bring the hand back to the start (or lower it) before the next swipe
  POINT   index finger alone, hold still ~0.6 s
            up = come one step to me   down = one step back   to a side = turn 30 deg to that side
  V       index + middle finger, hold still ~0.6 s = FOLLOW ME, at the distance there is now (at least 1.5 m).
          Show it from about 2 m or nearer: a small V in the picture is read as a fist (no command)
  BOTH HANDS closed, hold still (READY), then both down = SIT, both up = STAND
  OPEN hand, fingers spread = STOP (also ends the following; every other gesture is ignored while it follows)
One command = one movement, then the robot stops by itself. Commands are ignored while it is moving.
Following: walk slowly. It never walks backwards, stops when it does not see you and ends after 2 s. With your back to
the robot raise the open hand above the shoulder or out to the side, where the camera can see it.

Keys (this console or the picture window): g hand control on / off (OFF at start)   space stop + off   x quit
      test keys, same movement as the gesture: d one step to the ROBOT's right   a to its left   w forward   s back
      + / - speed of the steps, 0.05 m/s at a time (0.2 to 0.5)
OBSTACLES: the Go2's own avoidance is switched on with g; without it the hand control does not start. It holds the robot
back in front of an obstacle, it does not walk around. THE STICKS OF THE REMOTE DO NOT STEER while the hand control is
on; g, space and x give them back.
SAFETY: hold the Unitree remote and check first, in the lab, that its damping (L2+B) works while the hand control is on.
Low, thin, glass and hanging things, kerbs and holes may not be seen. The robot must be standing in normal sport mode.
Close the Unitree Go app first (the robot accepts one client).
Log: logs/<time>.csv (state, gestures, commands), logs/<time>_hands.csv (hands seen in every picture),
     logs/<time>_motion.csv (commanded speed and odometry while it moves)
"""
import argparse
import asyncio
import math
import os
import sys
import threading
import time

import cv2

from avoid import AvoidRobot
from hand_core import BACK, FOLLOW, FORWARD, SIT, STAND, STOP, USER_LEFT, USER_RIGHT, Follow, Gestures, Step
from vision import Vision

HERE = os.path.dirname(os.path.abspath(__file__))
NEAR_M = 1.0                   # never walk forward closer than this to the operator


class Seer(threading.Thread):
    """Always works on the newest picture (never a queue): put() from the camera, events out through on_event(event)."""

    def __init__(self, on_event, on_key, status, window=True, on_person=None, hfov=100.0,
                 trace=None):
        super().__init__(daemon=True)
        self.trace = trace                                         # file: what was seen in every picture
        self.on_event, self.on_key, self.status, self.window = on_event, on_key, status, window
        self.on_person, self.hfov = on_person, hfov
        self.cv, self.frame, self.closing = threading.Condition(), None, False
        self.t_result, self.fps, self.error = 0.0, 0.0, None       # t_result: arrival time of the last picture analysed
        self.states = {}

    def put(self, bgr, t=None):
        with self.cv:
            self.frame = (bgr, time.monotonic() if t is None else t)
            self.cv.notify()

    def close(self):
        with self.cv:
            self.closing = True
            self.cv.notify()
        self.join(3)

    def run(self):
        try:
            self._run()
        except Exception as e:                                     # noqa: BLE001 - reported by the main loop
            self.error = f"{type(e).__name__}: {e}"

    def _run(self):
        vision, gest, last = Vision(hfov_deg=self.hfov), Gestures(), None
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.frame is not None or self.closing, 0.5)
                if self.closing:
                    break
                item, self.frame = self.frame, None
            if item is None:
                continue
            bgr, t = item
            obs, draw = vision(bgr)
            ev = gest.update(t, obs)
            states = {k: h.state for k, h in gest.hands.items()}
            if self.trace:
                cells = [f"{time.time():.2f}", ev or "", f"{draw['person']['dist']:.2f}" if draw else ""]
                for k in ("L", "R"):
                    pos, shape = obs.get(k, (None, None))
                    cells += [states[k], shape or "", *((f"{pos[0]:.2f}", f"{pos[1]:.2f}") if pos is not None else ("", ""))]
                self.trace.write(",".join(cells) + "\n")
            if any(states[k] == "READY" and self.states.get(k) == "IDLE" for k in states):
                self.beep(1200, 60)
            self.states, self.t_result = states, t
            now = time.monotonic()
            if last:
                self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - last)
            last = now
            if self.on_person:
                self.on_person(draw.get("person"), t)
            if ev:
                self.on_event(ev, t)
            if self.window:
                self.show(bgr, obs, draw)
        if self.window:
            cv2.destroyAllWindows()

    @staticmethod
    def beep(freq, ms):
        def go():
            try:
                import winsound
                winsound.Beep(freq, ms)
            except (ImportError, RuntimeError):
                pass
        threading.Thread(target=go, daemon=True).start()

    def show(self, bgr, obs, draw):
        im = bgr.copy()
        if draw:
            x0, y0, x1, y1 = (int(v) for v in draw["box"])
            cv2.rectangle(im, (x0, y0), (x1, y1), (160, 160, 160), 1)
            for k, h in draw["hands"].items():
                col = (0, 0, 255) if h["shape"] == "OPEN" else (0, 220, 0) if self.states[k] == "READY" else (0, 200, 255)
                x, y = (int(v) for v in h["wrist"])
                cv2.circle(im, (x, y), 8, col, -1)
                for p in ([] if h["px"] is None else h["px"]):
                    cv2.circle(im, (int(p[0]), int(p[1])), 2, col, -1)
                cv2.putText(im, f"{h['shape'] or 'hand not clear'} {self.states[k]}", (x + 12, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        text, col = self.status()
        cv2.rectangle(im, (0, 0), (im.shape[1], 30), (30, 30, 30), -1)
        cv2.putText(im, f"{text}   {self.fps:.0f} fps" +
                    (f"   {draw['person']['dist']:.1f} m" if draw else "   no person"), (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imshow("Go2 hand control", im)
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            self.on_key(chr(k).lower())


class SimRobot:
    """Stands in for the robot with --webcam / --video: integrates the commands."""

    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.t, self.v = None, (0.0, 0.0, 0.0)

    def move(self, vx, vy, wz):
        self._go()
        self.v = (vx, vy, wz)

    async def call(self, name, parameter=None, timeout=5):
        self._go()
        self.v = (0.0, 0.0, 0.0)
        return 0

    def _go(self):
        now = time.monotonic()
        if self.t is not None:
            dt, c, n = now - self.t, math.cos(self.yaw), math.sin(self.yaw)
            self.x += (self.v[0] * c - self.v[1] * n) * dt
            self.y += (self.v[0] * n + self.v[1] * c) * dt
            self.yaw += self.v[2] * dt
        self.t = now

    def pose(self):
        self._go()
        return self.x, self.y, self.yaw, self.t


class Control:
    """Owns every motion command. on = hand control enabled; dry = decide and show, send nothing."""

    def __init__(self, robot, get_pose, step, dry, csv, follow=None):
        self.robot, self.get_pose, self.step, self.dry, self.csv = robot, get_pose, step, dry, csv
        self.on, self.text, self.quit, self.t_move = False, "", False, 0.0
        self.follow, self.sitting, self.t_busy = follow or Follow(), False, 0.0
        self.person, self.t_person, self.t_nonzero = None, 0.0, 0.0
        self.avoid = robot if hasattr(robot, "enable") else None   # AvoidRobot
        self.said_blocked = False
        self.dry_sim = SimRobot() if dry else None                 # dry run: a movement takes as long as a real one
        self.motion = None                                         # file: commanded speed and odometry
        self.running = None                                        # "step" / "follow" until its StopMove is sent

    def status(self):
        if not self.on:
            return "HAND CONTROL OFF (press g)", (200, 200, 200)
        if self.follow.blocked and self.follow.active:
            return "BLOCKED by an obstacle", (0, 0, 255)
        return ("DRY RUN " if self.dry else "") + (self.text or "ready"), (0, 220, 0) if not (self.step.active or self.follow.active) else (0, 200, 255)

    def say(self, text):
        self.text = text
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)
        self.csv.write(f"{time.time():.2f},{int(self.on)},{text.replace(',', ';')},{self.step.moved:.3f}\n")
        self.csv.flush()

    def skip(self, ev, why):
        """a gesture that was recognised but not carried out: log only, the text in the picture stays"""
        print(f"{time.strftime('%H:%M:%S')}   ({ev} not carried out: {why})", flush=True)
        self.csv.write(f"{time.time():.2f},{int(self.on)},skipped {ev}: {why},\n")
        self.csv.flush()

    async def halt(self):
        if self.dry:
            self.dry_sim.move(0.0, 0.0, 0.0)
            return
        for _ in range(3):                                         # StopMove without waiting long for the replies
            try:
                r = await self.robot.call("StopMove", timeout=0.4)
            except Exception as e:                                 # noqa: BLE001 - connection lost: Move decays by itself
                r = f"{type(e).__name__}: {e}"
            if r == 0:
                return
        self.say(f"StopMove not confirmed ({r}): use the remote")

    def cancel(self, why):
        """the caller sends the StopMove"""
        self.step.stop(why)
        self.follow.stop(why)
        self.running = None

    def seen(self, person, t_frame):
        """every analysed picture"""
        if person is not None:
            self.person, self.t_person = person, t_frame
        self.follow.update(t_frame, person)
        if self.step.active and self.step.cmd[0] > 0 and person is not None and person["dist"] < NEAR_M - 0.1:
            self.step.stop("operator too close")

    async def posture(self, ev):
        if ev == SIT and self.sitting:
            return
        names = ["Sit"] if ev == SIT else ["RiseSit"] if self.sitting else ["StandUp", "BalanceStand"]
        self.say("robot " + ("sits down" if ev == SIT else "stands up"))
        for n in names:
            try:
                r = 0 if self.dry else await self.robot.call(n, timeout=4)
            except Exception as e:                                 # noqa: BLE001
                r = f"{type(e).__name__}: {e}"
            if r != 0:                                             # posture unknown: keep the old state
                self.say(f"{n} not confirmed ({r})")
                return
        self.sitting, self.t_busy = ev == SIT, time.monotonic() + 2.0     # let it finish before the next command

    async def key(self, k):
        if k in ("x", "\x1b", "\x03"):
            self.quit = True
        elif k == "g" and not self.on:
            await self.turn_on()
        elif k in ("g", " "):
            await self.turn_off("hand control OFF" if k == "g" else "STOP (key), hand control OFF")
        elif k in "+=-_" and not self.step.active:
            self.step.speed = round(min(self.step.MAX_SPEED, max(0.2, self.step.speed + (0.05 if k in "+=" else -0.05))), 2)
            self.say(f"step speed {self.step.speed:.2f} m/s")
        elif k in "adws" and self.on and not self.running:         # movement test without the gesture recognition
            right = USER_RIGHT if self.step.sign < 0 else USER_LEFT
            left = USER_LEFT if self.step.sign < 0 else USER_RIGHT
            await self.event({"d": right, "a": left, "w": FORWARD, "s": BACK}[k], time.monotonic())

    async def turn_on(self):
        note = ""
        if self.avoid and self.dry:                                # read only
            s = await self.avoid.switched_on()
            note = ", obstacle avoidance " + ("does NOT answer" if s is None else f"answers (now {'on' if s else 'off'})")
        elif self.avoid:
            why = await self.avoid.enable()
            if why:
                return self.say(f"hand control stays OFF: {why}. --no-avoid works without it")
            note = ", obstacle avoidance ON, the remote sticks do not steer"
        self.on = True
        self.say("hand control ON" + note)
        if self.avoid and not self.avoid.lidar_ok():
            self.say("WARNING: no sign of life from the Go2 LiDAR: test the avoidance with a box before you trust it")

    async def turn_off(self, text):
        self.on = False
        self.cancel("hand control off")
        await self.halt()
        self.say(text)
        await self.release()

    async def release(self):
        if self.avoid and not self.dry and not await self.avoid.release():
            self.say("THE REMOTE STICKS MAY STILL NOT STEER: not confirmed. Run go2_hand.py --release")

    async def may_move(self):
        """the avoidance must be on at the moment a movement starts (sitting down or the app may have switched it off)"""
        if not self.avoid or self.dry or await self.avoid.ready():
            return True
        why = await self.avoid.enable()
        if why:
            self.say(f"no movement: {why}")
        return why is None

    async def event(self, ev, t_frame):
        now = time.monotonic()
        if not self.on:                                            # off: the remote drives, send nothing
            return
        if ev == STOP:
            if self.step.active or self.follow.active or not self.text.startswith("STOP"):
                self.cancel("hand")
                if not self.sitting:                               # sitting: nothing of ours moves
                    await self.halt()
                self.say("STOP (open hand)")
            return
        # an old picture is not a command; while something runs only STOP counts
        if self.step.active or self.follow.active or now < self.t_busy:
            return self.skip(ev, "the robot is still moving")
        if now - t_frame > 0.6:
            return self.skip(ev, "old picture")
        if ev in (SIT, STAND):
            return await self.posture(ev)
        if self.sitting:
            return self.say(f"{ev} ignored: the robot sits (both hands up = stand)")
        if not await self.may_move():
            return
        now = time.monotonic()
        p = self.person if now - self.t_person < 0.6 else None
        if ev == FOLLOW:
            if p is None:
                return self.say("FOLLOW ignored: operator not seen")
            self.follow.start(now, p)
            self.running = "follow"
            self.say(f"FOLLOWING, distance {self.follow.target:.1f} m (open hand = stop)")
        else:
            if ev == FORWARD and (p is None or p["dist"] - self.step.step_m < NEAR_M):
                return self.say("FORWARD ignored: " + ("operator not seen" if p is None else
                                                       f"you are only {p['dist']:.1f} m away"))
            self.step.start(ev, now, self.dry_sim.pose() if self.dry else self.get_pose())
            self.running = "step"
            self.say(f"{ev} -> robot {self.step.describe()}")
        Seer.beep(900, 120)

    async def tick(self, video_age):
        now = time.monotonic()
        if self.running and self.avoid and not self.dry and self.avoid.state is False:
            self.cancel("avoidance off")
            await self.halt()
            self.say("STOP: the obstacle avoidance was switched off")
            return
        cmd = self.step.tick(now, self.dry_sim.pose() if self.dry else self.get_pose(), video_age) if self.running == "step" else self.follow.tick(now, video_age, self.get_pose())
        if self.follow.blocked != self.said_blocked:
            self.said_blocked = self.follow.blocked
            if self.said_blocked:
                self.say("BLOCKED: the robot does not get ahead (obstacle?), clear the way or lead it around")
                Seer.beep(400, 400)
        if cmd is not None:
            if any(cmd):
                self.t_nonzero = now
            if self.motion:
                p = self.get_pose() or ("", "", "", now)
                self.motion.write(f"{time.time():.2f},{cmd[0]:.2f},{cmd[1]:.2f},{cmd[2]:.2f},{p[0]},{p[1]},{p[2]},{now - p[3]:.2f}\n")
            # Move at 10 Hz (it decays without a refresh); standing still while following: a few zeros, then silence
            if now - self.t_move >= 0.09 and now - self.t_nonzero < 0.5 and not self.dry:
                self.robot.move(*cmd)
                self.t_move = now
            elif self.dry:
                self.dry_sim.move(*cmd)
        elif self.running == "step":                               # also when it was ended outside of tick()
            self.running = None
            await self.halt()
            self.say(f"movement finished: {self.step.result}, {self.step.progress()}")
        elif self.running == "follow":
            self.running = None
            await self.halt()
            self.say(f"following ended: {self.follow.result}")


async def connect(ip, key, tries=5):
    """WebRTC connection with retries. 2026-12-31: every second or third attempt gets no answer from the robot, cause
    unknown (a good one takes 1 s); the next attempt then works. Only the laptop address in the robot's network is
    offered (not hotspot, Tailscale ...): cleaner, but it did not cure the failures."""
    import aioice.ice as ice
    from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
    every, net = getattr(ice.get_host_addresses, "every", ice.get_host_addresses), ip.rsplit(".", 1)[0] + "."
    if not any(x.startswith(net) for x in every(use_ipv4=True, use_ipv6=False)):
        sys.exit(f"this laptop has no {net}x address: connect it to the WiFi of the Go2 first")

    def same_net(**kw):
        return [x for x in every(**kw) if x.startswith(net)]
    same_net.every = every
    ice.get_host_addresses = same_net
    why = ""
    for i in range(tries):
        conn = (UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=key) if ip == "192.168.12.1"
                else UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=ip, aes_128_key=key))
        try:
            await asyncio.wait_for(conn.connect(), 6)
            return conn
        except Exception as e:                                     # noqa: BLE001 - every kind of failure is retried
            why = type(e).__name__
        try:
            await asyncio.wait_for(conn.disconnect(), 3)
        except Exception:                                          # noqa: BLE001
            pass
        print(f"no connection ({why}), attempt {i + 1} of {tries}", flush=True)
        await asyncio.sleep(3)
    sys.exit(f"NOT CONNECTED ({why}): close the Unitree Go app on every phone, wait 20 s, try again")


async def run(a):
    loop, q = asyncio.get_running_loop(), asyncio.Queue()
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    csv = open(os.path.join(HERE, "logs", time.strftime("%Y%m%d_%H%M%S") + ".csv"), "w", encoding="utf-8")
    csv.write("t,on,what,moved_m\n")
    trace = open(csv.name[:-4] + "_hands.csv", "w", encoding="utf-8")
    trace.write("t,event,dist,L_state,L_shape,L_x,L_y,R_state,R_shape,R_x,R_y\n")
    motion = open(csv.name[:-4] + "_motion.csv", "w", encoding="utf-8")
    motion.write("t,cmd_vx,cmd_vy,cmd_wz,x,y,yaw,pose_age\n")
    sim, conn, pose = a.webcam is not None or a.video, None, {"p": None}
    step = Step(a.step, a.speed, a.turn, invert=a.invert)
    follow = Follow(a.follow_speed)

    def post(kind):
        return lambda *v: loop.call_soon_threadsafe(q.put_nowait, (kind, *v))

    if sim:
        robot = SimRobot()
        ctl = Control(robot, robot.pose, step, False, csv, follow)
        print("SIMULATION: no robot is connected")
    else:
        import go2_link as G
        from unitree_webrtc_connect.constants import RTC_TOPIC
        key = G.aes_key(a.aes_key)
        if not key:
            sys.exit("no AES key: put GO2_AES_KEY=... in the file .env (see README.md)")
        conn = await connect(a.ip, key)

        def on_state(msg):
            d = msg.get("data", {})
            p, rpy = d.get("position"), (d.get("imu_state") or {}).get("rpy")
            if p and rpy:
                pose["p"] = (p[0], p[1], rpy[2], time.monotonic())
        conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], on_state)
        robot = G.Robot(conn)
        if not a.no_avoid or a.release:
            robot = AvoidRobot(robot, conn.datachannel.pub_sub)
        if a.release:
            ok = await robot.release(force=True)
            print("the remote steers again" if ok else "NOT confirmed: switch the robot off and on")
            csv.close()
            return await conn.disconnect()
        if not a.no_avoid:
            conn.datachannel.pub_sub.subscribe(RTC_TOPIC["MULTIPLE_STATE"], robot.on_multiple_state)
            conn.datachannel.pub_sub.subscribe(RTC_TOPIC["ULIDAR_STATE"], robot.on_lidar_state)
        else:
            print("WARNING --no-avoid: the robot does NOT stop for obstacles")
        ctl = Control(robot, lambda: pose["p"], step, a.dry_run, csv, follow)
        ctl.say(f"step {step.step_m:.2f} m at {step.speed:.2f} m/s")
        print(f"robot connected ({a.ip})" + (", DRY RUN: no motion command is sent" if a.dry_run else ""))

    ctl.motion = motion
    seer = Seer(post("event"), post("key"), ctl.status, not a.no_window, post("person"), a.hfov, trace)
    seer.start()
    ended = threading.Event()
    if sim:
        def grab():
            cap = cv2.VideoCapture(a.video if a.video else a.webcam)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            while not ended.is_set():
                ok, im = cap.read()
                if not ok:
                    break
                seer.put(im)
                if a.video:
                    time.sleep(1 / fps)
            cap.release()
            time.sleep(1.0)
            ended.set()
        threading.Thread(target=grab, daemon=True).start()
        ctl.on = True
    else:
        async def on_track(track):
            while True:
                fr = await track.recv()
                seer.put(fr.to_ndarray(format="bgr24"))
        conn.video.add_track_callback(on_track)
        conn.video.switchVideoChannel(True)

    print(__doc__.split("Keys")[1].split("OBSTACLES")[0].join(["Keys", ""]))
    if sys.platform == "win32" and sys.stdin.isatty():
        import msvcrt

        def keys():
            while True:
                post("key")(msvcrt.getwch().lower())
        threading.Thread(target=keys, daemon=True).start()
    t_start, warned = time.monotonic(), False
    try:
        while not ctl.quit and not ended.is_set():
            try:
                kind, *v = await asyncio.wait_for(q.get(), 0.05)
                if kind == "person":
                    ctl.seen(*v)
                else:
                    await (ctl.key(*v) if kind == "key" else ctl.event(*v))
            except asyncio.TimeoutError:
                pass
            if seer.error:
                print("vision stopped:", seer.error)
                break
            age = time.monotonic() - seer.t_result
            if not warned and seer.t_result == 0 and time.monotonic() - t_start > 10:
                warned = True
                print("no camera picture yet (is the Unitree Go app still connected?)")
            await ctl.tick(age)
    finally:
        ctl.cancel("quit")
        await ctl.halt()
        await ctl.release()
        ended.set()
        if conn is not None:
            conn.video.switchVideoChannel(False)
            await asyncio.sleep(0.2)
            await conn.disconnect()
        await asyncio.to_thread(seer.close)
        csv.close()
        trace.close()
        motion.close()
        if sim:
            print(f"simulated robot ended {robot.x:+.2f} m forward, {robot.y:+.2f} m to its left, "
                  f"turned {math.degrees(robot.yaw):+.0f} deg (+ = left)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--webcam", type=int, metavar="N")
    g.add_argument("--video")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--step", type=float, default=0.3)
    ap.add_argument("--speed", type=float, default=0.4)
    ap.add_argument("--turn", type=float, default=30)
    ap.add_argument("--follow-speed", type=float, default=0.4)
    ap.add_argument("--hfov", type=float, default=100.0)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--no-avoid", action="store_true")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--ip", default="192.168.12.1")
    ap.add_argument("--aes-key")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.step, args.speed, args.turn, args.follow_speed)) \
            or not 30 <= args.hfov <= 150:
        ap.error("--step, --speed, --turn and --follow-speed must be positive, --hfov 30 to 150")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass
