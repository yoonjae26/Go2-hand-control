"""Go2's own obstacle avoidance over WebRTC (rt/api/obstacles_avoid/request).

While it is on, movements go through the avoidance service (its Move), which holds the robot back in front of an
obstacle (lab 2026-11-09: it stops, it does not walk around). The service then takes its commands from this program
(USE_REMOTE_COMMAND_FROM_API), so THE STICKS OF THE REMOTE DO NOT STEER until release(). It is therefore only held while
the hand control is on. The firmware senses with the L1 LiDAR in the head: enable() switches it on, because
other programs may have switched it off.
"""
import asyncio
import json
import random
import time

AVOID, LIDAR_SWITCH = "rt/api/obstacles_avoid/request", "rt/utlidar/switch"
SWITCH_SET, SWITCH_GET, MOVE, FROM_API = 1001, 1002, 1003, 1004


class AvoidRobot:
    """Wraps go2_link.Robot (move / call). state: what the robot last said about the switch (True / False / None)."""

    def __init__(self, robot, pub_sub):
        self.robot, self.ps = robot, pub_sub
        self.held, self.before, self.state, self.t_on = False, None, None, 0.0
        self.t_lidar, self.lidar_hz = 0.0, 0.0

    # ---- messages from the robot
    def on_multiple_state(self, msg):
        """rt/multiplestate: somebody (app, remote) may switch the avoidance off while we use it"""
        try:
            d = msg.get("data", msg) if isinstance(msg, dict) else msg
            d = json.loads(d) if isinstance(d, str) else d
            on = bool(d["obstaclesAvoidSwitch"])
        except (KeyError, TypeError, ValueError, AttributeError):
            return
        if time.monotonic() - self.t_on > 1.5:             # older messages can still say "off" right after enable()
            self.state = on

    def on_lidar_state(self, msg):
        try:
            self.lidar_hz, self.t_lidar = float((msg.get("data") or {}).get("cloud_frequency", 0)), time.monotonic()
        except (TypeError, ValueError, AttributeError):
            pass

    def lidar_ok(self):
        return time.monotonic() - self.t_lidar < 5 and self.lidar_hz > 1

    # ---- requests
    async def _ask(self, api, param=None, timeout=1.0):
        """-> (code, data text) or None when there is no answer"""
        try:
            r = await asyncio.wait_for(self.ps.publish_request_new(
                AVOID, {"api_id": api, "parameter": param if param is not None else {}}), timeout)
            d = r.get("data", {})
            return d.get("header", {}).get("status", {}).get("code", -1), d.get("data", "")
        except Exception:                                  # noqa: BLE001 - timeout, connection lost, odd answer
            return None

    async def switched_on(self, timeout=1.0):
        """True / False, None = no answer"""
        r = await self._ask(SWITCH_GET, timeout=timeout)
        try:
            return bool(json.loads(r[1])["enable"]) if r and r[0] == 0 else None
        except (KeyError, TypeError, ValueError):
            return None

    async def enable(self):
        """-> None when the avoidance is on and listens to this program, else the reason"""
        self.ps.publish_without_callback(LIDAR_SWITCH, "on")
        now_on = await self.switched_on()
        if now_on is None:
            return "the obstacle avoidance service does not answer"
        if not self.held:
            self.before = now_on
        for _ in range(4):
            if now_on:
                break
            await self._ask(SWITCH_SET, {"enable": True})
            await asyncio.sleep(0.2)
            now_on = await self.switched_on()
        if not now_on:
            return "the obstacle avoidance could not be switched on"
        self.held = True                                   # from here on release() is needed, whatever the answer is
        r = await self._ask(FROM_API, {"is_remote_commands_from_api": True})
        if not r or r[0] != 0:
            await self.release()
            return f"the obstacle avoidance does not take commands from this program ({r})"
        self.state, self.t_on = True, time.monotonic()
        return None

    async def ready(self):
        """asked right before every movement: still on?"""
        return self.held and self.state is not False and await self.switched_on(0.5) is True

    async def release(self, force=False):
        """sticks of the remote steer again, avoidance switch as before. -> True when the robot confirmed it"""
        if not (self.held or force):
            return True
        for _ in range(4):
            r = await self._ask(FROM_API, {"is_remote_commands_from_api": False}, 0.7)
            if r and r[0] == 0:
                if self.held and self.before is False:
                    await self._ask(SWITCH_SET, {"enable": False}, 0.7)
                self.held = False
                return True
        return False

    # ---- same interface as go2_link.Robot
    def move(self, vx, vy, wz):
        msg = {"header": {"identity": {"id": int(time.time() * 1000) % 2147483648 + random.randint(0, 1000),
                                       "api_id": MOVE}, "policy": {"priority": 0, "noreply": True}},
               "parameter": json.dumps({"x": round(vx, 3), "y": round(vy, 3), "yaw": round(wz, 3), "mode": 0}),
               "binary": []}
        self.ps.publish_without_callback(AVOID, msg)

    async def call(self, name, parameter=None, timeout=5):
        if name == "StopMove" and self.held:
            self.move(0.0, 0.0, 0.0)
        return await self.robot.call(name, parameter, timeout)
