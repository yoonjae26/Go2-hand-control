"""Robot side of the WebRTC connection: AES key, Sport API calls, Move."""
import asyncio
import json
import os
import random
import re
import time

from unitree_webrtc_connect.constants import RTC_TOPIC

HERE = os.path.dirname(os.path.abspath(__file__))
API = {"BalanceStand": 1002, "StopMove": 1003, "StandUp": 1004, "StandDown": 1005, "RecoveryStand": 1006, "Move": 1008,
       "Sit": 1009, "RiseSit": 1010}


def aes_key(given=None):
    """--aes-key, the variable GO2_AES_KEY, .env here, or the .env file whose path is in env_path.txt (never commit)"""
    if given or os.environ.get("GO2_AES_KEY"):
        return (given or os.environ["GO2_AES_KEY"]).strip()
    files, link = [os.path.join(HERE, ".env")], os.path.join(HERE, "env_path.txt")
    if os.path.isfile(link):
        with open(link, encoding="utf-8-sig") as f:
            files.append(f.read().strip())
    for p in files:
        if os.path.isfile(p):
            with open(p, encoding="utf-8-sig", errors="ignore") as f:
                m = re.search(r"^\s*GO2_AES_KEY\s*=\s*([0-9a-fA-F]{32})\s*$", f.read(), re.M)
            if m:
                return m.group(1)
    return None


class Robot:
    def __init__(self, conn):
        self.conn = conn

    async def call(self, name, parameter=None, timeout=5):
        payload = {"api_id": API[name]}
        if parameter is not None:
            payload["parameter"] = parameter
        try:
            r = await asyncio.wait_for(self.conn.datachannel.pub_sub.publish_request_new(RTC_TOPIC["SPORT_MOD"], payload),
                                       timeout)
            return r.get("data", {}).get("header", {}).get("status", {}).get("code", -1)
        except asyncio.TimeoutError:
            return "timeout"

    def move(self, vx, vy, wz):
        """Move without waiting for a reply, like the joystick of the Unitree app"""
        msg = {"header": {"identity": {"id": int(time.time() * 1000) % 2147483648 + random.randint(0, 1000),
                                       "api_id": API["Move"]}, "policy": {"priority": 0, "noreply": True}},
               "parameter": json.dumps({"x": round(vx, 3), "y": round(vy, 3), "z": round(wz, 3)}), "binary": []}
        self.conn.datachannel.pub_sub.publish_without_callback(RTC_TOPIC["SPORT_MOD"], msg)
