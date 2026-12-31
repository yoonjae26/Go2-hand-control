"""Whole chain without robot and camera: gesture events -> Control -> simulated robot."""
import asyncio
import io
import time

import pytest

from go2_hand import Control, SimRobot
from hand_core import BACK, FOLLOW, FORWARD, SIT, STAND, STOP, TURN_LEFT, USER_LEFT, USER_RIGHT, Step


class Rec(SimRobot):
    def __init__(self):
        super().__init__()
        self.sent = []

    def move(self, *v):
        self.sent.append(v)
        super().move(*v)

    async def call(self, name, parameter=None, timeout=5):
        self.sent.append(name)
        return await super().call(name)


def drive(events, on=True, dry=False, secs=2.2, age=lambda t: 0.0, dist=lambda t: 2.0):
    async def go():
        rob = Rec()
        c = Control(rob, rob.pose, Step(0.3, 0.2), dry, io.StringIO())
        c.on = on
        t0, todo = time.monotonic(), list(events)
        while time.monotonic() - t0 < secs:
            t = time.monotonic() - t0
            while todo and t >= todo[0][0]:
                _, kind, v = todo.pop(0)
                await (c.key(v) if kind == "key" else c.event(v, time.monotonic()))
            d = dist(t)
            c.seen(d and {"bearing": 0.0, "dist": d, "cx": 640, "scale": 204 / d}, time.monotonic())
            await c.tick(age(t))
            await asyncio.sleep(0.02)
        return rob, c
    return asyncio.run(go())


@pytest.mark.parametrize("ev,sign", [(USER_LEFT, -1), (USER_RIGHT, 1)])
def test_one_swipe_one_step(ev, sign):
    rob, c = drive([(0, "ev", ev), (0.5, "ev", ev)])          # the second swipe comes during the step: ignored
    assert 0.24 < sign * rob.y < 0.36 and rob.x == 0
    assert rob.sent[-1] == "StopMove" and rob.v == (0, 0, 0)


@pytest.mark.parametrize("stop", [(0.5, "ev", STOP), (0.5, "key", " "), (0.5, "key", "g")])
def test_stops_in_the_middle(stop):
    rob, c = drive([(0, "ev", USER_LEFT), stop], secs=1.2)
    assert 0.05 < -rob.y < 0.16 and rob.sent[-1] == "StopMove"


def test_camera_loss_stops():
    rob, c = drive([(0, "ev", USER_LEFT)], secs=1.2, age=lambda t: 0.0 if t < 0.5 else 1.0)
    assert -rob.y < 0.16 and c.step.result == "no camera picture"


def test_off_and_dry_send_nothing():
    assert drive([(0, "ev", USER_LEFT), (0.2, "ev", STOP)], on=False, secs=0.5)[0].sent == []
    assert drive([(0, "ev", USER_LEFT), (0.4, "ev", STOP)], dry=True, secs=0.8)[0].sent == []


def test_forward_needs_room():
    rob, c = drive([(0.1, "ev", FORWARD)])
    assert 0.24 < rob.x < 0.36
    for d in (1.2, None):                                    # too close / operator not seen
        assert drive([(0.1, "ev", FORWARD)], secs=0.5, dist=lambda t: d)[0].sent == []
    rob, c = drive([(0.1, "ev", FORWARD)], secs=1.0, dist=lambda t: 2.0 if t < 0.5 else 0.8)
    assert c.step.result == "operator too close" and rob.sent[-1] == "StopMove"


def test_sitting_blocks_movement():
    rob, c = drive([(0.1, "ev", SIT), (2.2, "ev", BACK), (2.3, "ev", FOLLOW), (2.4, "ev", STAND), (2.6, "ev", TURN_LEFT)],
                   secs=2.9)
    assert rob.sent == ["Sit", "RiseSit"]                    # the turn came while it was still standing up


def test_failed_sit_keeps_standing_state():
    class Bad(Rec):
        async def call(self, name, parameter=None, timeout=5):
            return "timeout"

    c = Control(Bad(), lambda: None, Step(), False, io.StringIO())
    c.on = True
    asyncio.run(c.event(SIT, time.monotonic()))
    assert not c.sitting


def test_follow_and_open_hand():
    rob, c = drive([(0.1, "ev", FOLLOW), (1.5, "ev", USER_LEFT), (1.8, "ev", STOP)], dist=lambda t: 2.0 + 0.5 * t)
    assert rob.x > 0.1 and rob.y == 0 and rob.sent[-1] == "StopMove" and not c.follow.active and c.follow.result == "hand"
