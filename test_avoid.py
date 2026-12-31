"""AvoidRobot + Control against a pretend avoidance service (no robot)."""
import asyncio
import io
import json
import time

import pytest

from avoid import AVOID, FROM_API, MOVE, SWITCH_GET, SWITCH_SET, AvoidRobot
from go2_hand import Control
from hand_core import SIT, STAND, USER_LEFT, Step


class Service:
    """the robot side of the data channel"""

    def __init__(self, on=False, dead=(), stuck=False):
        self.on, self.dead, self.stuck, self.api, self.moves, self.log = on, set(dead), stuck, False, [], []

    async def publish_request_new(self, topic, opt):
        assert topic == AVOID
        api, p = opt["api_id"], opt["parameter"]
        self.log.append(api)
        if api in self.dead:
            await asyncio.sleep(60)
        if api == SWITCH_SET and not self.stuck:
            self.on = p["enable"]
        if api == FROM_API:
            self.api = p["is_remote_commands_from_api"]
        return {"data": {"header": {"status": {"code": 0}}, "data": json.dumps({"enable": self.on}) if api == SWITCH_GET else ""}}

    def publish_without_callback(self, topic, msg=None):
        if topic == AVOID:
            assert msg["header"]["identity"]["api_id"] == MOVE
            self.moves.append(json.loads(msg["parameter"]))


class Sport:
    def __init__(self):
        self.calls = []

    def move(self, *v):
        raise AssertionError("movement went around the obstacle avoidance")

    async def call(self, name, parameter=None, timeout=5):
        self.calls.append(name)
        return 0


def make(dry=False, **kw):
    sv, sp = Service(**kw), Sport()
    c = Control(AvoidRobot(sp, sv), lambda: None, Step(0.3, 0.3), dry, io.StringIO())
    return sv, sp, c


async def ticks(c, secs):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        await c.tick(0.0)
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("before", [False, True])
def test_on_step_off(before):
    sv, sp, c = make(on=before)

    async def go():
        await c.key("g")
        assert c.on and sv.on and sv.api
        await c.event(USER_LEFT, time.monotonic())
        await ticks(c, 0.5)
        assert sv.moves[-1] == {"x": 0.0, "y": -0.3, "yaw": 0.0, "mode": 0}
        await c.key(" ")
    asyncio.run(go())
    assert not c.on and not sv.api and sv.on == before       # sticks back, switch as it was
    assert sv.moves[-1]["y"] == 0 and sp.calls[-1] == "StopMove"


@pytest.mark.parametrize("kw", [{"dead": [SWITCH_GET]}, {"stuck": True}, {"dead": [FROM_API]}])
def test_no_avoidance_no_hand_control(kw):
    sv, sp, c = make(**kw)
    asyncio.run(c.key("g"))
    assert not c.on and sv.moves == []


def test_switched_off_by_somebody_during_a_step():
    sv, sp, c = make()

    async def go():
        await c.key("g")
        await c.event(USER_LEFT, time.monotonic())
        await ticks(c, 0.2)
        c.avoid.on_multiple_state({"data": json.dumps({"obstaclesAvoidSwitch": False})})
        assert c.avoid.state is True                         # right after enable(): an old message
        c.avoid.t_on -= 5
        c.avoid.on_multiple_state({"data": json.dumps({"obstaclesAvoidSwitch": False})})
        await ticks(c, 0.1)
        assert not c.step.active and sp.calls == ["StopMove"] and sv.moves[-1]["y"] == 0
        sv.on = False                                        # next movement: switched on again first
        await c.event(USER_LEFT, time.monotonic())
        assert sv.on and c.step.active
    asyncio.run(go())


def test_avoidance_lost_after_sitting():
    sv, sp, c = make()

    async def go():
        await c.key("g")
        await c.event(SIT, time.monotonic())
        c.t_busy = 0
        await c.event(STAND, time.monotonic())
        c.t_busy, sv.on, sv.stuck = 0, False, True
        await c.event(USER_LEFT, time.monotonic())
    asyncio.run(go())
    assert sp.calls == ["Sit", "RiseSit"] and not c.step.active and sv.moves == []


def test_dry_run_changes_nothing():
    sv, sp, c = make(dry=True)

    async def go():
        await c.key("g")
        await c.event(USER_LEFT, time.monotonic())
        await ticks(c, 0.2)
        await c.key(" ")
    asyncio.run(go())
    assert set(sv.log) == {SWITCH_GET} and sv.moves == [] and sp.calls == [] and not sv.api


def test_release_not_confirmed_is_reported():
    sv, sp, c = make()

    async def go():
        await c.key("g")
        sv.dead.add(FROM_API)
        await c.key("g")
    asyncio.run(go())
    assert "NOT STEER" in c.text and c.avoid.held
