"""GPU 추론 직렬화 게이트 — 동시 analyze 가 GPU 를 겹쳐 쓰지 않는지."""
import asyncio
from uuid import uuid4

import numpy as np
import pytest

from app.application.facades.reconstruction_facade import ReconstructionFacade
from app.core.inference_gate import InferenceGate, inference_gate
from app.domain.schemas import RoomRequest


async def _track(gate: InferenceGate, state: dict, fail: bool = False) -> None:
    async with gate.slot("t"):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        if fail:
            raise RuntimeError("boom")


async def test_slot_runs_one_at_a_time():
    gate, state = InferenceGate(), {"now": 0, "max": 0}
    await asyncio.gather(*(_track(gate, state) for _ in range(4)))
    assert state["max"] == 1
    assert gate.stats() == {"running": 0, "waiting": 0}


async def test_stats_count_running_and_waiting():
    gate, started, release = InferenceGate(), asyncio.Event(), asyncio.Event()

    async def hold():
        async with gate.slot("hold"):
            started.set()
            await release.wait()

    async def queued():
        async with gate.slot("queued"):
            pass

    tasks = [asyncio.create_task(hold())]
    await started.wait()
    tasks += [asyncio.create_task(queued()) for _ in range(2)]
    await asyncio.sleep(0)
    assert gate.stats() == {"running": 1, "waiting": 2}
    release.set()
    await asyncio.gather(*tasks)
    assert gate.stats() == {"running": 0, "waiting": 0}


async def test_slot_released_on_exception():
    gate, state = InferenceGate(), {"now": 0, "max": 0}
    with pytest.raises(RuntimeError):
        await _track(gate, state, fail=True)
    await asyncio.wait_for(_track(gate, state), timeout=1)  # 막히지 않음
    assert gate.stats() == {"running": 0, "waiting": 0}


class _MemRepo:
    def __init__(self):
        self.d = {}

    async def find_by_id(self, rid):
        return self.d.get(rid)

    async def save(self, room):
        self.d[room.id] = room
        return room

    async def update(self, room):
        self.d[room.id] = room
        return room


class _Images:
    async def load(self, path):
        return np.zeros((4, 4, 3), np.uint8)


class _SlowRegistration:
    def __init__(self):
        self.now = self.max = 0

    async def register(self, images, depth_maps, layouts):
        self.now += 1
        self.max = max(self.max, self.now)
        await asyncio.sleep(0.01)
        self.now -= 1
        return {"vertices": [], "edges": []}


async def test_facade_analyze_serializes_registration():
    reg = _SlowRegistration()
    fac = ReconstructionFacade(reg, _MemRepo(), _Images())

    def req():
        return RoomRequest(roomId=uuid4(), roomName="r", userId=uuid4(), imagePaths=["a"])

    await asyncio.gather(*(fac.analyze(req()) for _ in range(3)))
    assert reg.max == 1
    assert inference_gate.stats() == {"running": 0, "waiting": 0}
