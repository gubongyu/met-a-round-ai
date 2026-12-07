import json
from uuid import uuid4

import numpy as np
from fakes import FakeImageHandler, FakeRoomRepository

from app.application.facades import ReconstructionFacade
from app.application.use_cases.notify_jobs import (
    AnalyzeAndNotify,
    ReconstructAndNotify,
    RenotifyCurrentState,
)
from app.domain.models import RoomStatus
from app.domain.schemas import RoomRequest
from app.domain.webhook_interfaces import AbstractWebhookNotifier
from app.infrastructure.ai.strategies import MockRegistrationStrategy

URL = "https://be.example.com/api/webhook"


class SpyNotifier(AbstractWebhookNotifier):
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict]] = []

    async def notify(self, url: str, payload: dict) -> None:
        self.sent.append((url, payload))


class BoomStrategy(MockRegistrationStrategy):
    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        raise RuntimeError("GPU 폭발")


def _request():
    return RoomRequest.model_validate({
        "roomId": str(uuid4()), "roomName": "거실", "userId": str(uuid4()),
        "imagePaths": ["/img/a.jpg", "/img/b.jpg"],
    })


def _facade(repo, strategy=None):
    return ReconstructionFacade(
        registration_strategy=strategy or MockRegistrationStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )


async def test_analyze_job_success_sends_waiting_for_correction():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)

    await AnalyzeAndNotify(facade, spy).run(req, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.PENDING_CORRECTION
    (url, payload), = spy.sent
    assert url == URL
    assert payload["status"] == "WAITING_FOR_CORRECTION"
    assert payload["phase"] == "ANALYZE"
    assert payload["aiRoomId"] == str(req.room_id)
    data = json.loads(payload["roomDataJson"])
    assert len(data["aiVertices"]) > 0 and len(data["aiEdges"]) > 0


async def test_analyze_job_failure_marks_failed_and_sends_failed():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo, strategy=BoomStrategy())
    req = _request()
    await facade.accept_analysis(req)

    await AnalyzeAndNotify(facade, spy).run(req, URL)  # 예외를 올리면 안 된다

    assert repo.rooms[req.room_id].status == RoomStatus.FAILED
    (_, payload), = spy.sent
    assert payload["status"] == "FAILED" and payload["roomDataJson"] is None
    assert payload["phase"] == "ANALYZE"


async def test_reconstruct_job_success_sends_success():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)
    await facade.analyze(req)

    await ReconstructAndNotify(facade, spy).run(req.room_id, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.COMPLETED
    (url, payload), = spy.sent
    assert payload["status"] == "SUCCESS"
    assert payload["phase"] == "RECONSTRUCT"
    data = json.loads(payload["roomDataJson"])
    assert len(data["finalVertices"]) == 8 and len(data["finalEdges"]) == 12


async def test_reconstruct_job_failure_marks_failed():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)
    # analyze 없이 corrected 상태 조작 → recon_meta 부재로 reconstruct 실패 유도
    repo.rooms[req.room_id].is_corrected = True

    await ReconstructAndNotify(facade, spy).run(req.room_id, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.FAILED
    (_, payload), = spy.sent
    assert payload["status"] == "FAILED"
    assert payload["phase"] == "RECONSTRUCT"


async def test_renotify_pending_correction_resends_ai_result():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)
    await facade.analyze(req)

    await RenotifyCurrentState(facade, spy).run(req.room_id, URL)

    (url, payload), = spy.sent
    assert url == URL and payload["status"] == "WAITING_FOR_CORRECTION"
    assert payload["phase"] == "ANALYZE"
    data = json.loads(payload["roomDataJson"])
    assert len(data["aiVertices"]) == len(repo.rooms[req.room_id].ai_vertices) > 0


async def test_renotify_completed_resends_final_result():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)
    await facade.analyze(req)
    await facade.reconstruct_3d(req.room_id)

    await RenotifyCurrentState(facade, spy).run(req.room_id, URL)

    (_, payload), = spy.sent
    assert payload["status"] == "SUCCESS"
    assert payload["phase"] == "RECONSTRUCT"
    assert len(json.loads(payload["roomDataJson"])["finalVertices"]) == 8


async def test_renotify_failed_and_in_progress():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)

    await RenotifyCurrentState(facade, spy).run(req.room_id, URL)  # analyzing → 통지 없음
    assert spy.sent == []

    await facade.set_status(req.room_id, RoomStatus.FAILED)
    await RenotifyCurrentState(facade, spy).run(req.room_id, URL)
    (_, payload), = spy.sent
    assert payload["status"] == "FAILED" and payload["roomDataJson"] is None
    assert payload["phase"] == "ANALYZE"  # 분석 결과 없이 실패 = 분석 실패


async def test_renotify_failed_after_analysis_is_reconstruct_phase():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req)
    await facade.analyze(req)
    await facade.set_status(req.room_id, RoomStatus.FAILED)  # 분석 후 재구성 실패

    await RenotifyCurrentState(facade, spy).run(req.room_id, URL)

    (_, payload), = spy.sent
    assert payload["status"] == "FAILED" and payload["phase"] == "RECONSTRUCT"


async def test_renotify_missing_room_is_swallowed():
    spy = SpyNotifier()
    await RenotifyCurrentState(_facade(FakeRoomRepository()), spy).run(uuid4(), URL)
    assert spy.sent == []
