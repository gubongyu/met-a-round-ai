"""analyze / analyze-replay 접수 — roomId 멱등, Outbox replay, 고아 재실행, 서비스 키 인증.

BackgroundTasks 실행·DB 는 가짜로 바꿔 라우팅 결정만 검증한다.
"""
from uuid import UUID, uuid4

import pytest
from fakes import FakeImageHandler, FakeRoomRepository
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.application.facades import ReconstructionFacade
from app.core.config import get_settings
from app.core.dependencies import get_reconstruction_facade
from app.core.exception_handlers import metaround_exception_handler
from app.core.exceptions import MetARoundBaseError, RepositoryError
from app.domain.models import Room, RoomStatus
from app.infrastructure.ai.strategies import MockRegistrationStrategy
from app.interfaces.api.v1 import endpoints

KEY = "s" * 64


class Spy:
    def __init__(self) -> None:
        self.scheduled: list[UUID] = []
        self.renotified: list[tuple[UUID, str]] = []
        self.in_flight: set[UUID] = set()


@pytest.fixture
def env(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_service_key", "")
    monkeypatch.setattr(settings, "webhook_url", "http://be.local:8081/api/internal/ai/webhook")

    repo = FakeRoomRepository()
    facade = ReconstructionFacade(MockRegistrationStrategy(), repo, FakeImageHandler())
    spy = Spy()

    def fake_schedule(background_tasks, request, webhook_url):
        spy.in_flight.add(request.room_id)
        spy.scheduled.append(request.room_id)

    async def fake_renotify(room_id, webhook_url):
        spy.renotified.append((room_id, webhook_url))

    monkeypatch.setattr(endpoints, "schedule_analysis", fake_schedule)
    monkeypatch.setattr(endpoints, "run_renotify_background", fake_renotify)
    monkeypatch.setattr(endpoints, "analysis_in_flight", lambda rid: rid in spy.in_flight)

    app = FastAPI()
    app.add_exception_handler(MetARoundBaseError, metaround_exception_handler)
    app.include_router(endpoints.router, prefix="/api")
    app.dependency_overrides[get_reconstruction_facade] = lambda: facade
    return TestClient(app), repo, spy, settings


def _body(room_id: UUID | None = None, images: int = 4) -> dict:
    return {
        "roomId": str(room_id or uuid4()),
        "roomName": "거실",
        "userId": str(uuid4()),
        "imagePaths": [f"http://be.local:8081/api/internal/ai/assets/{i}/content"
                       for i in range(images)],
    }


def _seed(repo: FakeRoomRepository, room_id: UUID, status: RoomStatus) -> None:
    repo.rooms[room_id] = Room(id=room_id, name="거실", status=status)


# ── 신규 접수 ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/api/v1/rooms/analyze", "/api/v1/rooms/analyze/replay"])
def test_new_room_accepted_and_scheduled(env, path):
    client, repo, spy, _ = env
    body = _body(images=2)  # replay 는 4장 미만도 받는다
    r = client.post(path, json=body)
    assert r.status_code == 202
    assert r.json() == {"roomId": body["roomId"], "status": "ANALYZING"}
    rid = UUID(body["roomId"])
    assert repo.rooms[rid].status == RoomStatus.ANALYZING
    assert spy.scheduled == [rid]


def test_duplicate_images_accepted_on_replay(env):
    client, _, spy, _ = env
    body = _body()
    body["imagePaths"] = [body["imagePaths"][0]] * 4
    assert client.post("/api/v1/rooms/analyze/replay", json=body).status_code == 202
    assert len(spy.scheduled) == 1


# ── 멱등 재전송 ───────────────────────────────────────────────────────

def test_analyze_resend_while_running_does_not_rerun(env):
    client, _, spy, _ = env
    body = _body()
    client.post("/api/v1/rooms/analyze", json=body)
    r = client.post("/api/v1/rooms/analyze", json=body)
    assert r.status_code == 202 and r.json()["status"] == "ANALYZING"
    assert len(spy.scheduled) == 1


@pytest.mark.parametrize(
    ("status", "be"),
    [
        (RoomStatus.PENDING_CORRECTION, "WAITING_FOR_CORRECTION"),
        (RoomStatus.COMPLETED, "SUCCESS"),
        (RoomStatus.FAILED, "FAILED"),
        (RoomStatus.RECONSTRUCTING, "RECONSTRUCTING"),
    ],
)
def test_analyze_resend_on_existing_returns_current_state_without_renotify(env, status, be):
    client, repo, spy, _ = env
    rid = uuid4()
    _seed(repo, rid, status)
    r = client.post("/api/v1/rooms/analyze", json=_body(rid))
    assert r.status_code == 202 and r.json()["status"] == be
    assert spy.scheduled == [] and spy.renotified == []
    assert repo.rooms[rid].status == status  # 결과 덮어쓰기 없음


@pytest.mark.parametrize(
    ("status", "be"),
    [
        (RoomStatus.PENDING_CORRECTION, "WAITING_FOR_CORRECTION"),
        (RoomStatus.COMPLETED, "SUCCESS"),
        (RoomStatus.FAILED, "FAILED"),
    ],
)
def test_replay_on_finished_room_renotifies_without_rerun(env, status, be):
    client, repo, spy, settings = env
    rid = uuid4()
    _seed(repo, rid, status)
    r = client.post("/api/v1/rooms/analyze/replay", json=_body(rid, images=2))
    assert r.status_code == 202 and r.json()["status"] == be
    assert spy.scheduled == []
    assert spy.renotified == [(rid, settings.webhook_url)]


def test_replay_uses_request_webhook_url(env):
    client, repo, spy, _ = env
    rid = uuid4()
    _seed(repo, rid, RoomStatus.COMPLETED)
    body = _body(rid) | {"webhookUrl": "http://be.local:8081/api/internal/ai/webhook2"}
    client.post("/api/v1/rooms/analyze/replay", json=body)
    assert spy.renotified == [(rid, "http://be.local:8081/api/internal/ai/webhook2")]


@pytest.mark.parametrize("path", ["/api/v1/rooms/analyze", "/api/v1/rooms/analyze/replay"])
def test_orphaned_analyzing_room_is_rerun(env, path):
    # DB 엔 analyzing 인데 이 프로세스에 잡이 없음 = 서버 재시작으로 유실
    client, repo, spy, _ = env
    rid = uuid4()
    _seed(repo, rid, RoomStatus.ANALYZING)
    r = client.post(path, json=_body(rid))
    assert r.status_code == 202 and r.json()["status"] == "ANALYZING"
    assert spy.scheduled == [rid]


def test_concurrent_duplicate_save_returns_winner_state(env, monkeypatch):
    client, repo, spy, _ = env
    rid = uuid4()
    real_find = repo.find_by_id
    calls = {"n": 0}

    async def racing_find(room_id):
        calls["n"] += 1
        return None if calls["n"] == 1 else await real_find(room_id)

    async def failing_save(room):
        repo.rooms[room.id] = Room(id=room.id, name="거실", status=RoomStatus.ANALYZING)
        raise RepositoryError("Room 저장 실패")

    monkeypatch.setattr(repo, "find_by_id", racing_find)
    monkeypatch.setattr(repo, "save", failing_save)
    r = client.post("/api/v1/rooms/analyze", json=_body(rid))
    assert r.status_code == 202 and r.json()["status"] == "ANALYZING"
    assert spy.scheduled == []


# ── 서비스 키 인증 ────────────────────────────────────────────────────

def test_service_key_required_when_configured(env, monkeypatch):
    client, _, spy, settings = env
    monkeypatch.setattr(settings, "ai_service_key", KEY)
    body = _body()
    assert client.post("/api/v1/rooms/analyze", json=body).status_code == 401
    assert client.post("/api/v1/rooms/analyze", json=body,
                       headers={"X-AI-Service-Key": "wrong"}).status_code == 401
    assert client.get(f"/api/v1/rooms/{body['roomId']}").status_code == 401
    assert spy.scheduled == []
    r = client.post("/api/v1/rooms/analyze", json=body, headers={"X-AI-Service-Key": KEY})
    assert r.status_code == 202


def test_health_stays_open_with_service_key(monkeypatch):
    from app.main import app

    monkeypatch.setattr(get_settings(), "ai_service_key", KEY)
    client = TestClient(app)  # lifespan(모델 로드) 미실행
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/v1/rooms/analyze", json=_body()).status_code == 401
