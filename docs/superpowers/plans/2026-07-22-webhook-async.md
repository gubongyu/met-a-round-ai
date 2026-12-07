# Webhook 비동기 통지 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /rooms/analyze`·`POST /rooms/{id}/reconstruct` 를 202 즉시 반환으로 전환하고, 완료/실패 시 Spring BE webhook 으로 결과를 POST 한다.

**Architecture:** FastAPI `BackgroundTasks` 로 같은 프로세스에서 추론을 실행한다(Redis 큐 미사용 — 소비 워커 부재). webhook 은 도메인 포트(`AbstractWebhookNotifier`) + httpx 어댑터(hexagonal). URL 은 요청 `webhookUrl` > `.env WEBHOOK_URL` 폴백이고 analyze 때 Room 에 저장돼 body 없는 reconstruct 가 재사용한다. **주의**: FastAPI ≥0.106 은 yield 의존성 세션을 background task 실행 *전에* 닫으므로, background 작업은 `AsyncSessionFactory` 로 **자기 세션을 새로 연다**.

**Tech Stack:** FastAPI BackgroundTasks, httpx(이미 의존성 `^0.27.0`), pytest-asyncio(auto mode), httpx.MockTransport

스펙: `docs/superpowers/specs/2026-07-22-webhook-async-design.md`

**파일 구조:**

| 파일 | 책임 |
|---|---|
| `app/domain/webhook_interfaces.py` (신규) | 포트 `AbstractWebhookNotifier` |
| `app/infrastructure/webhook/payload.py` (신규) | Spring `AiWebhookRequest` 페이로드 빌더 3종 (상태 매핑 단일 출처) |
| `app/infrastructure/webhook/client.py` (신규) | `HttpWebhookNotifier` — httpx POST + 3회 재시도, 최종 실패 로그 |
| `app/application/use_cases/notify_jobs.py` (신규) | `AnalyzeAndNotify` / `ReconstructAndNotify` — 추론→상태 저장→webhook 오케스트레이션 |
| `app/domain/models/room.py` (수정) | `Room.webhook_url` 필드 |
| `app/infrastructure/persistence/orm_models.py` (수정) | `RoomORM.webhook_url` 컬럼 |
| `app/infrastructure/persistence/room_repository.py` (수정) | webhook_url 매핑 3곳 |
| `app/domain/schemas/room_schemas.py` (수정) | `RoomRequest.webhook_url`, `AckResponse` |
| `app/core/config.py` (수정) | `Settings.webhook_url` |
| `app/application/facades/reconstruction_facade.py` (수정) | `accept_analysis`/`set_status` 추가, `analyze` 기존 Room 갱신 지원 |
| `app/core/dependencies.py` (수정) | notifier 싱글턴 + background 러너 (자기 세션) |
| `app/interfaces/api/v1/endpoints.py` (수정) | analyze/reconstruct 202 + BackgroundTasks |

---

### Task 1: 도메인/ORM/스키마/설정 — webhook_url 배선

**Files:**
- Modify: `app/domain/models/room.py`
- Modify: `app/infrastructure/persistence/orm_models.py`
- Modify: `app/infrastructure/persistence/room_repository.py`
- Modify: `app/domain/schemas/room_schemas.py`
- Modify: `app/core/config.py`
- Test: `tests/test_schemas_ext.py` (추가)

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_schemas_ext.py` 끝에 추가:

```python
class TestWebhookFields:
    def test_room_request_accepts_webhook_url(self):
        req = RoomRequest.model_validate({
            "roomId": "550e8400-e29b-41d4-a716-446655440000",
            "roomName": "거실",
            "userId": "123e4567-e89b-12d3-a456-426614174000",
            "imagePaths": ["/img/a.jpg"],
            "webhookUrl": "https://be.example.com/api/webhook",
        })
        assert req.webhook_url == "https://be.example.com/api/webhook"

    def test_room_request_webhook_url_optional(self):
        req = RoomRequest.model_validate({
            "roomId": "550e8400-e29b-41d4-a716-446655440000",
            "roomName": "거실",
            "userId": "123e4567-e89b-12d3-a456-426614174000",
            "imagePaths": ["/img/a.jpg"],
        })
        assert req.webhook_url is None

    def test_room_domain_has_webhook_url_default_none(self):
        from app.domain.models import Room
        assert Room().webhook_url is None

    def test_ack_response_serializes_camel(self):
        from uuid import uuid4
        from app.domain.schemas.room_schemas import AckResponse
        ack = AckResponse(room_id=uuid4(), status="ANALYZING")
        data = ack.model_dump(by_alias=True)
        assert set(data) == {"roomId", "status"}
```

파일 상단 import 에 `RoomRequest` 가 이미 없으면 `from app.domain.schemas import RoomRequest` 추가.

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_schemas_ext.py -v -k Webhook`
Expected: FAIL (`webhook_url` 속성 없음 / `AckResponse` import 에러)

- [ ] **Step 3: 구현**

`app/domain/models/room.py` — `Room` dataclass 의 `recon_meta` 필드 아래에 추가:

```python
    # analyze 때 확정된 BE webhook 콜백 URL (reconstruct 가 재사용, 응답 미노출)
    webhook_url: str | None = None
```

`app/infrastructure/persistence/orm_models.py` — `RoomORM.recon_meta` 아래에 추가:

```python
    webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
```

`app/infrastructure/persistence/room_repository.py` — 3곳:

```python
# _to_orm_base() 의 RoomORM(...) 인자에 추가
            recon_meta=room.recon_meta,
            webhook_url=room.webhook_url,
```

```python
# update() 의 orm.recon_meta = room.recon_meta 아래에 추가
            orm.webhook_url = room.webhook_url
```

```python
# _to_domain() 의 Room(...) 인자에 추가
            recon_meta=orm.recon_meta,
            webhook_url=orm.webhook_url,
```

`app/domain/schemas/room_schemas.py` — `RoomRequest.image_paths` 아래에 필드 추가, 파일 끝에 `AckResponse` 추가:

```python
    # BE webhook 콜백 URL (없으면 .env WEBHOOK_URL 폴백)
    webhook_url: str | None = Field(None, description="분석/재구성 완료 통지를 받을 BE webhook URL")
```

```python
class AckResponse(CamelModel):
    """비동기 접수 응답 (202) — 결과는 webhook 으로 통지."""
    room_id: UUID
    status: str  # "ANALYZING" | "RECONSTRUCTING"
```

`app/core/config.py` — `redis_url` 아래에 추가:

```python
    # BE webhook 콜백 기본 URL (요청 webhookUrl 부재 시 폴백; env WEBHOOK_URL)
    webhook_url: str = "https://<backend-tunnel>/api/webhook"
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_schemas_ext.py tests/test_repository_mapping.py -v`
Expected: 신규 4개 PASS + 기존 매핑 테스트 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/domain/models/room.py app/infrastructure/persistence/orm_models.py \
  app/infrastructure/persistence/room_repository.py app/domain/schemas/room_schemas.py \
  app/core/config.py tests/test_schemas_ext.py
git commit -m "[feature] webhook_url 도메인/ORM/스키마/설정 배선"
```

---

### Task 2: 페이로드 빌더 (`app/infrastructure/webhook/payload.py`)

**Files:**
- Create: `app/infrastructure/webhook/__init__.py`
- Create: `app/infrastructure/webhook/payload.py`
- Test: `tests/test_webhook_payload.py`

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_webhook_payload.py`:

```python
import json
from uuid import uuid4

from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from app.infrastructure.webhook.payload import (
    build_analysis_payload,
    build_failure_payload,
    build_reconstruction_payload,
)


def _dtos():
    v1, v2 = uuid4(), uuid4()
    vertices = [
        VertexDTO(id=v1, x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=None),
        VertexDTO(id=v2, x=3.0, y=4.0, z=0.0, image_index=0, source_vertex_id=v1),
    ]
    edges = [EdgeDTO(id=uuid4(), start_vertex_id=v1, end_vertex_id=v2)]
    return vertices, edges


def test_analysis_payload_contract():
    room_id = uuid4()
    vertices, edges = _dtos()
    p = build_analysis_payload(room_id, vertices, edges)
    assert set(p) == {"aiRoomId", "status", "roomDataJson", "modelUrl", "fileSizeMb", "format"}
    assert p["aiRoomId"] == str(room_id)
    assert p["status"] == "WAITING_FOR_CORRECTION"
    assert p["modelUrl"] is None and p["fileSizeMb"] is None and p["format"] is None
    # roomDataJson 은 이중 인코딩된 camelCase JSON 문자열
    data = json.loads(p["roomDataJson"])
    assert set(data) == {"aiVertices", "aiEdges"}
    assert data["aiVertices"][0]["imageIndex"] == 0
    assert data["aiVertices"][1]["sourceVertexId"] == str(vertices[0].id)
    assert data["aiEdges"][0]["startVertexId"] == str(vertices[0].id)


def test_reconstruction_payload_contract():
    room_id = uuid4()
    vertices, edges = _dtos()
    p = build_reconstruction_payload(room_id, vertices, edges)
    assert p["status"] == "SUCCESS"
    data = json.loads(p["roomDataJson"])
    assert set(data) == {"finalVertices", "finalEdges"}


def test_failure_payload_contract():
    room_id = uuid4()
    p = build_failure_payload(room_id)
    assert p["status"] == "FAILED"
    assert p["roomDataJson"] is None
    assert p["aiRoomId"] == str(room_id)
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_webhook_payload.py -v`
Expected: FAIL (ModuleNotFoundError `app.infrastructure.webhook`)

- [ ] **Step 3: 구현**

`app/infrastructure/webhook/__init__.py`: 빈 파일.

`app/infrastructure/webhook/payload.py`:

```python
"""Spring BE `AiWebhookRequest` 계약 페이로드 빌더.

renderStatus 매핑 단일 출처:
  analyze 완료  → WAITING_FOR_CORRECTION (RoomStatus.PENDING_CORRECTION)
  reconstruct 완료 → SUCCESS (RoomStatus.COMPLETED)
  추론 실패    → FAILED
roomDataJson 은 camelCase 키의 JSON **문자열**(이중 인코딩) — Spring 계약 그대로.
"""
import json
from uuid import UUID

from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO


def _base(room_id: UUID, status: str, room_data_json: str | None) -> dict:
    return {
        "aiRoomId": str(room_id),
        "status": status,
        "roomDataJson": room_data_json,
        "modelUrl": None,
        "fileSizeMb": None,
        "format": None,
    }


def _room_data_json(
    vertex_key: str, edge_key: str,
    vertices: list[VertexDTO], edges: list[EdgeDTO],
) -> str:
    return json.dumps(
        {
            vertex_key: [v.model_dump(by_alias=True, mode="json") for v in vertices],
            edge_key: [e.model_dump(by_alias=True, mode="json") for e in edges],
        },
        ensure_ascii=False,
    )


def build_analysis_payload(
    room_id: UUID, vertices: list[VertexDTO], edges: list[EdgeDTO]
) -> dict:
    return _base(
        room_id, "WAITING_FOR_CORRECTION",
        _room_data_json("aiVertices", "aiEdges", vertices, edges),
    )


def build_reconstruction_payload(
    room_id: UUID, vertices: list[VertexDTO], edges: list[EdgeDTO]
) -> dict:
    return _base(
        room_id, "SUCCESS",
        _room_data_json("finalVertices", "finalEdges", vertices, edges),
    )


def build_failure_payload(room_id: UUID) -> dict:
    return _base(room_id, "FAILED", None)
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_webhook_payload.py -v`
Expected: 3 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/infrastructure/webhook/ tests/test_webhook_payload.py
git commit -m "[feature] Spring AiWebhookRequest 페이로드 빌더"
```

---

### Task 3: 포트 + HttpWebhookNotifier (httpx, 재시도)

**Files:**
- Create: `app/domain/webhook_interfaces.py`
- Create: `app/infrastructure/webhook/client.py`
- Test: `tests/test_webhook_notifier.py`

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_webhook_notifier.py`:

```python
import httpx
import pytest

from app.infrastructure.webhook.client import HttpWebhookNotifier

URL = "https://be.example.com/api/webhook"
PAYLOAD = {"aiRoomId": "x", "status": "SUCCESS", "roomDataJson": None,
           "modelUrl": None, "fileSizeMb": None, "format": None}


async def test_posts_payload_as_json():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["content-type"], request.content))
        return httpx.Response(200)

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)
    assert len(seen) == 1
    url, ctype, body = seen[0]
    assert url == URL and ctype.startswith("application/json")
    assert b'"WAITING_FOR_CORRECTION"' not in body and b'"SUCCESS"' in body


async def test_retries_on_5xx_then_succeeds():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500) if len(calls) < 3 else httpx.Response(200)

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)
    assert len(calls) == 3


async def test_swallows_final_failure():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused")

    notifier = HttpWebhookNotifier(transport=httpx.MockTransport(handler), backoff_base=0.0)
    await notifier.notify(URL, PAYLOAD)  # 예외 없이 반환해야 한다
    assert len(calls) == 3
```

(pytest-asyncio `asyncio_mode = "auto"` 라 `@pytest.mark.asyncio` 불요. `pytest` import 는 미사용이면 제거.)

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_webhook_notifier.py -v`
Expected: FAIL (ImportError)

- [ ] **Step 3: 구현**

`app/domain/webhook_interfaces.py`:

```python
from abc import ABC, abstractmethod


class AbstractWebhookNotifier(ABC):
    """분석/재구성 결과를 외부(BE)로 통지하는 포트."""

    @abstractmethod
    async def notify(self, url: str, payload: dict) -> None:
        """payload 를 url 로 전달한다. 전송 실패는 내부 처리하고 예외를 올리지 않는다."""
```

`app/infrastructure/webhook/client.py`:

```python
"""httpx 기반 webhook 어댑터.

전송 실패는 지수 백오프로 재시도하고, 최종 실패는 로그만 남기고 삼킨다 —
webhook 은 통지일 뿐이며 Room 상태는 이미 DB 에 저장돼 BE 가 GET 폴링으로 복구 가능하다.
"""
import asyncio
import logging

import httpx

from app.domain.webhook_interfaces import AbstractWebhookNotifier

logger = logging.getLogger("metaround.ai.webhook")


class HttpWebhookNotifier(AbstractWebhookNotifier):
    def __init__(
        self,
        retries: int = 3,
        backoff_base: float = 1.0,
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._retries = retries
        self._backoff_base = backoff_base
        self._timeout = timeout
        self._transport = transport  # 테스트 주입용 (MockTransport)

    async def notify(self, url: str, payload: dict) -> None:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport
        ) as client:
            for attempt in range(1, self._retries + 1):
                try:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    logger.info("webhook 전송 성공: %s (status=%s)", url, payload.get("status"))
                    return
                except httpx.HTTPError as e:
                    logger.warning("webhook 전송 실패 %d/%d: %s — %s",
                                   attempt, self._retries, url, e)
                    if attempt < self._retries:
                        await asyncio.sleep(self._backoff_base * 2 ** (attempt - 1))
        logger.error("webhook 최종 실패(포기): %s (aiRoomId=%s, status=%s)",
                     url, payload.get("aiRoomId"), payload.get("status"))
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_webhook_notifier.py -v`
Expected: 3 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/domain/webhook_interfaces.py app/infrastructure/webhook/client.py tests/test_webhook_notifier.py
git commit -m "[feature] AbstractWebhookNotifier 포트 + httpx 어댑터 (재시도·실패 삼킴)"
```

---

### Task 4: Facade 확장 — accept_analysis / set_status / 기존 Room 갱신 analyze

**Files:**
- Modify: `app/application/facades/reconstruction_facade.py`
- Test: `tests/test_facade_flow.py` (추가)

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_facade_flow.py` 끝에 추가:

```python
async def test_accept_analysis_presaves_analyzing_room(repo, facade):
    req = _request()
    room = await facade.accept_analysis(req, webhook_url="https://be/api/webhook")
    saved = repo.rooms[req.room_id]
    assert room.id == req.room_id
    assert saved.status == RoomStatus.ANALYZING
    assert saved.webhook_url == "https://be/api/webhook"
    assert saved.image_paths == req.image_paths


async def test_analyze_updates_presaved_room_and_keeps_webhook_url(repo, facade):
    req = _request()
    await facade.accept_analysis(req, webhook_url="https://be/api/webhook")
    resp = await facade.analyze(req)
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.PENDING_CORRECTION
    assert room.webhook_url == "https://be/api/webhook"  # 선저장 URL 보존
    assert len(room.final_vertices) == 8


async def test_set_status_marks_failed(repo, facade):
    req = _request()
    await facade.accept_analysis(req, webhook_url=None)
    await facade.set_status(req.room_id, RoomStatus.FAILED)
    assert repo.rooms[req.room_id].status == RoomStatus.FAILED


async def test_set_status_unknown_room_raises(facade):
    from app.core.exceptions import RoomNotFoundError
    with pytest.raises(RoomNotFoundError):
        await facade.set_status(uuid4(), RoomStatus.FAILED)
```

(pytest-asyncio auto mode — 데코레이터 불요. 기존 파일이 `@pytest.mark.asyncio` 를 쓰지만 auto mode 에서 무해.)

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_facade_flow.py -v -k "accept or set_status or presaved"`
Expected: FAIL (`accept_analysis` 속성 없음)

- [ ] **Step 3: 구현** — `reconstruction_facade.py`:

`analyze` 메서드 위(클래스 안, `# ── Phase 1` 주석 아래)에 추가:

```python
    async def accept_analysis(self, request: RoomRequest, webhook_url: str | None) -> Room:
        """202 접수용 선저장 — status=ANALYZING 껍데기 Room. 결과는 analyze 가 채운다."""
        room = Room(
            id=request.room_id,
            name=request.name,
            user_id=request.user_id,
            status=RoomStatus.ANALYZING,
            image_paths=request.image_paths,
            webhook_url=webhook_url,
        )
        return await self._room_repo.save(room)

    async def set_status(self, room_id: UUID, status: RoomStatus) -> Room:
        room = await self._room_repo.find_by_id(room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {room_id}")
        room.status = status
        return await self._room_repo.update(room)
```

`analyze` 끝부분의 저장 로직을 기존-Room 갱신 지원으로 교체 — 기존:

```python
        room = Room(
            id=request.room_id,
            ...
            recon_meta=result.get("meta"),
        )
        saved = await self._room_repo.save(room)
        return self._to_response(saved)
```

교체:

```python
        existing = await self._room_repo.find_by_id(request.room_id)
        room = Room(
            id=request.room_id,
            name=request.name,
            user_id=request.user_id,
            status=RoomStatus.PENDING_CORRECTION,
            image_paths=request.image_paths,
            ai_vertices=ai_vertices,
            ai_edges=ai_edges,
            final_vertices=final_vertices,
            final_edges=final_edges,
            recon_meta=result.get("meta"),
            webhook_url=request.webhook_url or (existing.webhook_url if existing else None),
        )
        saved = await (
            self._room_repo.update(room) if existing else self._room_repo.save(room)
        )
        return self._to_response(saved)
```

- [ ] **Step 4: 통과 확인 (기존 flow 회귀 포함)**

Run: `poetry run pytest tests/test_facade_flow.py -v`
Expected: 전부 PASS

- [ ] **Step 5: 커밋**

```bash
git add app/application/facades/reconstruction_facade.py tests/test_facade_flow.py
git commit -m "[feature] facade accept_analysis/set_status + analyze 선저장 Room 갱신"
```

---

### Task 5: 백그라운드 잡 — AnalyzeAndNotify / ReconstructAndNotify

**Files:**
- Create: `app/application/use_cases/notify_jobs.py`
- Modify: `app/application/use_cases/__init__.py` (재노출)
- Test: `tests/test_notify_jobs.py`

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_notify_jobs.py`:

```python
import json
from uuid import uuid4

from fakes import FakeImageHandler, FakeRoomRepository

from app.application.facades import ReconstructionFacade
from app.application.use_cases.notify_jobs import AnalyzeAndNotify, ReconstructAndNotify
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
    async def register(self, images, depths, layouts):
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
    await facade.accept_analysis(req, webhook_url=URL)

    await AnalyzeAndNotify(facade, spy).run(req, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.PENDING_CORRECTION
    (url, payload), = spy.sent
    assert url == URL
    assert payload["status"] == "WAITING_FOR_CORRECTION"
    assert payload["aiRoomId"] == str(req.room_id)
    data = json.loads(payload["roomDataJson"])
    assert len(data["aiVertices"]) > 0 and len(data["aiEdges"]) > 0


async def test_analyze_job_failure_marks_failed_and_sends_failed():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo, strategy=BoomStrategy())
    req = _request()
    await facade.accept_analysis(req, webhook_url=URL)

    await AnalyzeAndNotify(facade, spy).run(req, URL)  # 예외를 올리면 안 된다

    assert repo.rooms[req.room_id].status == RoomStatus.FAILED
    (_, payload), = spy.sent
    assert payload["status"] == "FAILED" and payload["roomDataJson"] is None


async def test_reconstruct_job_success_sends_success():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req, webhook_url=URL)
    await facade.analyze(req)

    await ReconstructAndNotify(facade, spy).run(req.room_id, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.COMPLETED
    (url, payload), = spy.sent
    assert payload["status"] == "SUCCESS"
    data = json.loads(payload["roomDataJson"])
    assert len(data["finalVertices"]) == 8 and len(data["finalEdges"]) == 12


async def test_reconstruct_job_failure_marks_failed():
    repo, spy = FakeRoomRepository(), SpyNotifier()
    facade = _facade(repo)
    req = _request()
    await facade.accept_analysis(req, webhook_url=URL)
    # analyze 없이 corrected 상태 조작 → recon_meta 부재로 reconstruct 실패 유도
    repo.rooms[req.room_id].is_corrected = True

    await ReconstructAndNotify(facade, spy).run(req.room_id, URL)

    assert repo.rooms[req.room_id].status == RoomStatus.FAILED
    (_, payload), = spy.sent
    assert payload["status"] == "FAILED"
```

- [ ] **Step 2: 실패 확인**

Run: `poetry run pytest tests/test_notify_jobs.py -v`
Expected: FAIL (ModuleNotFoundError `notify_jobs`)

- [ ] **Step 3: 구현**

`app/application/use_cases/notify_jobs.py`:

```python
"""비동기 백그라운드 잡 — 추론 실행 후 결과를 webhook 으로 통지한다.

202 접수 후 BackgroundTasks 로 실행된다. 어떤 예외도 밖으로 올리지 않는다:
실패 시 Room 을 FAILED 로 저장하고 FAILED webhook 을 보낸다 (BE 폴링 복구 가능).
"""
import logging
from uuid import UUID

from app.application.facades import ReconstructionFacade
from app.domain.models import RoomStatus
from app.domain.schemas import RoomRequest
from app.domain.webhook_interfaces import AbstractWebhookNotifier
from app.infrastructure.webhook.payload import (
    build_analysis_payload,
    build_failure_payload,
    build_reconstruction_payload,
)

logger = logging.getLogger("metaround.ai.webhook")


class AnalyzeAndNotify:
    def __init__(self, facade: ReconstructionFacade, notifier: AbstractWebhookNotifier) -> None:
        self._facade = facade
        self._notifier = notifier

    async def run(self, request: RoomRequest, webhook_url: str) -> None:
        try:
            resp = await self._facade.analyze(request)
            payload = build_analysis_payload(request.room_id, resp.ai_vertices, resp.ai_edges)
        except Exception:
            logger.exception("analyze 백그라운드 실패: room=%s", request.room_id)
            await self._mark_failed(request.room_id)
            payload = build_failure_payload(request.room_id)
        await self._notifier.notify(webhook_url, payload)

    async def _mark_failed(self, room_id: UUID) -> None:
        try:
            await self._facade.set_status(room_id, RoomStatus.FAILED)
        except Exception:
            logger.exception("FAILED 상태 저장 실패: room=%s", room_id)


class ReconstructAndNotify:
    def __init__(self, facade: ReconstructionFacade, notifier: AbstractWebhookNotifier) -> None:
        self._facade = facade
        self._notifier = notifier

    async def run(self, room_id: UUID, webhook_url: str) -> None:
        try:
            resp = await self._facade.reconstruct_3d(room_id)
            payload = build_reconstruction_payload(room_id, resp.final_vertices, resp.final_edges)
        except Exception:
            logger.exception("reconstruct 백그라운드 실패: room=%s", room_id)
            try:
                await self._facade.set_status(room_id, RoomStatus.FAILED)
            except Exception:
                logger.exception("FAILED 상태 저장 실패: room=%s", room_id)
            payload = build_failure_payload(room_id)
        await self._notifier.notify(webhook_url, payload)
```

`app/application/use_cases/__init__.py` 재노출에 추가 (기존 스타일 확인 후):

```python
from .notify_jobs import AnalyzeAndNotify, ReconstructAndNotify
```

- [ ] **Step 4: 통과 확인**

Run: `poetry run pytest tests/test_notify_jobs.py -v`
Expected: 4 PASS
(주의: `MockRegistrationStrategy.register` 시그니처가 다르면 `BoomStrategy` 를 실제 시그니처에 맞출 것 — `app/infrastructure/ai/strategies.py` 확인.)

- [ ] **Step 5: 커밋**

```bash
git add app/application/use_cases/notify_jobs.py app/application/use_cases/__init__.py tests/test_notify_jobs.py
git commit -m "[feature] AnalyzeAndNotify/ReconstructAndNotify 백그라운드 잡"
```

---

### Task 6: 엔드포인트 202 전환 + DI 배선 + 전체 검증

**Files:**
- Modify: `app/core/dependencies.py`
- Modify: `app/interfaces/api/v1/endpoints.py`
- Modify: `CLAUDE.md` (계약 변경 문서화)

- [ ] **Step 1: DI — notifier 싱글턴 + 자기-세션 백그라운드 러너** (`app/core/dependencies.py`)

싱글턴 블록에 추가:

```python
from app.infrastructure.webhook.client import HttpWebhookNotifier

_webhook_notifier = HttpWebhookNotifier()
```

파일 끝에 추가 (background task 는 요청 세션이 닫힌 뒤 실행되므로 **자기 세션**을 연다):

```python
# ── Webhook 백그라운드 러너 ────────────────────────────────────────────
# FastAPI ≥0.106: yield 의존성 세션은 background task 전에 닫힌다 —
# 잡은 AsyncSessionFactory 로 자기 세션/파사드를 새로 조립한다.
async def run_analysis_background(request, webhook_url: str) -> None:
    from app.application.use_cases.notify_jobs import AnalyzeAndNotify

    async with AsyncSessionFactory() as session:
        facade = ReconstructionFacade(
            registration_strategy=_registration_strategy,
            room_repo=SQLRoomRepository(session),
            image_handler=_image_handler,
        )
        await AnalyzeAndNotify(facade, _webhook_notifier).run(request, webhook_url)


async def run_reconstruction_background(room_id, webhook_url: str) -> None:
    from app.application.use_cases.notify_jobs import ReconstructAndNotify

    async with AsyncSessionFactory() as session:
        facade = ReconstructionFacade(
            registration_strategy=_registration_strategy,
            room_repo=SQLRoomRepository(session),
            image_handler=_image_handler,
        )
        await ReconstructAndNotify(facade, _webhook_notifier).run(room_id, webhook_url)
```

- [ ] **Step 2: 엔드포인트 전환** (`app/interfaces/api/v1/endpoints.py`)

import 추가/변경:

```python
from fastapi import APIRouter, BackgroundTasks, Depends

from app.core.config import get_settings
from app.core.dependencies import (
    get_reconstruction_facade,
    get_save_correction,
    run_analysis_background,
    run_reconstruction_background,
)
from app.domain.schemas import RoomRequest, RoomResponse
from app.domain.schemas.room_schemas import AckResponse
```

`analyze_room` 교체:

```python
@router.post(
    "/rooms/analyze",
    response_model=AckResponse,
    status_code=202,
    summary="Phase 1 — 멀티뷰 3D 추론 접수 (비동기)",
    responses={
        202: {"description": "접수 완료 — 결과는 webhook(WAITING_FOR_CORRECTION|FAILED)으로 통지"},
    },
)
async def analyze_room(
    request: RoomRequest,
    background_tasks: BackgroundTasks,
    facade: Annotated[ReconstructionFacade, Depends(get_reconstruction_facade)],
) -> AckResponse:
    """
    이미지 경로를 접수하고 즉시 202 를 반환합니다. 멀티뷰 3D 추론은 백그라운드에서
    실행되며, 완료/실패 시 webhook URL(요청 `webhookUrl` > 환경 `WEBHOOK_URL`)로
    `AiWebhookRequest` 페이로드를 POST 합니다.

    - 접수 시 Room 이 `analyzing` 상태로 선저장됩니다 (`GET /rooms/{id}` 폴링 가능).
    - 완료: status `WAITING_FOR_CORRECTION`, roomDataJson=`{"aiVertices":[...],"aiEdges":[...]}`
    - 실패: status `FAILED`, roomDataJson=null
    """
    webhook_url = request.webhook_url or get_settings().webhook_url
    await facade.accept_analysis(request, webhook_url)
    background_tasks.add_task(run_analysis_background, request, webhook_url)
    return AckResponse(room_id=request.room_id, status="ANALYZING")
```

`reconstruct_room` 교체:

```python
@router.post(
    "/rooms/{room_id}/reconstruct",
    response_model=AckResponse,
    status_code=202,
    summary="Phase 2 — 3D 재구성 접수 (비동기)",
    responses={
        202: {"description": "접수 완료 — 결과는 webhook(SUCCESS|FAILED)으로 통지"},
        404: {"description": "Room을 찾을 수 없음"},
    },
)
async def reconstruct_room(
    room_id: UUID,
    background_tasks: BackgroundTasks,
    facade: Annotated[ReconstructionFacade, Depends(get_reconstruction_facade)],
) -> AckResponse:
    """
    3D lift 를 접수하고 즉시 202 를 반환합니다. 완료/실패 시 analyze 때 저장된
    webhook URL 로 결과를 POST 합니다.

    - 완료: status `SUCCESS`, roomDataJson=`{"finalVertices":[...],"finalEdges":[...]}`
    - 실패: status `FAILED`, roomDataJson=null
    """
    room = await facade.set_status(room_id, RoomStatus.RECONSTRUCTING)  # 부재 시 404
    webhook_url = room.webhook_url or get_settings().webhook_url
    background_tasks.add_task(run_reconstruction_background, room_id, webhook_url)
    return AckResponse(room_id=room_id, status="RECONSTRUCTING")
```

`RoomStatus` import 추가: `from app.domain.models import RoomStatus`.
(`facade.set_status` 는 `RoomNotFoundError` 를 올리고 기존 예외 핸들러가 404 로 매핑 —
`app/core/exceptions.py`/`main.py` 핸들러 등록을 확인하고, 없으면 기존 get_room 404 처리 방식을 따른다.)

- [ ] **Step 3: 전체 테스트 + lint + type check**

Run: `poetry run pytest && poetry run ruff check . && poetry run mypy app`
Expected: 기존 실패 2개(`test_mock_models.py` determinism — 사전 존재 이슈) 외 전부 PASS, ruff/mypy 클린

- [ ] **Step 4: 스모크 (서버 기동 + curl)**

```bash
poetry run uvicorn app.main:app --port 8000 &   # mock 전략, .env 불요
sleep 3
# 로컬 webhook 수신기 없이도 202 ack 확인 (webhook 은 재시도 후 로그 포기 — 정상)
curl -s -X POST localhost:8000/api/v1/rooms/analyze -H 'Content-Type: application/json' \
  -d '{"roomId":"550e8400-e29b-41d4-a716-446655440000","roomName":"거실","userId":"123e4567-e89b-12d3-a456-426614174000","imagePaths":["tests 에 있는 실제 이미지 경로 또는 존재 파일"],"webhookUrl":"http://localhost:9/api/webhook"}'
```

Expected: `{"roomId":"550e8400-...","status":"ANALYZING"}` (202). 서버 로그에 webhook 재시도/포기 로그.
(DB 미가동 환경이면 이 스텝은 생략하고 로그로 대체 — 테스트 스위트가 계약을 이미 검증.)

- [ ] **Step 5: 문서 — CLAUDE.md Project Overview 의 2-Phase 파이프라인 설명에 비동기 전환 반영**

Phase 1/Phase 2 항목에 추가: analyze/reconstruct 는 **202 접수 + webhook 통지**(`WEBHOOK_URL` 폴백, 요청 `webhookUrl` 우선), 상태 매핑 `pending_correction→WAITING_FOR_CORRECTION`, `completed→SUCCESS`, 실패→`FAILED`. 기존 DB 에는 `ALTER TABLE rooms ADD COLUMN webhook_url VARCHAR(512) NULL` 수동 적용 필요 명시.

- [ ] **Step 6: 커밋**

```bash
git add app/core/dependencies.py app/interfaces/api/v1/endpoints.py CLAUDE.md
git commit -m "[feature] analyze/reconstruct 202 비동기 전환 + webhook 통지 배선"
```

---

## Self-Review 결과

- 스펙 커버리지: URL 소스(요청+폴백) T1/T6, Room 저장 T1/T4, 포트/어댑터 T3, 페이로드 계약 T2, 202 전환 T6, FAILED 통지 T5, 재시도/삼킴 T3, 테스트 요건 T2–T5 — 전부 매핑됨.
- 세션 수명 함정(FastAPI ≥0.106 yield teardown 순서)은 T6 러너가 자기 세션으로 회피.
- `MockRegistrationStrategy.register` 시그니처는 T5 Step 4 에 확인 지시 포함.
