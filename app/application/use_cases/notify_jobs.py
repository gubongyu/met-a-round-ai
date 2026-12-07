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
    PHASE_ANALYZE,
    PHASE_RECONSTRUCT,
    build_analysis_payload,
    build_current_state_payload,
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
            payload = build_failure_payload(request.room_id, PHASE_ANALYZE)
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
            payload = build_failure_payload(room_id, PHASE_RECONSTRUCT)
        await self._notifier.notify(webhook_url, payload)


class RenotifyCurrentState:
    """analyze replay — 이미 끝난 작업의 현재 결과를 재추론 없이 webhook 으로 다시 보낸다.

    BE Outbox 는 at-least-once 라 같은 작업을 재전송한다. 진행 중이면 보내지 않는다
    (완료 시 원래 잡이 통지). BE 는 상태 역행을 막으므로 중복 통지는 안전하다.
    """

    def __init__(self, facade: ReconstructionFacade, notifier: AbstractWebhookNotifier) -> None:
        self._facade = facade
        self._notifier = notifier

    async def run(self, room_id: UUID, webhook_url: str) -> None:
        try:
            payload = build_current_state_payload(await self._facade.get_room(room_id))
        except Exception:
            logger.exception("replay 재통지 조회 실패: room=%s", room_id)
            return
        if payload is not None:
            await self._notifier.notify(webhook_url, payload)
