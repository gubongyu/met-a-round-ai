from collections.abc import AsyncGenerator
from typing import Annotated
from uuid import UUID

from fastapi import BackgroundTasks, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.application.facades import ReconstructionFacade
from app.application.use_cases import SaveCorrection
from app.core.config import get_settings
from app.core.service_auth import service_key_headers
from app.domain.schemas import RoomRequest
from app.domain.strategies.layout_base import AbstractLayoutStrategy
from app.domain.strategies.registration_base import AbstractRegistrationStrategy
from app.infrastructure.ai import (
    Da3FootprintRegistrationStrategy,
    DepthAnythingStrategy,
    FinalSingleViewStrategy,
    HawpCornerStrategy,
    HybridConsensusStrategy,
    Led2NetStrategy,
    MastrHybridStrategy,
    RegistrationStrategy,
    TcMaxCornerStrategy,
    VggtRegistrationStrategy,
)
from app.infrastructure.persistence.database import AsyncSessionFactory
from app.infrastructure.persistence.room_repository import SQLRoomRepository
from app.infrastructure.storage.image_handler import ImageHandler
from app.infrastructure.webhook.client import HttpWebhookNotifier


def _build_layout_strategy() -> AbstractLayoutStrategy:
    """settings.layout_strategy 로 layout 구현을 선택한다 (기본: mock/led2net)."""
    name = get_settings().layout_strategy.lower()
    if name == "single_view_final":
        return FinalSingleViewStrategy()
    if name == "tcmax":
        return TcMaxCornerStrategy()
    if name == "hawp":
        return HawpCornerStrategy()
    return Led2NetStrategy()  # "mock" | "led2net" — MockLayoutModel 기반


def _build_registration_strategy() -> AbstractRegistrationStrategy:
    """settings.registration_strategy 로 Phase 2 정합 구현을 선택한다 (기본: mock)."""
    name = get_settings().registration_strategy.lower()
    if name == "vggt":
        return VggtRegistrationStrategy()
    if name == "hybrid_consensus":
        return HybridConsensusStrategy()
    if name == "hybrid_mastr":
        return MastrHybridStrategy()
    if name == "da3_footprint":
        return Da3FootprintRegistrationStrategy()
    return RegistrationStrategy()  # "mock" — MockRegistrationModel 기반


# ── 앱 수명 동안 단일 인스턴스 유지 (모델 로드 비용 방지) ──────────────
_depth_strategy        = DepthAnythingStrategy()
_layout_strategy       = _build_layout_strategy()
_registration_strategy = _build_registration_strategy()
# BE 내부 API(원본 사진·webhook)는 X-AI-Service-Key 를 요구 — 신뢰 origin 에만 붙인다.
_image_handler         = ImageHandler(headers_for=service_key_headers)
_webhook_notifier      = HttpWebhookNotifier(headers_for=service_key_headers)

# 이 프로세스에서 실행 대기/중인 analyze 잡. 서버 재시작으로 BackgroundTasks 가 유실돼
# DB 에 analyzing 으로 남은 Room(고아)을 replay/재접수 시 판별해 재실행한다.
_analysis_in_flight: set[UUID] = set()


# ── DB 세션 — 요청마다 새 세션 생성 ────────────────────────────────────
# 커밋은 repository 쓰기 메서드(save/update/delete)에서 **응답 반환 전에** 수행한다.
# (의존성 teardown 에서 커밋하면 FastAPI 가 응답을 보낸 뒤 커밋하므로,
#  analyze 201 직후 들어온 correction 이 커밋 전 상태를 읽어 404 가 나는 race 가 생긴다.)
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionFactory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


DBSession = Annotated[AsyncSession, Depends(get_db_session)]


# ── Facade ─────────────────────────────────────────────────────────────
async def get_reconstruction_facade(session: DBSession) -> ReconstructionFacade:
    return ReconstructionFacade(
        registration_strategy=_registration_strategy,
        room_repo=SQLRoomRepository(session),
        image_handler=_image_handler,
    )


# ── Use Cases ──────────────────────────────────────────────────────────
async def get_save_correction(session: DBSession) -> SaveCorrection:
    return SaveCorrection(SQLRoomRepository(session))


# ── Webhook 백그라운드 러너 ────────────────────────────────────────────
# FastAPI ≥0.106: yield 의존성 세션은 background task 실행 전에 닫힌다 —
# 잡은 AsyncSessionFactory 로 자기 세션/파사드를 새로 조립한다.
def _build_background_facade(session: AsyncSession) -> ReconstructionFacade:
    return ReconstructionFacade(
        registration_strategy=_registration_strategy,
        room_repo=SQLRoomRepository(session),
        image_handler=_image_handler,
    )


def analysis_in_flight(room_id: UUID) -> bool:
    return room_id in _analysis_in_flight


def schedule_analysis(
    background_tasks: BackgroundTasks, request: RoomRequest, webhook_url: str
) -> None:
    """analyze 잡 예약 — 예약 시점부터 in-flight 로 표시(응답~실행 사이 중복 접수 차단)."""
    _analysis_in_flight.add(request.room_id)
    background_tasks.add_task(run_analysis_background, request, webhook_url)


async def run_analysis_background(request: RoomRequest, webhook_url: str) -> None:
    from app.application.use_cases import AnalyzeAndNotify

    _analysis_in_flight.add(request.room_id)
    try:
        async with AsyncSessionFactory() as session:
            await AnalyzeAndNotify(
                _build_background_facade(session), _webhook_notifier
            ).run(request, webhook_url)
    finally:
        _analysis_in_flight.discard(request.room_id)


async def run_renotify_background(room_id: UUID, webhook_url: str) -> None:
    from app.application.use_cases import RenotifyCurrentState

    async with AsyncSessionFactory() as session:
        await RenotifyCurrentState(
            _build_background_facade(session), _webhook_notifier
        ).run(room_id, webhook_url)


async def run_reconstruction_background(room_id: UUID, webhook_url: str) -> None:
    from app.application.use_cases import ReconstructAndNotify

    async with AsyncSessionFactory() as session:
        await ReconstructAndNotify(
            _build_background_facade(session), _webhook_notifier
        ).run(room_id, webhook_url)
