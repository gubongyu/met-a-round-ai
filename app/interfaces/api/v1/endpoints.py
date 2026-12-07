from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends

from app.application.facades import ReconstructionFacade
from app.application.use_cases import CorrectionRequest, SaveCorrection
from app.core.config import get_settings
from app.core.dependencies import (
    analysis_in_flight,
    get_reconstruction_facade,
    get_save_correction,
    run_reconstruction_background,
    run_renotify_background,
    schedule_analysis,
)
from app.core.exceptions import RepositoryError
from app.core.service_auth import require_service_key
from app.domain.models import RoomStatus
from app.domain.schemas import RoomRequest, RoomResponse
from app.domain.schemas.correction_schemas import CorrectionRequestDTO
from app.domain.schemas.room_schemas import AckResponse
from app.infrastructure.webhook.payload import be_status

# BE AiServerClient 는 모든 요청에 X-AI-Service-Key 를 붙인다 (AI_SERVICE_KEY 미설정 시 통과).
router = APIRouter(
    prefix="/v1", tags=["Rooms"], dependencies=[Depends(require_service_key)]
)


# ── Phase 1: 멀티뷰 3D 추론 + 뷰별 2D 투영 ────────────────────────────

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
    이미지 경로를 접수하고 즉시 202 를 반환합니다. 멀티뷰 3D 추론(registration 전략)은
    백그라운드에서 실행되며, 완료/실패 시 webhook URL(요청 `webhookUrl` > 환경
    `WEBHOOK_URL`)로 `AiWebhookRequest` 페이로드를 POST 합니다.

    - 접수 시 Room 이 `analyzing` 상태로 선저장됩니다 (`GET /rooms/{id}` 폴링 가능).
    - 완료: status `WAITING_FOR_CORRECTION`, roomDataJson=`{"aiVertices":[...],"aiEdges":[...]}`
      (뷰별 2D 투영점 — `imageIndex`/`sourceVertexId` 포함)
    - 실패: status `FAILED`, roomDataJson=null
    """
    return await _accept_analysis(request, background_tasks, facade, replay=False)


@router.post(
    "/rooms/analyze/replay",
    response_model=AckResponse,
    status_code=202,
    summary="Phase 1 — 기존 분석 작업 재전송 (BE Outbox replay)",
    responses={
        202: {"description": "접수/재생 완료 — 현재 상태를 반환하고 필요 시 webhook 재통지"},
    },
)
async def replay_analysis(
    request: RoomRequest,
    background_tasks: BackgroundTasks,
    facade: Annotated[ReconstructionFacade, Depends(get_reconstruction_facade)],
) -> AckResponse:
    """
    BE 가 옛 Outbox 이벤트(사진 4장 미만·중복 등 신규 접수 규칙 밖)를 재전송할 때 쓰는 경로.
    `analyze` 와 같은 body 이며 사진 장수/중복 제약이 없다.

    - Room 없음: 신규로 접수해 분석한다 (`analyze` 와 동일).
    - 분석 중: 재실행하지 않고 `ANALYZING` 반환. 단 서버 재시작으로 잡이 유실된 경우 재실행.
    - 완료/실패 상태: 재추론 없이 현재 결과를 webhook 으로 **다시 통지**하고 현재 상태 반환.
    """
    return await _accept_analysis(request, background_tasks, facade, replay=True)


async def _accept_analysis(
    request: RoomRequest,
    background_tasks: BackgroundTasks,
    facade: ReconstructionFacade,
    *,
    replay: bool,
) -> AckResponse:
    """roomId 기준 멱등 접수 — BE Outbox at-least-once 재전송에도 분석은 한 번만 돈다."""
    webhook_url = request.webhook_url or get_settings().webhook_url
    existing = await facade.find_room(request.room_id)
    if existing is None:
        try:
            await facade.accept_analysis(request)
        except RepositoryError:
            # 동시 중복 접수 — 먼저 저장된 쪽이 이겼으면 그 상태를 돌려준다.
            existing = await facade.find_room(request.room_id)
            if existing is None:
                raise
            return AckResponse(room_id=request.room_id, status=be_status(existing.status))
        schedule_analysis(background_tasks, request, webhook_url)
        return AckResponse(room_id=request.room_id, status="ANALYZING")

    if existing.status == RoomStatus.ANALYZING and not analysis_in_flight(request.room_id):
        # 고아 작업(서버 재시작으로 BackgroundTasks 유실) — 같은 Room 으로 재실행
        schedule_analysis(background_tasks, request, webhook_url)
    elif replay:
        background_tasks.add_task(run_renotify_background, request.room_id, webhook_url)
    return AckResponse(room_id=request.room_id, status=be_status(existing.status))


# ── Room 조회 & 수정 ────────────────────────────────────────────────────

@router.get(
    "/rooms/{room_id}",
    response_model=RoomResponse,
    summary="Room 조회",
    responses={
        200: {"description": "Room 정보 및 분석 결과 반환"},
        404: {"description": "Room을 찾을 수 없음"},
    },
)
async def get_room(
    room_id: UUID,
    facade: Annotated[ReconstructionFacade, Depends(get_reconstruction_facade)],
) -> RoomResponse:
    """Room ID로 현재 분석 상태 및 결과를 조회합니다."""
    return await facade.get_room(room_id)


@router.patch(
    "/rooms/{room_id}/correction",
    response_model=RoomResponse,
    summary="사용자 수정 데이터 저장",
    responses={
        200: {"description": "수정 데이터 저장 완료 — corrected_vertices/edges 갱신"},
        404: {"description": "Room을 찾을 수 없음"},
    },
)
async def save_correction(
    room_id: UUID,
    body: CorrectionRequestDTO,
    use_case: Annotated[SaveCorrection, Depends(get_save_correction)],
) -> RoomResponse:
    """
    사용자가 수정한 2D vertices/edges를 저장합니다.

    - AI 분석 결과(`ai_vertices/edges`)는 보존되며, 수정본은 별도 필드(`corrected_*`)에 저장됩니다.
    - Phase 2 lift 시 수정본이 우선 사용됩니다.
    - vertices 는 `imageIndex` 와 `sourceVertexId`(새로 추가한 점은 null)를 반드시 포함해야 reconstruct 에서 3D 반영이 가능합니다.
    """
    req = CorrectionRequest(
        room_id=room_id,
        vertices=body.vertices,
        edges=body.edges,
    )
    return await use_case.execute(req)


# ── Phase 2: 수정본 3D lift → final 확정 ────────────────────────────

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
    3D lift 를 접수하고 즉시 202 를 반환합니다. 재추론 없이 사용자 수정본(이동·삭제·추가)을
    저장된 카메라/평면으로 3D lift 해 `final_vertices/edges`를 확정하고, 완료/실패 시
    환경 설정 `WEBHOOK_URL` 로 결과를 POST 합니다.

    - 완료: status `SUCCESS`, roomDataJson=`{"finalVertices":[...],"finalEdges":[...]}`
    - 실패: status `FAILED`, roomDataJson=null
    """
    await facade.set_status(room_id, RoomStatus.RECONSTRUCTING)  # 부재 시 404
    webhook_url = get_settings().webhook_url
    background_tasks.add_task(run_reconstruction_background, room_id, webhook_url)
    return AckResponse(room_id=room_id, status="RECONSTRUCTING")
