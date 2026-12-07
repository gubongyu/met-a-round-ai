"""Spring BE `AiWebhookRequest` 계약 페이로드 빌더.

renderStatus 매핑 단일 출처:
  analyze 완료     → WAITING_FOR_CORRECTION (RoomStatus.PENDING_CORRECTION)
  reconstruct 완료 → SUCCESS (RoomStatus.COMPLETED)
  추론 실패        → FAILED
phase 는 어느 단계의 결과인지 — ANALYZE(analyze) | RECONSTRUCT(reconstruct). FAILED 도 단계를 싣는다
(BE 가 phase 로 결과를 분석/재구성 슬롯에 저장 — 없으면 결과가 저장되지 않는다).
roomDataJson 은 camelCase 키의 JSON **문자열**(이중 인코딩) — Spring 계약 그대로.
"""
import json
from typing import Any
from uuid import UUID

from app.domain.models.room import RoomStatus
from app.domain.schemas import RoomResponse
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO

PHASE_ANALYZE = "ANALYZE"
PHASE_RECONSTRUCT = "RECONSTRUCT"


def _base(
    room_id: UUID, status: str, phase: str, room_data_json: str | None
) -> dict[str, Any]:
    return {
        "aiRoomId": str(room_id),
        "status": status,
        "phase": phase,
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
) -> dict[str, Any]:
    return _base(
        room_id, "WAITING_FOR_CORRECTION", PHASE_ANALYZE,
        _room_data_json("aiVertices", "aiEdges", vertices, edges),
    )


def build_reconstruction_payload(
    room_id: UUID, vertices: list[VertexDTO], edges: list[EdgeDTO]
) -> dict[str, Any]:
    return _base(
        room_id, "SUCCESS", PHASE_RECONSTRUCT,
        _room_data_json("finalVertices", "finalEdges", vertices, edges),
    )


def build_failure_payload(room_id: UUID, phase: str) -> dict[str, Any]:
    return _base(room_id, "FAILED", phase, None)


# RoomStatus → BE 상태 문자열 (202 Ack·replay 재통지 공용)
_BE_STATUS = {
    RoomStatus.ANALYZING: "ANALYZING",
    RoomStatus.PENDING_CORRECTION: "WAITING_FOR_CORRECTION",
    RoomStatus.RECONSTRUCTING: "RECONSTRUCTING",
    RoomStatus.COMPLETED: "SUCCESS",
    RoomStatus.FAILED: "FAILED",
}


def be_status(status: RoomStatus) -> str:
    return _BE_STATUS[status]


def build_current_state_payload(room: RoomResponse) -> dict[str, Any] | None:
    """저장된 Room 의 현재 결과를 webhook 페이로드로 — 진행 중(analyzing/reconstructing)이면 None."""
    if room.status == RoomStatus.PENDING_CORRECTION:
        return build_analysis_payload(room.id, room.ai_vertices, room.ai_edges)
    if room.status == RoomStatus.COMPLETED:
        return build_reconstruction_payload(room.id, room.final_vertices, room.final_edges)
    if room.status == RoomStatus.FAILED:
        # 실패 단계는 저장하지 않으므로 분석 결과 유무로 추정 — 있으면 분석은 끝났고 재구성이 실패한 것.
        phase = PHASE_RECONSTRUCT if room.ai_vertices else PHASE_ANALYZE
        return build_failure_payload(room.id, phase)
    return None
