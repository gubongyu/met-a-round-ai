from uuid import UUID

from pydantic import Field

from app.domain.models.room import RoomStatus

from .base import CamelModel
from .edge_schemas import EdgeDTO
from .vertex_schemas import VertexDTO


class RoomRequest(CamelModel):
    room_id: UUID = Field(..., description="Spring Boot 백엔드가 발급한 Room ID")
    # Spring 계약은 roomName — 필드명이 달라 명시적 alias.
    name: str = Field(..., alias="roomName", description="방 이름")
    user_id: UUID = Field(..., description="요청 사용자 ID")
    # NOTE: Spring AiRenderRequest는 originalImageUrl(단일 URL)을 보낸다.
    # 여기는 구조(경로 리스트)를 유지하고 casing만 imagePaths로 노출한다 — 잔여 불일치.
    image_paths: list[str] = Field(..., min_length=1, description="백엔드가 저장한 이미지 로컬 경로 목록")
    # BE webhook 콜백 URL (없으면 .env WEBHOOK_URL 폴백)
    webhook_url: str | None = Field(None, description="분석/재구성 완료 통지를 받을 BE webhook URL")

    model_config = {
        "json_schema_extra": {
            "example": {
                "roomId": "550e8400-e29b-41d4-a716-446655440000",
                "roomName": "거실",
                "userId": "123e4567-e89b-12d3-a456-426614174000",
                "imagePaths": [
                    "/uploads/rooms/img_001.jpg",
                    "/uploads/rooms/img_002.jpg",
                    "/uploads/rooms/img_003.jpg",
                ],
            }
        }
    }


class RoomResponse(CamelModel):
    id: UUID
    # 응답에서도 Spring roomName 키에 맞춘다.
    name: str = Field(..., alias="roomName")
    user_id: UUID
    status: RoomStatus
    # Phase 1 — 이미지별 2D 분석 결과
    ai_vertices: list[VertexDTO] = []
    ai_edges: list[EdgeDTO] = []
    # 사용자 수정본
    corrected_vertices: list[VertexDTO] = []
    corrected_edges: list[EdgeDTO] = []
    is_corrected: bool = False
    # Phase 2 — 최종 3D 결과
    final_vertices: list[VertexDTO] = []
    final_edges: list[EdgeDTO] = []


class ReconstructionRequest(CamelModel):
    """Phase 2 정합 트리거 요청."""
    room_id: UUID = Field(..., description="정합 대상 Room ID")


class AckResponse(CamelModel):
    """비동기 접수 응답 (202) — 결과는 webhook 으로 통지."""
    room_id: UUID
    status: str  # BE 상태 문자열 — ANALYZING·RECONSTRUCTING (멱등/replay 시 현재 상태)
