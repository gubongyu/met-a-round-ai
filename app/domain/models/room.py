from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID, uuid4


class RoomStatus(StrEnum):
    ANALYZING          = "analyzing"
    PENDING_CORRECTION = "pending_correction"
    RECONSTRUCTING     = "reconstructing"
    COMPLETED          = "completed"
    FAILED             = "failed"


@dataclass
class Room:
    id: UUID = field(default_factory=uuid4)
    name: str = ""
    user_id: UUID = field(default_factory=uuid4)
    status: RoomStatus = RoomStatus.ANALYZING
    image_paths: list[str] = field(default_factory=list)   # 백엔드가 저장한 이미지 경로 목록
    # Phase 1 — 이미지별 2D 분석 결과
    ai_vertices: list = field(default_factory=list)
    ai_edges: list = field(default_factory=list)
    # 사용자 수정본
    corrected_vertices: list = field(default_factory=list)
    corrected_edges: list = field(default_factory=list)
    is_corrected: bool = False
    # Phase 2 — 다중 이미지 정합 결과 (최종 3D)
    final_vertices: list = field(default_factory=list)
    final_edges: list = field(default_factory=list)
    # analyze 재구성 메타 — 카메라(extr/intr)·바닥/천장 평면·v_up (수정본 3D lift 용, 응답 미노출)
    recon_meta: dict | None = None
