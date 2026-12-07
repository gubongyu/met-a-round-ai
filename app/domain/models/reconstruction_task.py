from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4


class TaskPhase(StrEnum):
    ANALYSIS = "analysis"         # Phase 1: 이미지별 2D 추론
    RECONSTRUCTION = "reconstruction"  # Phase 2: 다중 이미지 정합 → 3D


class TaskState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SnapshotData:
    vertices: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class ReconstructionTask:
    """
    AI 추론 작업의 상태와 데이터 스냅샷을 관리하는 엔티티.

    origin_data  : AI가 추출한 원본 결과 (불변 — 덮어쓰지 않는다)
    modified_data: 사용자 수정본 (버전별로 Redis에 이력 보관)
    """

    id: UUID = field(default_factory=uuid4)
    room_id: UUID = field(default_factory=uuid4)
    phase: TaskPhase = TaskPhase.ANALYSIS
    state: TaskState = TaskState.PENDING
    origin_data: SnapshotData = field(default_factory=SnapshotData)
    modified_data: SnapshotData = field(default_factory=SnapshotData)
    error_message: str | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
