from dataclasses import dataclass, field
from uuid import UUID, uuid4


@dataclass
class Vertex:
    id: UUID = field(default_factory=uuid4)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    image_index: int | None = None  # Phase 1: 어느 이미지에서 추출됐는지 (Phase 2 결과는 None)
    source_vertex_id: UUID | None = None  # 2D 투영점 → 원본 3D vertex 연결 (3D 점 자신은 None)
