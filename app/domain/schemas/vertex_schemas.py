from uuid import UUID

from .base import CamelModel


class VertexDTO(CamelModel):
    id: UUID
    x: float
    y: float
    z: float
    image_index: int | None = None
    source_vertex_id: UUID | None = None
