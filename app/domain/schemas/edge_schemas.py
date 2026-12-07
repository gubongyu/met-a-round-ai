from uuid import UUID

from .base import CamelModel


class EdgeDTO(CamelModel):
    id: UUID
    start_vertex_id: UUID
    end_vertex_id: UUID
