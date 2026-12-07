from uuid import UUID

from app.core.exceptions import RoomNotFoundError
from app.domain.models import Edge, Vertex
from app.domain.repository_interfaces import AbstractRoomRepository
from app.domain.schemas import RoomResponse
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO


class CorrectionRequest:
    def __init__(
        self,
        room_id: UUID,
        vertices: list[VertexDTO],
        edges: list[EdgeDTO],
    ) -> None:
        self.room_id = room_id
        self.vertices = vertices
        self.edges = edges


class SaveCorrection:
    """사용자 수정 데이터를 AI 데이터와 분리하여 저장한다."""

    def __init__(self, room_repo: AbstractRoomRepository) -> None:
        self._repo = room_repo

    async def execute(self, req: CorrectionRequest) -> RoomResponse:
        room = await self._repo.find_by_id(req.room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {req.room_id}")

        room.corrected_vertices = [
            Vertex(id=v.id, x=v.x, y=v.y, z=v.z,
                   image_index=v.image_index, source_vertex_id=v.source_vertex_id)
            for v in req.vertices
        ]
        room.corrected_edges = [
            Edge(id=e.id, start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
            for e in req.edges
        ]
        room.is_corrected = True

        updated = await self._repo.update(room)
        return self._to_response(updated)

    def _to_response(self, room) -> RoomResponse:
        return RoomResponse(
            id=room.id,
            name=room.name,
            user_id=room.user_id,
            status=room.status,
            ai_vertices=[VertexDTO(id=v.id, x=v.x, y=v.y, z=v.z, image_index=v.image_index, source_vertex_id=v.source_vertex_id) for v in room.ai_vertices],
            ai_edges=[
                EdgeDTO(id=e.id, start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
                for e in room.ai_edges
            ],
            corrected_vertices=[
                VertexDTO(id=v.id, x=v.x, y=v.y, z=v.z, image_index=v.image_index, source_vertex_id=v.source_vertex_id) for v in room.corrected_vertices
            ],
            corrected_edges=[
                EdgeDTO(id=e.id, start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
                for e in room.corrected_edges
            ],
            is_corrected=room.is_corrected,
            final_vertices=[
                VertexDTO(id=v.id, x=v.x, y=v.y, z=v.z, image_index=v.image_index, source_vertex_id=v.source_vertex_id) for v in room.final_vertices
            ],
            final_edges=[
                EdgeDTO(id=e.id, start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
                for e in room.final_edges
            ],
        )
