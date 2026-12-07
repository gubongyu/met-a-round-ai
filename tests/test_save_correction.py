from uuid import UUID, uuid4

import pytest

from app.application.use_cases import CorrectionRequest, SaveCorrection
from app.domain.models import Room
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from fakes import FakeRoomRepository

SRC = UUID("10000000-0000-0000-0000-000000000001")


@pytest.mark.asyncio
async def test_correction_preserves_image_index_and_source_vertex_id():
    repo = FakeRoomRepository()
    room = Room()
    await repo.save(room)

    v_id = uuid4()
    req = CorrectionRequest(
        room_id=room.id,
        vertices=[VertexDTO(id=v_id, x=10.0, y=20.0, z=0.0,
                            image_index=1, source_vertex_id=SRC)],
        edges=[EdgeDTO(id=uuid4(), start_vertex_id=v_id, end_vertex_id=v_id)],
    )
    resp = await SaveCorrection(repo).execute(req)

    saved = repo.rooms[room.id].corrected_vertices[0]
    assert saved.image_index == 1
    assert saved.source_vertex_id == SRC
    assert resp.corrected_vertices[0].source_vertex_id == SRC
    assert repo.rooms[room.id].is_corrected is True
