from uuid import UUID, uuid4

from app.domain.models import Room, Vertex
from app.infrastructure.persistence.orm_models import DataSource, RoomORM, VertexORM
from app.infrastructure.persistence.room_repository import SQLRoomRepository

SRC = UUID("10000000-0000-0000-0000-000000000001")


def _repo() -> SQLRoomRepository:
    return SQLRoomRepository(session=None)  # 매핑 헬퍼는 세션 미사용


def test_build_vertex_orms_carries_source_vertex_id():
    room = Room(
        ai_vertices=[Vertex(x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)],
        corrected_vertices=[Vertex(x=3.0, y=4.0, z=0.0, image_index=1, source_vertex_id=SRC)],
        final_vertices=[Vertex(id=SRC, x=0.0, y=0.0, z=2.5)],
    )
    orms = _repo()._build_vertex_orms(room.id, room)
    ai = [o for o in orms if o.source == DataSource.AI][0]
    corr = [o for o in orms if o.source == DataSource.CORRECTED][0]
    fin = [o for o in orms if o.source == DataSource.FINAL][0]
    assert ai.source_vertex_id == SRC
    assert corr.source_vertex_id == SRC and corr.image_index == 1
    assert fin.source_vertex_id is None


def test_to_domain_restores_source_vertex_id_and_recon_meta():
    meta = {"v_up": [0.0, 0.0, 1.0]}
    orm = RoomORM(
        id=uuid4(), name="r", user_id=uuid4(), status="pending_correction",
        image_paths=[], is_corrected=False, recon_meta=meta,
    )
    orm.vertices = [VertexORM(id=uuid4(), source=DataSource.AI, room_id=orm.id,
                              x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)]
    orm.edges = []
    room = _repo()._to_domain(orm)
    assert room.recon_meta == meta
    assert room.ai_vertices[0].source_vertex_id == SRC
