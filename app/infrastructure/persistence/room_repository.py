from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import RepositoryError, RoomNotFoundError
from app.domain.models import Edge, Room, RoomStatus, Vertex
from app.domain.repository_interfaces import AbstractRoomRepository
from app.infrastructure.persistence.orm_models import DataSource, EdgeORM, RoomORM, VertexORM


class SQLRoomRepository(AbstractRoomRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, room: Room) -> Room:
        try:
            orm = self._to_orm_base(room)
            self._session.add(orm)

            # vertices → edges 순서로 직접 추가 (FK 제약 준수)
            vertex_orms = self._build_vertex_orms(orm.id, room)
            self._session.add_all(vertex_orms)
            await self._session.flush()

            edge_orms = self._build_edge_orms(orm.id, room)
            self._session.add_all(edge_orms)
            await self._session.flush()

            await self._session.refresh(orm, attribute_names=["vertices", "edges"])
            domain = self._to_domain(orm)
            await self._session.commit()
            return domain
        except Exception as e:
            raise RepositoryError("Room 저장 실패") from e

    async def find_by_id(self, room_id: UUID) -> Room | None:
        try:
            stmt = (
                select(RoomORM)
                .where(RoomORM.id == room_id)
                .options(selectinload(RoomORM.vertices), selectinload(RoomORM.edges))
            )
            result = await self._session.execute(stmt)
            orm = result.scalar_one_or_none()
            return self._to_domain(orm) if orm else None
        except Exception as e:
            raise RepositoryError(f"Room 조회 실패: {room_id}") from e

    async def update(self, room: Room) -> Room:
        try:
            stmt = (
                select(RoomORM)
                .where(RoomORM.id == room.id)
                .options(selectinload(RoomORM.vertices), selectinload(RoomORM.edges))
            )
            result = await self._session.execute(stmt)
            orm = result.scalar_one_or_none()
            if orm is None:
                raise RoomNotFoundError(f"Room not found: {room.id}")

            orm.name = room.name
            orm.user_id = room.user_id
            orm.status = room.status.value
            orm.image_paths = room.image_paths
            orm.is_corrected = room.is_corrected
            orm.recon_meta = room.recon_meta

            for v in list(orm.vertices):
                await self._session.delete(v)
            for e in list(orm.edges):
                await self._session.delete(e)
            await self._session.flush()

            vertex_orms = self._build_vertex_orms(orm.id, room)
            self._session.add_all(vertex_orms)
            await self._session.flush()

            edge_orms = self._build_edge_orms(orm.id, room)
            self._session.add_all(edge_orms)
            await self._session.flush()

            await self._session.refresh(orm, attribute_names=["vertices", "edges"])
            domain = self._to_domain(orm)
            await self._session.commit()
            return domain
        except (RoomNotFoundError, RepositoryError):
            raise
        except Exception as e:
            raise RepositoryError("Room 업데이트 실패") from e

    async def delete(self, room_id: UUID) -> None:
        try:
            stmt = select(RoomORM).where(RoomORM.id == room_id)
            result = await self._session.execute(stmt)
            orm = result.scalar_one_or_none()
            if orm is None:
                raise RoomNotFoundError(f"Room not found: {room_id}")
            await self._session.delete(orm)
            await self._session.flush()
            await self._session.commit()
        except (RoomNotFoundError, RepositoryError):
            raise
        except Exception as e:
            raise RepositoryError("Room 삭제 실패") from e

    # ── 변환 헬퍼 ──────────────────────────────────────────────────────────

    def _to_orm_base(self, room: Room) -> RoomORM:
        return RoomORM(
            id=room.id,
            name=room.name,
            user_id=room.user_id,
            status=room.status.value,
            image_paths=room.image_paths,
            is_corrected=room.is_corrected,
            recon_meta=room.recon_meta,
        )

    def _build_vertex_orms(self, room_id: UUID, room: Room) -> list[VertexORM]:
        return (
            [VertexORM(id=v.id, room_id=room_id, x=v.x, y=v.y, z=v.z,
                       source=DataSource.AI, image_index=v.image_index,
                       source_vertex_id=v.source_vertex_id)
             for v in room.ai_vertices]
            + [VertexORM(id=v.id, room_id=room_id, x=v.x, y=v.y, z=v.z,
                         source=DataSource.CORRECTED, image_index=v.image_index,
                         source_vertex_id=v.source_vertex_id)
               for v in room.corrected_vertices]
            + [VertexORM(id=v.id, room_id=room_id, x=v.x, y=v.y, z=v.z,
                         source=DataSource.FINAL, image_index=None,
                         source_vertex_id=v.source_vertex_id)
               for v in room.final_vertices]
        )

    def _build_edge_orms(self, room_id: UUID, room: Room) -> list[EdgeORM]:
        return (
            [EdgeORM(id=e.id, room_id=room_id,
                     start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id,
                     source=DataSource.AI)
             for e in room.ai_edges]
            + [EdgeORM(id=e.id, room_id=room_id,
                       start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id,
                       source=DataSource.CORRECTED)
               for e in room.corrected_edges]
            + [EdgeORM(id=e.id, room_id=room_id,
                       start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id,
                       source=DataSource.FINAL)
               for e in room.final_edges]
        )

    def _to_domain(self, orm: RoomORM) -> Room:
        def _v(o: VertexORM) -> Vertex:
            return Vertex(id=o.id, x=o.x, y=o.y, z=o.z, image_index=o.image_index,
                          source_vertex_id=o.source_vertex_id)

        def _e(o: EdgeORM) -> Edge:
            return Edge(id=o.id, start_vertex_id=o.start_vertex_id, end_vertex_id=o.end_vertex_id)

        return Room(
            id=orm.id,
            name=orm.name,
            user_id=orm.user_id,
            status=RoomStatus(orm.status),
            image_paths=orm.image_paths or [],
            is_corrected=orm.is_corrected,
            recon_meta=orm.recon_meta,
            ai_vertices=[_v(v) for v in orm.vertices if v.source == DataSource.AI],
            ai_edges=[_e(e) for e in orm.edges if e.source == DataSource.AI],
            corrected_vertices=[_v(v) for v in orm.vertices if v.source == DataSource.CORRECTED],
            corrected_edges=[_e(e) for e in orm.edges if e.source == DataSource.CORRECTED],
            final_vertices=[_v(v) for v in orm.vertices if v.source == DataSource.FINAL],
            final_edges=[_e(e) for e in orm.edges if e.source == DataSource.FINAL],
        )
