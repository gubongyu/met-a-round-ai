import asyncio
from uuid import UUID, uuid4

import numpy as np

from app.core.exceptions import ModelInferenceError, RoomNotFoundError
from app.core.inference_gate import inference_gate
from app.domain.models import Edge, Room, RoomStatus, Vertex
from app.domain.repository_interfaces import AbstractRoomRepository
from app.domain.schemas import RoomRequest, RoomResponse
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from app.domain.services.camera_geometry import project_point
from app.domain.services.level_service import expand_floor_to_ceiling, flatten_levels
from app.domain.services.lift_service import lift_corrections
from app.domain.services.manhattan_service import manhattan_snap
from app.domain.strategies.registration_base import AbstractRegistrationStrategy
from app.infrastructure.ai.mappers import LayoutMapper
from app.infrastructure.storage.image_handler import ImageHandler


class ReconstructionFacade:
    """클라이언트 요청을 받아 도메인 서비스와 AI 전략을 오케스트레이션한다."""

    def __init__(
        self,
        registration_strategy: AbstractRegistrationStrategy,
        room_repo: AbstractRoomRepository,
        image_handler: ImageHandler,
    ) -> None:
        self._registration = registration_strategy
        self._room_repo = room_repo
        self._image_handler = image_handler

    # ── Phase 1: 멀티뷰 3D 추론 + 뷰별 2D 투영 ─────────────────────────────

    async def accept_analysis(self, request: RoomRequest) -> Room:
        """202 접수용 선저장 — status=ANALYZING 껍데기 Room. 결과는 analyze 가 채운다."""
        room = Room(
            id=request.room_id,
            name=request.name,
            user_id=request.user_id,
            status=RoomStatus.ANALYZING,
            image_paths=request.image_paths,
        )
        return await self._room_repo.save(room)

    async def find_room(self, room_id: UUID) -> Room | None:
        """접수 멱등 판정용 — 없으면 None (404 아님)."""
        return await self._room_repo.find_by_id(room_id)

    async def set_status(self, room_id: UUID, status: RoomStatus) -> Room:
        room = await self._room_repo.find_by_id(room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {room_id}")
        room.status = status
        return await self._room_repo.update(room)

    async def analyze(self, request: RoomRequest) -> RoomResponse:
        images = await asyncio.gather(
            *[self._image_handler.load(p) for p in request.image_paths]
        )
        images = list(images)

        # GPU 추론은 프로세스 전역 1건씩 — 동시 analyze 의 VRAM 중복·seg 오프로드 경합 방지
        async with inference_gate.slot(f"analyze {request.room_id}"):
            result = await self._registration.register(images, [], [])
        final_v_dtos, final_e_dtos = LayoutMapper.map(result)

        final_vertices = [Vertex(id=v.id, x=v.x, y=v.y, z=v.z) for v in final_v_dtos]
        final_edges = [
            Edge(id=uuid4(), start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)
            for e in final_e_dtos
        ]

        # 뷰별 투영 → ai_* (2D 오버레이). 투영점은 새 id + source_vertex_id(원본 3D).
        ai_vertices: list[Vertex] = []
        proj_id: dict[tuple[int, UUID], UUID] = {}  # (image_index, 3D id) → 투영점 id
        for pv in result.get("views", []):
            pid, src = uuid4(), UUID(pv["vertex_id"])
            ai_vertices.append(Vertex(
                id=pid, x=float(pv["x"]), y=float(pv["y"]), z=0.0,
                image_index=int(pv["image_index"]), source_vertex_id=src,
            ))
            proj_id[(int(pv["image_index"]), src)] = pid

        # 증강: 검출 뷰 1개에만 묶인 코너를 기하적으로 보이는 모든 뷰에 투영한다.
        # 공동가시 뷰가 늘어야 3D 엣지가 ai_edges 로 살아남고 lift 융합도 강해진다.
        meta = result.get("meta") or {}
        for mv in meta.get("views", []):
            ii = int(mv["image_index"])
            intr, extr = np.array(mv["intrinsic"]), np.array(mv["extrinsic"])
            ph, pw = mv["proc_hw"]
            oh, ow = mv["orig_hw"]
            for fv in final_v_dtos:
                if (ii, fv.id) in proj_id:
                    continue  # 모델이 낸 원 검출 투영 우선
                p = project_point(intr, extr, np.array([fv.x, fv.y, fv.z]))
                if p is None:
                    continue
                u, v = p[0], p[1]
                if not (0.0 <= u < pw and 0.0 <= v < ph):
                    continue
                pid = uuid4()
                ai_vertices.append(Vertex(
                    id=pid, x=u * (ow / pw), y=v * (oh / ph), z=0.0,
                    image_index=ii, source_vertex_id=fv.id,
                ))
                proj_id[(ii, fv.id)] = pid

        # 3D edge 를 각 뷰로 내림: 양 끝점이 같은 뷰에 투영된 경우만
        ai_edges: list[Edge] = []
        image_indices = {idx for idx, _ in proj_id}
        for e in final_e_dtos:
            for ii in image_indices:
                a = proj_id.get((ii, e.start_vertex_id))
                b = proj_id.get((ii, e.end_vertex_id))
                if a is not None and b is not None:
                    ai_edges.append(Edge(id=uuid4(), start_vertex_id=a, end_vertex_id=b))

        existing = await self._room_repo.find_by_id(request.room_id)
        room = Room(
            id=request.room_id,
            name=request.name,
            user_id=request.user_id,
            status=RoomStatus.PENDING_CORRECTION,
            image_paths=request.image_paths,
            ai_vertices=ai_vertices,
            ai_edges=ai_edges,
            final_vertices=final_vertices,
            final_edges=final_edges,
            recon_meta=result.get("meta"),
        )
        saved = await (
            self._room_repo.update(room) if existing else self._room_repo.save(room)
        )
        return self._to_response(saved)

    # ── Phase 2: 수정본 3D lift (추론 없음) ─────────────────────────────────

    async def reconstruct_3d(self, room_id: UUID) -> RoomResponse:
        room = await self._room_repo.find_by_id(room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {room_id}")

        if room.is_corrected:
            if not room.recon_meta:
                raise ModelInferenceError(
                    "재구성 메타(recon_meta)가 없어 수정본을 3D 로 변환할 수 없습니다 — analyze 를 다시 실행하세요."
                )
            room.final_vertices, room.final_edges = lift_corrections(
                room.recon_meta,
                room.final_vertices,
                room.corrected_vertices,
                room.corrected_edges,
                final_edges=room.final_edges,
            )
            # 맨해튼 가설 보정 — lift 로 평면/직교를 벗어난 코너를 스냅
            room.final_vertices = manhattan_snap(
                room.recon_meta, room.final_vertices, room.final_edges
            )
        # 미수정: analyze 의 3D 결과(final_*)를 그대로 확정

        # 수평면 평탄화 — 바닥 무조건·천장 조건부. both 경로 공통.
        # recon_meta None(mock 미수정) 이면 flatten_levels 가 no-op.
        room.final_vertices = flatten_levels(room.recon_meta, room.final_vertices)

        # 바닥 footprint 가 천장보다 작으면 천장 크기로 확장 + 바닥 아웃라인 재생성.
        # 마지막 보정 단계. floor_area ≥ ceil_area 거나 recon_meta None 이면 no-op.
        room.final_vertices, room.final_edges = expand_floor_to_ceiling(
            room.recon_meta, room.final_vertices, room.final_edges
        )

        room.status = RoomStatus.COMPLETED
        updated = await self._room_repo.update(room)
        return self._to_response(updated)

    # ── 조회 ──────────────────────────────────────────────────────────────

    async def get_room(self, room_id: UUID) -> RoomResponse:
        room = await self._room_repo.find_by_id(room_id)
        if room is None:
            raise RoomNotFoundError(f"Room not found: {room_id}")
        return self._to_response(room)

    # ── 내부 변환 ──────────────────────────────────────────────────────────

    def _to_response(self, room: Room) -> RoomResponse:
        def vdto(v: Vertex) -> VertexDTO:
            return VertexDTO(id=v.id, x=v.x, y=v.y, z=v.z,
                             image_index=v.image_index, source_vertex_id=v.source_vertex_id)

        def edto(e: Edge) -> EdgeDTO:
            return EdgeDTO(id=e.id, start_vertex_id=e.start_vertex_id, end_vertex_id=e.end_vertex_id)

        return RoomResponse(
            id=room.id,
            name=room.name,
            user_id=room.user_id,
            status=room.status,
            ai_vertices=[vdto(v) for v in room.ai_vertices],
            ai_edges=[edto(e) for e in room.ai_edges],
            corrected_vertices=[vdto(v) for v in room.corrected_vertices],
            corrected_edges=[edto(e) for e in room.corrected_edges],
            is_corrected=room.is_corrected,
            final_vertices=[vdto(v) for v in room.final_vertices],
            final_edges=[edto(e) for e in room.final_edges],
        )
