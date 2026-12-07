from uuid import uuid4

import numpy as np
import pytest
from fakes import FakeImageHandler, FakeRoomRepository

from app.application.facades import ReconstructionFacade
from app.core.exceptions import ModelInferenceError
from app.domain.models import Edge, RoomStatus, Vertex
from app.domain.schemas import RoomRequest
from app.infrastructure.ai.strategies import MockRegistrationStrategy
from models.mock_registration import MockRegistrationModel


@pytest.fixture()
def repo():
    return FakeRoomRepository()


@pytest.fixture()
def facade(repo):
    return ReconstructionFacade(
        registration_strategy=MockRegistrationStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )


def _request():
    return RoomRequest.model_validate({
        "roomId": str(uuid4()), "roomName": "거실", "userId": str(uuid4()),
        "imagePaths": ["/img/a.jpg", "/img/b.jpg"],
    })


@pytest.mark.asyncio
async def test_analyze_fills_projections_final_and_meta(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.PENDING_CORRECTION
    assert len(room.final_vertices) == 8 and len(room.final_edges) == 12
    assert room.recon_meta is not None and len(room.recon_meta["views"]) == 2
    # 투영점: image_index + source_vertex_id 보유, z=0
    final_ids = {v.id for v in room.final_vertices}
    assert len(room.ai_vertices) > 0
    for av in room.ai_vertices:
        assert av.image_index in (0, 1)
        assert av.source_vertex_id in final_ids
        assert av.z == 0.0
    # ai_edges 는 같은 뷰 투영점끼리만 연결
    proj_ids = {v.id for v in room.ai_vertices}
    view_of = {v.id: v.image_index for v in room.ai_vertices}
    assert len(room.ai_edges) > 0
    for ae in room.ai_edges:
        assert ae.start_vertex_id in proj_ids and ae.end_vertex_id in proj_ids
        assert view_of[ae.start_vertex_id] == view_of[ae.end_vertex_id]


@pytest.mark.asyncio
async def test_analyze_response_exposes_source_vertex_id(facade):
    resp = await facade.analyze(_request())
    assert all(v.source_vertex_id is not None for v in resp.ai_vertices)


@pytest.mark.asyncio
async def test_reconstruct_uncorrected_keeps_ai_final(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    before = [(v.id, v.x, v.y, v.z) for v in room.final_vertices]

    out = await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.COMPLETED
    # mock final 은 완전 coplanar(바닥 z=0/천장 z=2.5) → flatten_levels 가 no-op 이라 좌표 불변
    assert [(v.id, v.x, v.y, v.z) for v in room.final_vertices] == before
    assert len(out.final_vertices) == 8


@pytest.mark.asyncio
async def test_reconstruct_corrected_lifts_moves_deletes_adds(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    final_ids = {v.id for v in room.final_vertices}
    dropped_3d = room.final_vertices[0].id

    # 수정본: dropped_3d 의 투영은 전 뷰 제외(삭제), 나머지는 그대로(유지) + 추가점 1개
    corrected = [
        Vertex(id=uuid4(), x=av.x, y=av.y, z=0.0,
               image_index=av.image_index, source_vertex_id=av.source_vertex_id)
        for av in room.ai_vertices if av.source_vertex_id != dropped_3d
    ]
    added = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected.append(added)

    # 서로 다른 source_vertex_id를 가진 두 항목을 명시적으로 골라 엣지를 만든다
    distinct_src = {}
    for cv in corrected:
        if cv.source_vertex_id is not None and cv.source_vertex_id not in distinct_src:
            distinct_src[cv.source_vertex_id] = cv
        if len(distinct_src) >= 2:
            break
    edge_endpoints = list(distinct_src.values())[:2]

    room.corrected_vertices = corrected
    room.corrected_edges = [Edge(id=uuid4(),
                                 start_vertex_id=edge_endpoints[0].id,
                                 end_vertex_id=edge_endpoints[1].id)]
    room.is_corrected = True
    await repo.update(room)

    await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    out_ids = {v.id for v in room.final_vertices}
    assert dropped_3d not in out_ids                    # 삭제 반영
    assert len(out_ids - final_ids) == 1                # 추가점 1개 (새 id)
    assert len(room.final_edges) == 1                   # 엣지는 수정본 기준 전면 재구성
    assert room.status == RoomStatus.COMPLETED


@pytest.mark.asyncio
async def test_reconstruct_corrected_applies_manhattan_snap(repo, facade):
    """수정으로 코너가 평면에서 벗어나도 맨해튼 보정이 바닥/천장 높이로 스냅한다."""
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    target_3d = room.final_vertices[0].id

    corrected = [
        Vertex(id=uuid4(), x=av.x, y=av.y, z=0.0,
               image_index=av.image_index, source_vertex_id=av.source_vertex_id)
        for av in room.ai_vertices
    ]
    for cv in corrected:  # 한 점을 픽셀 y 로 이동 → lift 시 z 가 평면을 벗어남
        if cv.source_vertex_id == target_3d and cv.image_index == 0:
            cv.y += 20.0
    room.corrected_vertices = corrected
    room.corrected_edges = []
    room.is_corrected = True
    await repo.update(room)

    await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    zs = {round(v.z, 6) for v in room.final_vertices}
    assert zs <= {0.0, 2.5}  # mock 바닥 z=0 / 천장 z=2.5 에 정확히 스냅


@pytest.mark.asyncio
async def test_reconstruct_corrected_without_meta_raises(repo, facade):
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    room.is_corrected = True
    room.corrected_vertices = list(room.ai_vertices)
    room.recon_meta = None
    await repo.update(room)
    with pytest.raises(ModelInferenceError):
        await facade.reconstruct_3d(resp.id)


@pytest.mark.asyncio
async def test_reconstruct_uncorrected_flattens_levels(repo, facade):
    """미수정 경로에서도 흩어진 바닥/천장 코너가 recon_meta 평면 높이로 평탄화된다."""
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]
    # mock final: 바닥 z=0 / 천장 z=2.5 (coplanar) → 높이를 흩뜨린다
    for v in room.final_vertices:
        v.z += 0.07 if v.z < 1.25 else -0.06
    await repo.update(room)

    await facade.reconstruct_3d(resp.id)
    room = repo.rooms[resp.id]
    zs = {round(v.z, 6) for v in room.final_vertices}
    assert zs <= {0.0, 2.5}  # 바닥 0 / 천장 2.5 로 평탄


class SparseViewStrategy:
    """mock 결과의 views 를 '코너당 최초 1뷰'로 희소화한 fake.

    실사 hybrid_consensus 처럼 코너가 검출 뷰 1개에만 투영된 상황을 재현한다 —
    facade 증강이 없으면 공동가시 엣지가 유실된다.
    """

    async def register(self, images, depths, layouts):
        out = MockRegistrationModel().register(images)
        seen: set[str] = set()
        sparse = []
        for pv in out["views"]:
            if pv["vertex_id"] in seen:
                continue
            seen.add(pv["vertex_id"])
            sparse.append(pv)
        out["views"] = sparse
        return out


class EmptyMetaStrategy:
    """meta 없는 빈 결과 — 증강 로직의 None 안전성 검증."""

    async def register(self, images, depths, layouts):
        return {"vertices": [], "edges": [], "views": [], "meta": None}


@pytest.mark.asyncio
async def test_analyze_projects_corners_to_all_visible_views(repo):
    facade = ReconstructionFacade(
        registration_strategy=SparseViewStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )
    resp = await facade.analyze(_request())
    room = repo.rooms[resp.id]

    # mock 카메라는 8코너 전부 양 뷰에서 가시 → 증강 후 코너당 2뷰 투영
    views_of: dict = {}
    for av in room.ai_vertices:
        views_of.setdefault(av.source_vertex_id, set()).add(av.image_index)
    assert len(views_of) == 8
    assert all(v == {0, 1} for v in views_of.values())
    assert len(room.ai_vertices) == 16

    # 공동가시 복원 → 12엣지 × 2뷰 전부 생존
    assert len(room.ai_edges) == 24

    # 모델이 검출한 원 투영점(뷰0)의 좌표는 보존된다
    # (코너 id 는 register() 마다 uuid4 → id 대신 좌표 집합으로 비교)
    det_coords = sorted(
        (round(av.x, 6), round(av.y, 6))
        for av in room.ai_vertices if av.image_index == 0
    )
    out = MockRegistrationModel().register([np.zeros((480, 640, 3), "uint8")] * 2)
    expected = sorted(
        (round(pv["x"], 6), round(pv["y"], 6))
        for pv in out["views"] if pv["image_index"] == 0
    )
    assert det_coords == expected


@pytest.mark.asyncio
async def test_analyze_empty_meta_is_safe(repo):
    facade = ReconstructionFacade(
        registration_strategy=EmptyMetaStrategy(),
        room_repo=repo,
        image_handler=FakeImageHandler(),
    )
    resp = await facade.analyze(_request())
    assert resp.ai_vertices == [] and resp.ai_edges == []


@pytest.mark.asyncio
async def test_accept_analysis_presaves_analyzing_room(repo, facade):
    req = _request()
    room = await facade.accept_analysis(req)
    saved = repo.rooms[req.room_id]
    assert room.id == req.room_id
    assert saved.status == RoomStatus.ANALYZING
    assert saved.image_paths == req.image_paths


@pytest.mark.asyncio
async def test_analyze_updates_presaved_room(repo, facade):
    req = _request()
    await facade.accept_analysis(req)
    resp = await facade.analyze(req)
    room = repo.rooms[resp.id]
    assert room.status == RoomStatus.PENDING_CORRECTION
    assert len(room.final_vertices) == 8


@pytest.mark.asyncio
async def test_set_status_marks_failed(repo, facade):
    req = _request()
    await facade.accept_analysis(req)
    await facade.set_status(req.room_id, RoomStatus.FAILED)
    assert repo.rooms[req.room_id].status == RoomStatus.FAILED


@pytest.mark.asyncio
async def test_set_status_unknown_room_raises(facade):
    from app.core.exceptions import RoomNotFoundError
    with pytest.raises(RoomNotFoundError):
        await facade.set_status(uuid4(), RoomStatus.FAILED)
