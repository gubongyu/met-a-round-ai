from uuid import UUID, uuid4

import numpy as np
import pytest

from app.domain.models import Edge, Vertex
from app.domain.services.camera_geometry import project_point
from app.domain.services.lift_service import lift_corrections
from models.mock_registration import MockRegistrationModel


@pytest.fixture()
def _mock_out():
    """단일 mock register 호출 — scene 과 final_edges 가 같은 코너 id 를 공유하도록."""
    return MockRegistrationModel().register([np.zeros((480, 640, 3), np.uint8)])


@pytest.fixture()
def scene(_mock_out):
    """mock 결과에서 (recon_meta, final_vertices, 뷰0 투영 dict) 준비."""
    out = _mock_out
    finals = [Vertex(id=UUID(v["id"]), x=v["x"], y=v["y"], z=v["z"]) for v in out["vertices"]]
    proj0 = {UUID(pv["vertex_id"]): pv for pv in out["views"] if pv["image_index"] == 0}
    return out["meta"], finals, proj0


@pytest.fixture()
def final_edges(_mock_out):
    """scene 과 동일 register 호출의 edges(start/end id) → Edge 목록."""
    return [Edge(id=uuid4(), start_vertex_id=UUID(e["start"]), end_vertex_id=UUID(e["end"]))
            for e in _mock_out["edges"]]


def _corrected_from(proj0, keep_ids):
    """투영 dict → 수정본 Vertex 목록 (미이동 그대로)."""
    return [
        Vertex(id=uuid4(), x=pv["x"], y=pv["y"], z=0.0, image_index=0, source_vertex_id=vid)
        for vid, pv in proj0.items() if vid in keep_ids
    ]


def test_unmoved_points_roundtrip_to_original_3d(scene):
    meta, finals, proj0 = scene
    corrected = _corrected_from(proj0, set(proj0))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    assert len(verts) == len(finals)
    by_id = {v.id: v for v in verts}
    for f in finals:
        got = by_id[f.id]
        np.testing.assert_allclose([got.x, got.y, got.z], [f.x, f.y, f.z], atol=1e-6)


def test_moved_point_changes_3d_but_preserves_depth_plane(scene):
    meta, finals, proj0 = scene
    target = finals[0]
    corrected = _corrected_from(proj0, set(proj0))
    for cv in corrected:
        if cv.source_vertex_id == target.id:
            cv.x += 50.0  # 원본픽셀 +50px 이동
    verts, _ = lift_corrections(meta, finals, corrected, [])
    got = {v.id: v for v in verts}[target.id]
    assert abs(got.x - target.x) > 0.01          # 3D가 실제로 이동
    # 깊이 보존: 카메라 y=-5 기준 depth = X.y - (-5) 유지 (mock 카메라는 +y 응시)
    assert got.y == pytest.approx(target.y, abs=1e-6)


def test_deleted_everywhere_removes_3d_vertex(scene):
    meta, finals, proj0 = scene
    dropped = finals[0].id
    corrected = _corrected_from(proj0, set(proj0) - {dropped})
    verts, _ = lift_corrections(meta, finals, corrected, [])
    assert dropped not in {v.id for v in verts}
    assert len(verts) == len(finals) - 1


def test_added_point_lifts_to_plane_by_v_up_sign(scene):
    meta, finals, proj0 = scene
    # 이미지 하단(v 큼) 픽셀 → 아래 방향 ray → 바닥 z=0 / 상단 → 천장 z=2.5
    added_floor = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    added_ceil = Vertex(id=uuid4(), x=640.0, y=60.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added_floor, added_ceil]
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    zs = sorted(round(v.z, 6) for v in news)
    assert zs == [0.0, 2.5]


def test_edges_remapped_to_3d_ids_and_deduped(scene):
    meta, finals, proj0 = scene
    corrected = _corrected_from(proj0, set(proj0))
    c0, c1 = corrected[0], corrected[1]
    edges = [
        Edge(id=uuid4(), start_vertex_id=c0.id, end_vertex_id=c1.id),
        Edge(id=uuid4(), start_vertex_id=c1.id, end_vertex_id=c0.id),  # 중복(역방향)
        Edge(id=uuid4(), start_vertex_id=c0.id, end_vertex_id=uuid4()),  # 미지 정점 → drop
    ]
    _, out_edges = lift_corrections(meta, finals, corrected, edges)
    assert len(out_edges) == 1
    assert {out_edges[0].start_vertex_id, out_edges[0].end_vertex_id} == \
        {c0.source_vertex_id, c1.source_vertex_id}


def test_stale_source_id_skipped_with_no_crash(scene):
    meta, finals, proj0 = scene
    ghost = Vertex(id=uuid4(), x=100.0, y=100.0, z=0.0, image_index=0, source_vertex_id=uuid4())
    verts, _ = lift_corrections(meta, finals, _corrected_from(proj0, set(proj0)) + [ghost], [])
    assert len(verts) == len(finals)


@pytest.fixture()
def _mock_out2():
    imgs = [np.zeros((480, 640, 3), np.uint8) for _ in range(2)]
    return MockRegistrationModel().register(imgs)


@pytest.fixture()
def final_edges2(_mock_out2):
    return [Edge(id=uuid4(), start_vertex_id=UUID(e["start"]), end_vertex_id=UUID(e["end"]))
            for e in _mock_out2["edges"]]


@pytest.fixture()
def scene2(_mock_out2):
    """2뷰 mock 장면 — 다중 뷰 평균/부분 삭제 검증용."""
    out = _mock_out2
    finals = [Vertex(id=UUID(v["id"]), x=v["x"], y=v["y"], z=v["z"]) for v in out["vertices"]]
    projs = {0: {}, 1: {}}
    for pv in out["views"]:
        projs[pv["image_index"]][UUID(pv["vertex_id"])] = pv
    return out["meta"], finals, projs


def _corrected_view(projs, image_index, keep_ids):
    return [
        Vertex(id=uuid4(), x=pv["x"], y=pv["y"], z=0.0,
               image_index=image_index, source_vertex_id=vid)
        for vid, pv in projs[image_index].items() if vid in keep_ids
    ]


def test_partial_deletion_keeps_vertex_from_remaining_view(scene2):
    meta, finals, projs = scene2
    all_ids = {f.id for f in finals}
    dropped = finals[0].id
    # 뷰 0에서는 dropped 제외, 뷰 1에는 전부 유지 → 3D 점은 살아남아야 함
    corrected = _corrected_view(projs, 0, all_ids - {dropped}) + _corrected_view(projs, 1, all_ids)
    verts, _ = lift_corrections(meta, finals, corrected, [])
    assert len(verts) == len(finals)
    got = {v.id: v for v in verts}[dropped]
    orig = finals[0]
    np.testing.assert_allclose([got.x, got.y, got.z], [orig.x, orig.y, orig.z], atol=1e-6)


def test_multi_view_corrections_are_averaged(scene2):
    meta, finals, projs = scene2
    all_ids = {f.id for f in finals}
    target = finals[0]
    corrected = _corrected_view(projs, 0, all_ids) + _corrected_view(projs, 1, all_ids)
    # 같은 3D 점을 두 뷰에서 서로 다른 방향으로 이동 → 결과는 두 lift 의 평균
    for cv in corrected:
        if cv.source_vertex_id == target.id:
            cv.x += 50.0 if cv.image_index == 0 else -50.0
    verts, _ = lift_corrections(meta, finals, corrected, [])
    got = {v.id: v for v in verts}[target.id]
    # 각 뷰 단독 lift 결과 계산해 평균과 비교
    solo = []
    for ii in (0, 1):
        single = _corrected_view(projs, ii, all_ids)
        for cv in single:
            if cv.source_vertex_id == target.id:
                cv.x += 50.0 if ii == 0 else -50.0
        vs, _ = lift_corrections(meta, finals, single, [])
        s = {v.id: v for v in vs}[target.id]
        solo.append((s.x, s.y, s.z))
    expected = np.mean(np.array(solo), axis=0)
    np.testing.assert_allclose([got.x, got.y, got.z], expected, atol=1e-9)


def test_single_view_added_wall_point_snaps_to_wall_plane(scene, final_edges):
    meta, finals, proj0 = scene
    W = np.array([1.0, 0.0, 1.25])  # 앞벽(y=0) 중간 높이 — floor/ceil 스냅 불가 지점
    u, v = _pixel_of(meta, 0, W)
    corrected = _corrected_from(proj0, set(proj0)) + [
        Vertex(id=uuid4(), x=u, y=v, z=0.0, image_index=0, source_vertex_id=None)
    ]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=final_edges)
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1
    np.testing.assert_allclose([news[0].x, news[0].y, news[0].z], W, atol=1e-6)


def test_single_view_added_floor_point_still_snaps_to_floor(scene, final_edges):
    """하단 픽셀 ray 의 벽 교점은 전부 세그먼트 범위 밖(s>len+margin) → 기존 floor 스냅 유지."""
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=final_edges)
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(0.0)


def test_single_view_added_ceiling_point_still_snaps_to_ceiling(scene, final_edges):
    """상단 픽셀 ray 의 벽 교점도 세그먼트 게이트가 거부 → 기존 ceil 스냅 유지."""
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=60.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=final_edges)
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(2.5)


def test_single_view_added_high_point_rejected_by_height_gate(scene, final_edges):
    """세그먼트 범위는 통과하지만 교점이 천장 위 → 높이 게이트가 거부 → ceil 스냅.

    픽셀 (320,60) ray 는 앞벽(y=0)과 (2,0,3.05)에서 만나 x=2 로 세그먼트 [0,4] 를
    통과하지만 높이 3.05 > h_hi(≈2.78) 라 높이 게이트가 거부한다. 옆벽은 ray 평행,
    뒷벽 교점도 높이 거부 → 전 벽 후보 거부 → 폴백 dir·v_up>0 → ceil 스냅 z=2.5.
    높이 게이트(h_lo≤h≤h_hi)를 제거하면 앞벽 교점 z≈3.05 가 채택되어 실패한다.
    """
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=320.0, y=60.0, z=0.0, image_index=0, source_vertex_id=None)
    corrected = _corrected_from(proj0, set(proj0)) + [added]
    verts, _ = lift_corrections(meta, finals, corrected, [],
                                final_edges=final_edges)
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(2.5)


def test_without_final_edges_falls_back_to_plane_snap(scene):
    """final_edges 미제공(기존 호출부) — 벽 후보 없이 종전 floor/ceil 동작 유지."""
    meta, finals, proj0 = scene
    added = Vertex(id=uuid4(), x=640.0, y=900.0, z=0.0, image_index=0, source_vertex_id=None)
    verts, _ = lift_corrections(meta, finals, _corrected_from(proj0, set(proj0)) + [added], [])
    news = [x for x in verts if x.id not in {f.id for f in finals}]
    assert len(news) == 1 and news[0].z == pytest.approx(0.0)


def _pixel_of(meta, image_index, X):
    """world 점 → 해당 뷰 원본 픽셀 (480×640 mock 은 orig==proc → 스케일 1)."""
    mv = next(m for m in meta["views"] if m["image_index"] == image_index)
    p = project_point(np.array(mv["intrinsic"]), np.array(mv["extrinsic"]), np.array(X))
    assert p is not None
    return p[0], p[1]


def test_added_point_in_two_views_fuses_to_one_triangulated_vertex(scene2):
    meta, finals, projs = scene2
    W = np.array([1.0, 0.0, 1.25])  # 앞벽 중간 높이 — 평면 스냅으로는 표현 불가
    corrected = _corrected_view(projs, 0, {f.id for f in finals}) \
        + _corrected_view(projs, 1, {f.id for f in finals})
    for ii in (0, 1):
        u, v = _pixel_of(meta, ii, W)
        corrected.append(Vertex(id=uuid4(), x=u, y=v, z=0.0,
                                image_index=ii, source_vertex_id=None))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 1                      # 뷰 2개 → 3D 점 1개로 융합
    np.testing.assert_allclose([news[0].x, news[0].y, news[0].z], W, atol=1e-6)


def test_added_points_far_apart_stay_separate(scene2):
    meta, finals, projs = scene2
    corrected = _corrected_view(projs, 0, {f.id for f in finals}) \
        + _corrected_view(projs, 1, {f.id for f in finals})
    # 서로 다른 x 코너 (융합 금지 검증). 단일뷰 폴백이 lift 하도록 바닥 근처 높이 사용
    # — 정확한 중앙 높이(z=1.25)는 ray 가 수평이라 floor/ceil 스냅이 불가하며 그건 Task 4(벽 평면) 범위다.
    u0, v0 = _pixel_of(meta, 0, np.array([0.5, 0.0, 0.3]))
    u1, v1 = _pixel_of(meta, 1, np.array([3.5, 0.0, 0.3]))
    corrected.append(Vertex(id=uuid4(), x=u0, y=v0, z=0.0, image_index=0, source_vertex_id=None))
    corrected.append(Vertex(id=uuid4(), x=u1, y=v1, z=0.0, image_index=1, source_vertex_id=None))
    verts, _ = lift_corrections(meta, finals, corrected, [])
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 2                      # 서로 다른 코너 → 융합 금지


def test_fused_added_point_edges_share_one_3d_id(scene2):
    meta, finals, projs = scene2
    all_ids = {f.id for f in finals}
    W = np.array([1.0, 0.0, 1.25])
    corrected = _corrected_view(projs, 0, all_ids) + _corrected_view(projs, 1, all_ids)
    added = []
    for ii in (0, 1):
        u, v = _pixel_of(meta, ii, W)
        a = Vertex(id=uuid4(), x=u, y=v, z=0.0, image_index=ii, source_vertex_id=None)
        added.append(a)
        corrected.append(a)
    anchor0 = next(cv for cv in corrected if cv.image_index == 0 and cv.source_vertex_id)
    anchor1 = next(cv for cv in corrected if cv.image_index == 1
                   and cv.source_vertex_id == anchor0.source_vertex_id)
    edges = [
        Edge(id=uuid4(), start_vertex_id=added[0].id, end_vertex_id=anchor0.id),
        Edge(id=uuid4(), start_vertex_id=added[1].id, end_vertex_id=anchor1.id),
    ]
    verts, out_edges = lift_corrections(meta, finals, corrected, edges)
    news = [v for v in verts if v.id not in {f.id for f in finals}]
    assert len(news) == 1
    # 두 뷰의 추가점 사본이 같은 3D id 로 매핑 → 같은 앵커로 잇는 두 엣지는 1개로 dedup
    assert len(out_edges) == 1
    assert {out_edges[0].start_vertex_id, out_edges[0].end_vertex_id} == \
        {news[0].id, anchor0.source_vertex_id}


def test_final_edge_without_covisible_view_is_preserved(scene2, final_edges2):
    """양 끝점이 같은 뷰에 함께 보인 적 없는 3D 엣지는 2D 수정본에 실릴 수 없다 —
    (room6: 뷰마다 코너 1개씩만 보여 천장/바닥 ring 이 통째로 소실) 원본 final edge 로 유지."""
    meta, finals, projs = scene2
    e = final_edges2[0]
    a, b = e.start_vertex_id, e.end_vertex_id
    corrected = _corrected_view(projs, 0, {a}) + _corrected_view(projs, 1, {b})
    _, out_edges = lift_corrections(meta, finals, corrected, [], final_edges=final_edges2)
    assert {frozenset((x.start_vertex_id, x.end_vertex_id)) for x in out_edges} == {frozenset((a, b))}


def test_final_edge_covisible_but_deleted_by_user_is_dropped(scene2, final_edges2):
    """양 끝점이 같은 뷰에 보였는데 수정본에 엣지가 없으면 사용자 삭제 — 복원하지 않는다."""
    meta, finals, projs = scene2
    e = final_edges2[0]
    a, b = e.start_vertex_id, e.end_vertex_id
    corrected = _corrected_view(projs, 0, {a, b})
    _, out_edges = lift_corrections(meta, finals, corrected, [], final_edges=final_edges2)
    assert out_edges == []
