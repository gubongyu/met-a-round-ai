from uuid import uuid4

import pytest

from app.domain.models import Edge, Vertex
from app.domain.services.level_service import expand_floor_to_ceiling, flatten_levels

# z-up 방, 바닥 z=0 / 천장 z=2.5
META = {
    "v_up": [0.0, 0.0, 1.0],
    "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0},
    "ceil_plane": {"n": [0.0, 0.0, 1.0], "d": -2.5},
}


def _verts(coords):
    return [Vertex(id=uuid4(), x=x, y=y, z=z) for (x, y, z) in coords]


def test_floor_corners_flattened_and_horizontal_preserved():
    # 바닥 근처(z≈0) 코너가 흩어져 있어도 정확히 z=0 으로 평탄, x/y 는 보존
    verts = _verts([(0, 0, 0.0), (4, 0, 0.08), (4, 3, -0.05), (0, 3, 0.03)])
    out = flatten_levels(META, verts)
    for v, src in zip(out, verts):
        assert v.z == pytest.approx(0.0, abs=1e-9)
        assert (v.x, v.y) == (src.x, src.y)


def test_ceiling_small_spread_flattened_to_ceiling():
    # 천장 spread 0.1 < 0.15*2.5=0.375 → z=2.5 로 평탄
    verts = _verts([
        (0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0),
        (0, 0, 2.45), (4, 0, 2.55), (4, 3, 2.5), (0, 3, 2.52),
    ])
    out = flatten_levels(META, verts)
    for v in out[4:]:
        assert v.z == pytest.approx(2.5, abs=1e-9)


def test_ceiling_large_spread_preserved():
    # 천장 spread 0.8 > 0.375 → 보존(볼트 천장), 바닥은 여전히 평탄
    ceil = [(0, 0, 2.1), (4, 0, 2.9), (4, 3, 2.5), (0, 3, 2.4)]
    verts = _verts([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)] + ceil)
    out = flatten_levels(META, verts)
    assert sorted(round(v.z, 3) for v in out[4:]) == sorted(round(z, 3) for _, _, z in ceil)
    for v in out[:4]:
        assert v.z == pytest.approx(0.0, abs=1e-9)


def test_no_meta_or_no_floor_plane_is_noop():
    verts = _verts([(1, 2, 3.0), (4, 5, 6.0)])
    assert [(v.x, v.y, v.z) for v in flatten_levels(None, verts)] == [(1, 2, 3.0), (4, 5, 6.0)]
    assert [(v.x, v.y, v.z) for v in flatten_levels({"v_up": [0, 0, 1]}, verts)] == [
        (1, 2, 3.0),
        (4, 5, 6.0),
    ]


def test_floor_plane_only_snaps_near_gate_only():
    # 천장 평면 없음 → 바닥 gate 안쪽만 스냅, 먼(천장) 코너는 미변경
    meta = {"v_up": [0.0, 0.0, 1.0], "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0}}
    verts = _verts([(0, 0, 0.05), (4, 0, -0.03), (4, 3, 2.4), (0, 3, 2.5)])
    out = flatten_levels(meta, verts)
    assert out[0].z == pytest.approx(0.0, abs=1e-9)
    assert out[1].z == pytest.approx(0.0, abs=1e-9)
    assert out[2].z == pytest.approx(2.4, abs=1e-9)
    assert out[3].z == pytest.approx(2.5, abs=1e-9)


def test_ids_and_meta_preserved():
    sid = uuid4()
    verts = [Vertex(id=uuid4(), x=1.0, y=1.0, z=0.1, image_index=2, source_vertex_id=sid)]
    out = flatten_levels(META, verts)
    assert out[0].id == verts[0].id
    assert out[0].image_index == 2
    assert out[0].source_vertex_id == sid
    assert out[0].z == pytest.approx(0.0, abs=1e-9)


# ── expand_floor_to_ceiling ──────────────────────────────────────────────────

def _room(floor_xy, ceil_xy, *, vertical=True, floor_outline=True):
    """바닥/천장 코너 + (수직 벽·바닥 아웃라인·천장 아웃라인) 엣지 방 구성.

    vertical: True 면 F_i↔C_i 수직 엣지, 리스트면 그 인덱스만 연결.
    반환: (verts, edges, floor_ids, ceil_ids).
    """
    floor = [Vertex(id=uuid4(), x=x, y=y, z=0.0) for (x, y) in floor_xy]
    ceil = [Vertex(id=uuid4(), x=x, y=y, z=2.5) for (x, y) in ceil_xy]
    edges = []
    n = len(floor)
    vidx = range(n) if vertical is True else (vertical or [])
    for i in vidx:
        edges.append(Edge(id=uuid4(), start_vertex_id=floor[i].id, end_vertex_id=ceil[i].id))
    if floor_outline:
        for i in range(n):
            edges.append(Edge(id=uuid4(), start_vertex_id=floor[i].id,
                              end_vertex_id=floor[(i + 1) % n].id))
    m = len(ceil)
    for i in range(m):
        edges.append(Edge(id=uuid4(), start_vertex_id=ceil[i].id,
                          end_vertex_id=ceil[(i + 1) % m].id))
    return floor + ceil, edges, [v.id for v in floor], [v.id for v in ceil]


SMALL = [(1, 1), (-1, 1), (-1, -1), (1, -1)]      # 면적 4
BIG = [(2, 2), (-2, 2), (-2, -2), (2, -2)]        # 면적 16


def test_small_floor_expands_to_ceiling_footprint():
    verts, edges, fids, cids = _room(SMALL, BIG)
    out_v, _ = expand_floor_to_ceiling(META, verts, edges)
    by_id = {v.id: v for v in out_v}
    floor_xy = sorted((round(by_id[i].x, 3), round(by_id[i].y, 3)) for i in fids)
    ceil_xy = sorted((round(by_id[i].x, 3), round(by_id[i].y, 3)) for i in cids)
    assert floor_xy == ceil_xy                     # 바닥 footprint = 천장 footprint
    for i in fids:
        assert by_id[i].z == pytest.approx(0.0, abs=1e-9)   # 높이 보존


def test_floor_larger_than_ceiling_is_noop():
    verts, edges, _, _ = _room(BIG, SMALL)         # 바닥이 더 큼
    out_v, out_e = expand_floor_to_ceiling(META, verts, edges)
    assert [(v.id, v.x, v.y, v.z) for v in out_v] == [(v.id, v.x, v.y, v.z) for v in verts]
    assert [e.id for e in out_e] == [e.id for e in edges]


def test_unpaired_floor_corner_preserved():
    verts, edges, fids, _ = _room(SMALL, BIG, vertical=[0, 1, 2])   # F3 짝 없음
    out_v, _ = expand_floor_to_ceiling(META, verts, edges)
    f3 = next(v for v in out_v if v.id == fids[3])
    assert (f3.x, f3.y, f3.z) == (1, -1, 0.0)


def test_no_meta_or_no_ceil_plane_is_noop():
    verts, edges, _, _ = _room(SMALL, BIG)
    assert expand_floor_to_ceiling(None, verts, edges) == (verts, edges)
    meta = {"v_up": [0, 0, 1], "floor_plane": {"n": [0, 0, 1], "d": 0.0}}
    ov, oe = expand_floor_to_ceiling(meta, verts, edges)
    assert [v.id for v in ov] == [v.id for v in verts]
    assert [(v.x, v.y, v.z) for v in ov] == [(v.x, v.y, v.z) for v in verts]


def test_floor_outline_regenerated_others_preserved():
    verts, edges, fids, cids = _room(SMALL, BIG)
    fset, cset = set(fids), set(cids)
    vertical_ids = {e.id for e in edges
                    if (e.start_vertex_id in fset) != (e.end_vertex_id in fset)}
    ceil_outline_ids = {e.id for e in edges
                        if e.start_vertex_id in cset and e.end_vertex_id in cset}
    _, out_e = expand_floor_to_ceiling(META, verts, edges)
    out_ids = {e.id for e in out_e}
    # 천장 아웃라인·수직 엣지 id 보존
    assert vertical_ids <= out_ids
    assert ceil_outline_ids <= out_ids
    # 옛 바닥-바닥 엣지 제거, 새 바닥 순환 4엣지 생성
    floor_edges = [e for e in out_e
                   if e.start_vertex_id in fset and e.end_vertex_id in fset]
    assert len(floor_edges) == 4
    for e in floor_edges:
        assert e.id not in {oe.id for oe in edges}
