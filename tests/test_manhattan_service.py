from uuid import uuid4

import numpy as np
import pytest

from app.domain.models import Edge, Vertex
from app.domain.services.manhattan_service import manhattan_snap

META = {
    "v_up": [0.0, 0.0, 1.0],
    "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0},     # z = 0
    "ceil_plane": {"n": [0.0, 0.0, 1.0], "d": -2.5},     # z = 2.5
}


def _box_room(noise=0.0, seed=0):
    """4×3 직사각형 방 — BC 4개(z≈0) + TC 4개(z≈2.5), 바닥/천장 아웃라인 + 수직 모서리."""
    rng = np.random.default_rng(seed)
    xy = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    bc = [Vertex(id=uuid4(), x=x, y=y, z=0.0) for x, y in xy]
    tc = [Vertex(id=uuid4(), x=x, y=y, z=2.5) for x, y in xy]
    verts = bc + tc
    if noise:
        for v in verts:
            v.x += float(rng.uniform(-noise, noise))
            v.y += float(rng.uniform(-noise, noise))
            v.z += float(rng.uniform(-noise, noise))
    edges = []
    for ring in (bc, tc):
        for i in range(4):
            edges.append(Edge(id=uuid4(), start_vertex_id=ring[i].id,
                              end_vertex_id=ring[(i + 1) % 4].id))
    for b, t in zip(bc, tc):
        edges.append(Edge(id=uuid4(), start_vertex_id=b.id, end_vertex_id=t.id))
    return verts, edges, bc, tc


def test_heights_snap_to_floor_and_ceiling_planes():
    verts, edges, bc, tc = _box_room(noise=0.05)
    out = manhattan_snap(META, verts, edges)
    by_id = {v.id: v for v in out}
    for v in bc:
        assert by_id[v.id].z == pytest.approx(0.0, abs=1e-9)
    for v in tc:
        assert by_id[v.id].z == pytest.approx(2.5, abs=1e-9)


def test_noisy_box_becomes_exact_rectangle():
    """스냅 후 바닥 아웃라인은 (지배각 프레임에서) 정확한 직사각형이어야 한다."""
    verts, edges, bc, _ = _box_room(noise=0.05)
    out = manhattan_snap(META, verts, edges)
    by_id = {v.id: v for v in out}
    p = [np.array([by_id[v.id].x, by_id[v.id].y]) for v in bc]
    sides = [p[(i + 1) % 4] - p[i] for i in range(4)]
    for i in range(4):  # 인접 변 정확히 직각
        assert sides[i] @ sides[(i + 1) % 4] == pytest.approx(0.0, abs=1e-9)
    lengths = sorted(float(np.linalg.norm(s)) for s in sides)
    assert lengths[0] == pytest.approx(lengths[1], abs=1e-9)  # 대변 길이 일치
    assert lengths[2] == pytest.approx(lengths[3], abs=1e-9)
    assert lengths[0] == pytest.approx(3.0, abs=0.1)  # 원본 스케일 유지
    assert lengths[2] == pytest.approx(4.0, abs=0.1)


def test_vertical_tc_bc_pairs_align_exactly():
    verts, edges, bc, tc = _box_room(noise=0.05)
    out = manhattan_snap(META, verts, edges)
    by_id = {v.id: v for v in out}
    for b, t in zip(bc, tc):
        assert by_id[b.id].x == pytest.approx(by_id[t.id].x, abs=1e-9)
        assert by_id[b.id].y == pytest.approx(by_id[t.id].y, abs=1e-9)


def test_rotated_room_snaps_in_its_own_frame():
    """월드축과 30° 틀어진 방 — 지배각 추정으로 그 프레임에서 직각 스냅."""
    verts, edges, bc, _ = _box_room(noise=0.04, seed=1)
    th = np.radians(30)
    c, s = np.cos(th), np.sin(th)
    for v in verts:
        v.x, v.y = c * v.x - s * v.y, s * v.x + c * v.y
    out = manhattan_snap(META, verts, edges)
    by_id = {v.id: v for v in out}
    p = [np.array([by_id[v.id].x, by_id[v.id].y]) for v in bc]
    for i in range(4):
        d1 = p[(i + 1) % 4] - p[i]
        d2 = p[(i - 1) % 4] - p[i]
        cos_angle = d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2))
        assert cos_angle == pytest.approx(0.0, abs=1e-6)  # 정확한 직각


def test_non_manhattan_diagonal_wall_is_preserved():
    """사선 벽 코너는 클러스터 허용오차 밖 — 붕괴되지 않아야 한다."""
    xy = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (1.5, 3.0), (0.0, 1.5)]
    verts = [Vertex(id=uuid4(), x=x, y=y, z=0.0) for x, y in xy]
    edges = [Edge(id=uuid4(), start_vertex_id=verts[i].id,
                  end_vertex_id=verts[(i + 1) % 5].id) for i in range(5)]
    out = manhattan_snap(META, verts, edges)
    by_id = {v.id: v for v in out}
    a = np.array([by_id[verts[3].id].x, by_id[verts[3].id].y])
    b = np.array([by_id[verts[4].id].x, by_id[verts[4].id].y])
    # 사선 엣지 방향이 축정렬로 뭉개지지 않음
    d = a - b
    assert abs(d[0]) > 0.5 and abs(d[1]) > 0.5


def test_ids_and_count_preserved():
    verts, edges, _, _ = _box_room(noise=0.05)
    out = manhattan_snap(META, verts, edges)
    assert [v.id for v in out] == [v.id for v in verts]


def test_missing_planes_and_few_vertices_no_crash():
    meta = {"v_up": [0.0, 0.0, 1.0]}
    v = Vertex(id=uuid4(), x=1.0, y=2.0, z=3.0)
    out = manhattan_snap(meta, [v], [])
    assert len(out) == 1
    assert (out[0].x, out[0].y, out[0].z) == (1.0, 2.0, 3.0)


def test_single_plane_only_snaps_nearby_points():
    """천장 평면이 없으면 바닥 근처 점만 스냅 — 먼 점(천장 코너)은 높이 유지."""
    meta = {"v_up": [0.0, 0.0, 1.0], "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0}}
    near = Vertex(id=uuid4(), x=0.0, y=0.0, z=0.05)
    far = Vertex(id=uuid4(), x=4.0, y=3.0, z=2.4)
    out = manhattan_snap(meta, [near, far], [])
    by_id = {v.id: v for v in out}
    assert by_id[near.id].z == pytest.approx(0.0, abs=1e-9)
    assert by_id[far.id].z == pytest.approx(2.4, abs=1e-9)
