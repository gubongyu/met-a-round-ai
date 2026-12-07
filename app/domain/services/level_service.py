"""수평면 평탄화 보정 — Phase 2 3D 확정 후처리 (추론 없음).

바닥은 평평하다는 사전지식을 무조건 반영하고, 천장은 높이차가 급격하지 않을 때만
평탄화한다(볼트·경사·단차 천장 보존). recon_meta 의 바닥/천장 평면 높이로 코너의
v_up 방향 성분만 스냅하며 수평 위치·id·메타·엣지는 보존한다.

manhattan_service 와 동일한 v_up / 평면높이(_plane_height) 관례를 따른다.
"""
import logging
from typing import Any
from uuid import uuid4

import numpy as np

from app.domain.models import Edge, Vertex

logger = logging.getLogger(__name__)


def _plane_height(
    plane: dict[str, Any] | None, v_up: "np.ndarray[Any, Any]", centroid_h: "np.ndarray[Any, Any]"
) -> float | None:
    """평면(n·X+d=0)의 v_up 좌표 높이 — 수평이 아니면(법선이 v_up 과 45° 이상) None."""
    if not plane:
        return None
    n = np.asarray(plane["n"], dtype=float)
    nv = float(n @ v_up)
    if abs(nv) < 0.5:
        return None
    return -(float(n @ centroid_h) + float(plane["d"])) / nv


def flatten_levels(
    recon_meta: dict[str, Any] | None,
    vertices: list[Vertex],
    *,
    floor_gate_frac: float = 0.25,
    ceil_flat_frac: float = 0.15,
) -> list[Vertex]:
    """바닥(무조건)·천장(조건부) 수평면 평탄화 — id/순서/수평위치 보존, 높이만 스냅.

    floor_gate_frac 은 천장 평면이 없을 때만 바닥 분류에 쓰인다(있으면 nearest-level 분류).
    ceil_flat_frac 은 천장 코너 높이 spread 가 방 높이의 이 비율 이하일 때만 천장을 평탄화한다.
    """
    if not recon_meta or not recon_meta.get("floor_plane") or len(vertices) == 0:
        return vertices

    v_up = np.asarray(recon_meta.get("v_up", [0.0, 0.0, 1.0]), dtype=float)
    nv = np.linalg.norm(v_up)
    if nv < 1e-9:
        return vertices
    v_up = v_up / nv

    p = np.array([[v.x, v.y, v.z] for v in vertices], dtype=float)
    h = p @ v_up                       # 코너별 v_up 높이
    hor = p - np.outer(h, v_up)        # 수평 성분
    centroid_h = hor.mean(axis=0)

    h_floor = _plane_height(recon_meta.get("floor_plane"), v_up, centroid_h)
    if h_floor is None:
        return vertices                # 바닥 평면이 수평 아니면 평탄 정의 불가
    h_ceil = _plane_height(recon_meta.get("ceil_plane"), v_up, centroid_h)

    # 수평 extent (천장 평면 부재 시 바닥 분류 gate 용; h_ceil 있으면 미사용, 항상 계산)
    # — manhattan 과 동일 e1/e2 프레임. 단일/동일수평 코너(extent≈0)면 gate≈0 이라 no-ceil 퇴화 케이스는 스냅 안 됨.
    ref = np.array([0.0, 0.0, 1.0]) if abs(v_up[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v_up, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v_up, e1)
    extent = float(np.hypot(np.ptp(hor @ e1), np.ptp(hor @ e2)))

    # 분류: 바닥 / (천장) / 미변경
    if h_ceil is not None:
        is_floor = np.abs(h - h_floor) <= np.abs(h - h_ceil)
    else:
        is_floor = np.abs(h - h_floor) < floor_gate_frac * max(extent, 1e-9)

    new_h = h.copy()
    new_h[is_floor] = h_floor          # 바닥: 무조건 평탄

    # 천장: 조건부 평탄 (천장 평면 있고, 높이 spread 가 방 높이의 ceil_flat_frac 이하일 때만)
    if h_ceil is not None:
        is_ceil = ~is_floor
        if np.any(is_ceil):
            ch = h[is_ceil]
            spread = float(ch.max() - ch.min())
            room_h = abs(h_ceil - h_floor)
            if room_h > 1e-9 and spread <= ceil_flat_frac * room_h:
                new_h[is_ceil] = h_ceil

    # v_up 방향 성분만 new_h 로 이동 (수평 보존)
    p_new = p + np.outer(new_h - h, v_up)
    return [
        Vertex(id=v.id, x=float(q[0]), y=float(q[1]), z=float(q[2]),
               image_index=v.image_index, source_vertex_id=v.source_vertex_id)
        for v, q in zip(vertices, p_new)
    ]


def _polygon_area(pts2d: "np.ndarray[Any, Any]") -> float:
    """수평 2D 점들의 다각형 면적 — 무게중심 기준 각도 정렬 후 shoelace.

    점 3개 미만이면 면적 미정의 → 0.0.
    """
    if len(pts2d) < 3:
        return 0.0
    c = pts2d.mean(axis=0)
    ang = np.arctan2(pts2d[:, 1] - c[1], pts2d[:, 0] - c[0])
    q = pts2d[np.argsort(ang)]
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def expand_floor_to_ceiling(
    recon_meta: dict[str, Any] | None,
    vertices: list[Vertex],
    edges: list[Edge],
) -> tuple[list[Vertex], list[Edge]]:
    """바닥 footprint 가 천장보다 작으면 바닥을 천장 크기로 확장 — Phase 2 마지막 보정.

    각 바닥 코너를 수직 벽 엣지로 이어진 짝 천장 코너의 수평 위치로 스냅(높이 보존)하고,
    이동된 바닥 코너로 바닥 아웃라인 엣지를 재생성한다. 천장 코너·짝 없는 바닥 코너·천장
    아웃라인·수직 엣지는 보존한다. floor_area ≥ ceil_area 거나 메타/평면이 없으면 완전 no-op.
    """
    if not recon_meta or not recon_meta.get("floor_plane") or len(vertices) < 3:
        return vertices, edges

    v_up = np.asarray(recon_meta.get("v_up", [0.0, 0.0, 1.0]), dtype=float)
    nv = np.linalg.norm(v_up)
    if nv < 1e-9:
        return vertices, edges
    v_up = v_up / nv

    p = np.array([[v.x, v.y, v.z] for v in vertices], dtype=float)
    h = p @ v_up
    hor = p - np.outer(h, v_up)
    centroid_h = hor.mean(axis=0)

    h_floor = _plane_height(recon_meta.get("floor_plane"), v_up, centroid_h)
    h_ceil = _plane_height(recon_meta.get("ceil_plane"), v_up, centroid_h)
    if h_floor is None or h_ceil is None:
        return vertices, edges                      # 두 평면 없으면 분류 불가

    # 수평 프레임 (면적·정렬용) — manhattan/flatten 과 동일 e1/e2
    ref = np.array([0.0, 0.0, 1.0]) if abs(v_up[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v_up, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v_up, e1)
    uv = np.stack([hor @ e1, hor @ e2], axis=1)     # 코너별 (u, w) 수평좌표

    is_floor = np.abs(h - h_floor) <= np.abs(h - h_ceil)
    if is_floor.sum() < 3 or (~is_floor).sum() < 3:
        return vertices, edges                      # 면적 미정의

    if _polygon_area(uv[is_floor]) >= _polygon_area(uv[~is_floor]):
        return vertices, edges                      # 바닥이 작지 않으면 no-op

    idx = {v.id: i for i, v in enumerate(vertices)}
    floor_ids = {v.id for v, f in zip(vertices, is_floor) if f}
    ceil_ids = {v.id for v, f in zip(vertices, is_floor) if not f}

    # 수직 벽 엣지 → 바닥→천장 짝. 후보 여럿이면 수평 최근접.
    pair: dict[Any, Any] = {}
    for e in edges:
        a, b = e.start_vertex_id, e.end_vertex_id
        if a in floor_ids and b in ceil_ids:
            fid, cid = a, b
        elif b in floor_ids and a in ceil_ids:
            fid, cid = b, a
        else:
            continue
        cur = pair.get(fid)
        if cur is None or (
            np.linalg.norm(uv[idx[cid]] - uv[idx[fid]])
            < np.linalg.norm(uv[idx[cur]] - uv[idx[fid]])
        ):
            pair[fid] = cid

    # 스냅: 짝 있는 바닥 코너 → 천장 수평 + 바닥 높이 유지
    p_new = p.copy()
    for fid, cid in pair.items():
        i, j = idx[fid], idx[cid]
        p_new[i] = hor[j] + h[i] * v_up

    out_vertices = [
        Vertex(id=v.id, x=float(q[0]), y=float(q[1]), z=float(q[2]),
               image_index=v.image_index, source_vertex_id=v.source_vertex_id)
        for v, q in zip(vertices, p_new)
    ]

    # 바닥 아웃라인 재생성 — 옛 바닥-바닥 엣지 제거, 이동 후 각도순 순환 연결
    out_edges = [
        e for e in edges
        if not (e.start_vertex_id in floor_ids and e.end_vertex_id in floor_ids)
    ]
    floor_order = [v.id for v in vertices if v.id in floor_ids]
    fpts = np.array([p_new[idx[fid]] for fid in floor_order]) - centroid_h
    fang = np.arctan2(fpts @ e2, fpts @ e1)
    ring = [floor_order[k] for k in np.argsort(fang)]
    for k in range(len(ring)):
        out_edges.append(Edge(id=uuid4(), start_vertex_id=ring[k],
                              end_vertex_id=ring[(k + 1) % len(ring)]))

    return out_vertices, out_edges
