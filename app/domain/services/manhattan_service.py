"""3D 맨해튼 가설 보정 — 수정본 lift 결과 정규화 (Phase 2 후처리, 추론 없음).

lift 로 확정된 3D 코너를 맨해튼 세계 가설(바닥/천장 수평 + 벽 직교)로 스냅한다:
  높이 — 각 코너를 recon_meta 의 바닥/천장 평면 중 가까운 쪽 높이로 스냅
  축   — 수평 엣지 방향의 지배각(mod 90°, 길이가중 원형평균)으로 직교 수평축 추정
  좌표 — 축 프레임의 1D 좌표를 클러스터 평균으로 스냅
        → 벽이 정확히 축정렬되고 수직 모서리(TC/BC 쌍)의 수평 위치가 일치한다
이동량은 클러스터 허용오차(merge_frac × 수평 extent)로 유계 —
비맨해튼(사선) 벽 코너는 허용오차 밖이라 뭉개지지 않고 보존된다.
"""
import logging
from math import atan2, cos, sin
from typing import Any
from uuid import UUID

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


def _snap_1d(vals: "np.ndarray[Any, Any]", tol: float) -> "np.ndarray[Any, Any]":
    """1D 단일연결 클러스터링 — 연속 간격 ≤ tol 인 값들을 클러스터 평균으로 치환."""
    order = np.argsort(vals)
    sv = vals[order]
    out = np.empty_like(vals)
    start = 0
    for i in range(1, len(sv) + 1):
        if i == len(sv) or sv[i] - sv[i - 1] > tol:
            out[order[start:i]] = sv[start:i].mean()
            start = i
    return out


def _dominant_angle(a: "np.ndarray[Any, Any]", b: "np.ndarray[Any, Any]",
                    h: "np.ndarray[Any, Any]",
                    idx: dict[UUID, int], edges: list[Edge]) -> float | None:
    """수평 엣지 방향의 지배각(mod 90°) — 4θ 길이가중 원형평균. 엣지 없으면 PCA 폴백."""
    s = c = 0.0
    for e in edges:
        i, j = idx.get(e.start_vertex_id), idx.get(e.end_vertex_id)
        if i is None or j is None:
            continue
        da, db = a[j] - a[i], b[j] - b[i]
        length = float(np.hypot(da, db))
        if length < 1e-9 or length < abs(h[j] - h[i]):  # 수직 모서리 제외
            continue
        ang = atan2(db, da)
        s += length * sin(4 * ang)
        c += length * cos(4 * ang)
    if s != 0.0 or c != 0.0:
        return 0.25 * atan2(s, c)
    pts = np.stack([a - a.mean(), b - b.mean()], axis=1)
    if len(pts) < 2 or not np.any(pts):
        return None
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    return float(atan2(vt[0, 1], vt[0, 0]))


def manhattan_snap(
    recon_meta: dict[str, Any],
    vertices: list[Vertex],
    edges: list[Edge],
    *,
    merge_frac: float = 0.06,
    single_plane_gate_frac: float = 0.25,
) -> list[Vertex]:
    """3D 코너를 맨해튼 가설로 보정 — id/순서 보존, 좌표만 스냅."""
    if len(vertices) < 2:
        return vertices

    v_up = np.asarray(recon_meta.get("v_up", [0.0, 0.0, 1.0]), dtype=float)
    nv = np.linalg.norm(v_up)
    if nv < 1e-9:
        return vertices
    v_up = v_up / nv

    p = np.array([[v.x, v.y, v.z] for v in vertices], dtype=float)
    h = p @ v_up
    hor = p - np.outer(h, v_up)

    ref = np.array([0.0, 0.0, 1.0]) if abs(v_up[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v_up, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v_up, e1)
    a, b = hor @ e1, hor @ e2
    extent = float(np.hypot(np.ptp(a), np.ptp(b)))

    # ── 높이 스냅: 바닥/천장 평면 중 가까운 쪽 ──────────────────────────────
    centroid_h = hor.mean(axis=0)
    h_floor = _plane_height(recon_meta.get("floor_plane"), v_up, centroid_h)
    h_ceil = _plane_height(recon_meta.get("ceil_plane"), v_up, centroid_h)
    levels = np.array([lv for lv in (h_floor, h_ceil) if lv is not None])
    if len(levels) == 2:
        h = levels[np.abs(h[:, None] - levels[None, :]).argmin(axis=1)]
    elif len(levels) == 1:
        gate = single_plane_gate_frac * max(extent, 1e-9)
        near = np.abs(h - levels[0]) < gate
        h = np.where(near, levels[0], h)

    # ── 축 스냅: 지배각 프레임에서 1D 좌표 클러스터 평균 ────────────────────
    idx = {v.id: i for i, v in enumerate(vertices)}
    theta = _dominant_angle(a, b, h, idx, edges)
    if theta is not None and extent > 1e-9:
        ct, st = cos(theta), sin(theta)
        u = a * ct + b * st
        w = -a * st + b * ct
        tol = merge_frac * extent
        u, w = _snap_1d(u, tol), _snap_1d(w, tol)
        a = u * ct - w * st
        b = u * st + w * ct
    else:
        logger.warning("manhattan_snap: 지배각 추정 불가 — 높이 스냅만 적용")

    snapped = a[:, None] * e1 + b[:, None] * e2 + h[:, None] * v_up
    return [
        Vertex(id=v.id, x=float(q[0]), y=float(q[1]), z=float(q[2]),
               image_index=v.image_index, source_vertex_id=v.source_vertex_id)
        for v, q in zip(vertices, snapped)
    ]
