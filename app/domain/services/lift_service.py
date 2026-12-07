"""사용자 2D 수정본 → 3D lift (Phase 2 — 추론 없음).

analyze 가 저장한 recon_meta(카메라·평면·v_up)와 3D 결과(final_vertices)로:
  이동 — source_vertex_id 있는 점: 원본 3D 점의 카메라 깊이를 보존한 역투영, 다중 뷰는 평균
  삭제 — 모든 뷰에서 투영이 사라진 3D 점은 제거
  추가 — source 없는 점:
    ① 서로 다른 뷰의 ray 가 전방(t>0)에서 근접 교차하면 하나의 3D 점으로 삼각측량 융합
    ② 단일 뷰(또는 융합 실패)는 확정 3D 아웃라인에서 유도한 수직 벽 평면 후보 중
       세그먼트 범위·높이 게이트를 통과하는 최근접(t 최소) 교점에 스냅
    ③ 벽 후보가 없으면 픽셀 ray ∩ {천장|바닥} 평면 폴백 (ray·v_up 부호로 평면 선택)
엣지 — corrected_edges 를 2D→3D id 매핑으로 전면 재구성 (중복·미지 정점 제거)
       + 공동가시 뷰가 없던 원본 final edge 는 유지 (2D 로 수정·삭제 불가했던 엣지)
픽셀: 수정본은 원본 이미지 좌표 → proc 좌표로 변환 후 기하 계산.
주의: corrected_vertices 는 사용자가 유지한 **전체** 2D 점 집합이어야 한다 — 부재 = 삭제로 해석 (delta 전송 불가).
"""
import logging
from uuid import UUID, uuid4

import numpy as np

from app.domain.models import Edge, Vertex
from app.domain.services.camera_geometry import (
    pixel_ray,
    project_point,
    ray_plane,
    ray_ray_closest,
    triangulate_rays,
    unproject_depth,
)

logger = logging.getLogger(__name__)

_FALLBACK_MERGE_DIST = 0.15   # 장면 크기를 모를 때의 융합 임계 (metric 근사)
_MERGE_FRAC = 0.05            # 융합 임계 = 장면 대각선 × frac
_WALL_EXTENT_FRAC = 0.1       # 벽 세그먼트 범위 게이트 여유 (엣지 길이 비율)
_HEIGHT_MARGIN_FRAC = 0.05    # 벽 교점 높이 게이트 여유 (장면 대각선 비율)


def _view_params(recon_meta: dict, image_index: int | None):
    """image_index → (intr, extr, (sx, sy)) — sx/sy 는 원본→proc 스케일."""
    if image_index is None:
        return None
    for mv in recon_meta.get("views", []):
        if mv["image_index"] == image_index:
            ph, pw = mv["proc_hw"]
            oh, ow = mv["orig_hw"]
            return np.array(mv["intrinsic"]), np.array(mv["extrinsic"]), (pw / ow, ph / oh)
    return None


def _cluster_added_rays(adds: list[tuple[Vertex, np.ndarray, np.ndarray, int]],
                        tol: float) -> list[list[int]]:
    """추가점 ray 를 view-disjoint 클러스터로 묶는다.

    병합 조건: 클러스터에 같은 뷰가 없고, 모든 멤버와의 최근접 거리가 tol 미만이며
    최근접점이 양쪽 ray 전방(t>0) — 공축 카메라에서 다른 코너 ray 끼리의
    카메라-뒤 교차(오병합)를 t 게이트로 차단한다.
    """
    clusters: list[list[int]] = []
    for i, (_, o, d, ii) in enumerate(adds):
        placed = False
        for cl in clusters:
            if any(adds[j][3] == ii for j in cl):
                continue
            ok = True
            for j in cl:
                r = ray_ray_closest(o, d, adds[j][1], adds[j][2])
                if r is None or r[0] <= 0 or r[1] <= 0 or r[2] >= tol:
                    ok = False
                    break
            if ok:
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters


def _wall_candidates(final_vertices: list[Vertex], final_edges: list[Edge] | None,
                     v_up: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray, float]]:
    """수평(아웃라인) final edge → 수직 벽 평면 후보 [(n, d, p0, edge_dir, edge_len)].

    벽 평면은 recon_meta 에 없으므로 확정 3D 아웃라인에서 유도한다. 수직 모서리
    (엣지 방향이 v_up 과 가까움)는 평면을 정의하지 않아 제외.
    """
    if not final_edges:
        return []
    pos = {v.id: np.array([v.x, v.y, v.z]) for v in final_vertices}
    walls: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, float]] = []
    for e in final_edges:
        a, b = pos.get(e.start_vertex_id), pos.get(e.end_vertex_id)
        if a is None or b is None:
            continue
        ev = b - a
        length = float(np.linalg.norm(ev))
        if length < 1e-9:
            continue
        ed = ev / length
        if abs(float(ed @ v_up)) > 0.3:
            continue  # 수직 모서리 엣지 — 벽 평면 정의 불가
        n = np.cross(ed, v_up)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n = n / nn
        walls.append((n, -float(n @ a), a, ed, length))
    return walls


def _lift_added_single(origin: np.ndarray, direction: np.ndarray, v_up: np.ndarray,
                       floor, ceil, walls, h_lo: float, h_hi: float,
                       vertex_id: UUID) -> np.ndarray | None:
    """단일 뷰 추가점 lift.

    ① 벽 평면 후보 중 세그먼트 범위·높이 게이트를 통과하는 최근접(t 최소) 교점
    ② 없으면 ray·v_up 부호로 {천장|바닥} 평면 스냅 (종전 동작)
    """
    best: tuple[float, np.ndarray] | None = None
    for n, d, p0, ed, length in walls:
        X = ray_plane(origin, direction, n, d)
        if X is None:
            continue
        s = float((X - p0) @ ed)
        margin = _WALL_EXTENT_FRAC * length
        if not (-margin <= s <= length + margin):
            continue
        h = float(X @ v_up)
        if not (h_lo <= h <= h_hi):
            continue
        t = float(np.linalg.norm(X - origin))
        if best is None or t < best[0]:
            best = (t, X)
    if best is not None:
        return best[1]
    plane = ceil if float(direction @ v_up) > 0 else floor
    if plane is None:
        logger.warning("lift: 추가점 대상 평면 없음(메타 결손) — vertex %s 무시", vertex_id)
        return None
    X = ray_plane(origin, direction, np.array(plane["n"]), float(plane["d"]))
    if X is None:
        logger.warning("lift: 추가점 평면 교차 실패(기하 퇴화) — vertex %s 무시", vertex_id)
    return X


def lift_corrections(
    recon_meta: dict,
    final_vertices: list[Vertex],
    corrected_vertices: list[Vertex],
    corrected_edges: list[Edge],
    final_edges: list[Edge] | None = None,
) -> tuple[list[Vertex], list[Edge]]:
    orig3d = {v.id: np.array([v.x, v.y, v.z]) for v in final_vertices}
    lifted: dict[UUID, list[np.ndarray]] = {}   # 3D id → lift 좌표 후보 (뷰별)
    corr2d_to_3d: dict[UUID, UUID] = {}          # 수정본 2D id → 3D id
    new_vertices: list[Vertex] = []
    adds: list[tuple[Vertex, np.ndarray, np.ndarray, int]] = []  # (cv, origin, dir, view)

    v_up = np.array(recon_meta["v_up"])
    floor = recon_meta.get("floor_plane")
    ceil = recon_meta.get("ceil_plane")

    for cv in corrected_vertices:
        params = _view_params(recon_meta, cv.image_index)
        if params is None:
            logger.warning("lift: 뷰 카메라 없음 — vertex %s (image_index=%s) 무시", cv.id, cv.image_index)
            continue
        intr, extr, (sx, sy) = params
        u, v = cv.x * sx, cv.y * sy

        if cv.source_vertex_id is not None:
            X0 = orig3d.get(cv.source_vertex_id)
            if X0 is None:
                logger.warning("lift: 원본 3D 점 없음 — source %s 무시", cv.source_vertex_id)
                continue
            p = project_point(intr, extr, X0)
            if p is None:
                logger.warning("lift: 원본 3D 점이 카메라 뒤 — source %s 무시", cv.source_vertex_id)
                continue
            X = unproject_depth(intr, extr, u, v, p[2])
            lifted.setdefault(cv.source_vertex_id, []).append(X)
            corr2d_to_3d[cv.id] = cv.source_vertex_id
        else:
            origin, direction = pixel_ray(intr, extr, u, v)
            adds.append((cv, origin, direction, int(cv.image_index)))

    # ── 추가점: 뷰 간 삼각측량 융합 → 단일뷰 평면 폴백 ────────────────────
    scene = (np.array([[v.x, v.y, v.z] for v in final_vertices])
             if len(final_vertices) >= 2 else None)
    diag = float(np.linalg.norm(scene.max(0) - scene.min(0))) if scene is not None else 0.0
    tol = _MERGE_FRAC * diag if diag > 0 else _FALLBACK_MERGE_DIST

    walls = _wall_candidates(final_vertices, final_edges, v_up)
    if scene is not None:
        heights = scene @ v_up
        h_margin = _HEIGHT_MARGIN_FRAC * diag
        h_lo, h_hi = float(heights.min()) - h_margin, float(heights.max()) + h_margin
    else:
        h_lo, h_hi = -np.inf, np.inf

    for cl in _cluster_added_rays(adds, tol):
        X = None
        if len(cl) >= 2:
            X = triangulate_rays([adds[j][1] for j in cl], [adds[j][2] for j in cl])
            if X is not None and any(
                float((X - adds[j][1]) @ adds[j][2]) <= 0 for j in cl
            ):
                X = None  # 카메라 뒤 삼각측량 — 융합 포기
        if X is not None:
            nid = uuid4()
            new_vertices.append(Vertex(id=nid, x=float(X[0]), y=float(X[1]), z=float(X[2])))
            for j in cl:
                corr2d_to_3d[adds[j][0].id] = nid
            continue
        for j in cl:  # 단일 뷰(또는 융합 실패) 폴백
            cv, origin, direction, _ = adds[j]
            Xs = _lift_added_single(origin, direction, v_up, floor, ceil,
                                    walls, h_lo, h_hi, cv.id)
            if Xs is None:
                continue
            nid = uuid4()
            new_vertices.append(Vertex(id=nid, x=float(Xs[0]), y=float(Xs[1]), z=float(Xs[2])))
            corr2d_to_3d[cv.id] = nid

    # 유지된 3D 점 = lift 후보가 있는 점 (없으면 전 뷰 삭제 → 제거)
    out_vertices = [
        Vertex(id=vid, x=float(np.mean([c[0] for c in cands])),
               y=float(np.mean([c[1] for c in cands])),
               z=float(np.mean([c[2] for c in cands])))
        for vid, cands in lifted.items()
    ] + new_vertices

    out_edges: list[Edge] = []
    seen: set[frozenset] = set()
    for ce in corrected_edges:
        a = corr2d_to_3d.get(ce.start_vertex_id)
        b = corr2d_to_3d.get(ce.end_vertex_id)
        if a is None or b is None or a == b:
            continue
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        out_edges.append(Edge(id=uuid4(), start_vertex_id=a, end_vertex_id=b))

    # 공동가시 뷰가 없던 원본 3D 엣지는 2D 수정본에 실릴 수 없어(사용자가 지울 기회도 없음)
    # 위 재구성에서 빠진다 — 뷰마다 코너 1개씩만 보이면 천장/바닥 ring 이 통째로 소실.
    # 양 끝점이 살아 있고 어느 수정 뷰에도 함께 없었던 엣지는 원본대로 유지한다.
    views_of: dict[UUID, set[int]] = {}
    for cv in corrected_vertices:
        if cv.source_vertex_id in lifted and cv.image_index is not None:
            views_of.setdefault(cv.source_vertex_id, set()).add(int(cv.image_index))
    for fe in final_edges or []:
        a, b = fe.start_vertex_id, fe.end_vertex_id
        key = frozenset((a, b))
        if a == b or key in seen or a not in lifted or b not in lifted:
            continue
        if views_of.get(a, set()) & views_of.get(b, set()):
            continue  # 함께 보였는데 수정본에 없음 = 사용자 삭제
        seen.add(key)
        out_edges.append(Edge(id=uuid4(), start_vertex_id=a, end_vertex_id=b))
    return out_vertices, out_edges
