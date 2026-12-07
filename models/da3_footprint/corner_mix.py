"""TC 코너 MIX — footprint 천장 링에 검출 코너를 더해 recall 을 보강한다.

확정 전략(`~/cv-to-3d-reconstruction` REPORT_FOOTPRINT.md "확정 코너 소스"):
  · TC(천장, 안 가림) = footprint ∪ 검출 코너 MIX   ← 여기
  · BC(바닥, 가림)    = footprint 단독               ← MIX 안 함(HAWP 융합 악화)

검출 코너 소스 두 방식 (GT 검증 room1, tol40@1024):
  · "hawp" = HAWP junction ∩ wall-ceiling 경계 (js≥0.3)  → F1 0.595, 확정본·기본값
  · "kink" = 천장 폴리라인 꺾임 ∩ DA3-depth 법선 3-way 링(ncl≥2) → F1 0.500, depth-only 대안

두 방식 모두 후보 픽셀을 그 픽셀의 DA3 world_point 로 3D 승격 → footprint 천장 코너와
fuse3 병합 → footprint 에 없던 "새 코너"만 추가로 반환한다(footprint 8코너는 이미 링에 있음).

이 모듈은 순수 numpy(+cv2) 로 단위 테스트 가능하다. HAWP 모델 추론 자체는 상위(model.py)가
수행하고 junction 배열만 넘긴다 — 무거운 의존을 여기서 끊는다.
"""
from __future__ import annotations

import cv2
import numpy as np

from models.vggt_recon.seg import L_CEIL, VOID


# ── 순수 기하 ────────────────────────────────────────────────────────────
def world_normals(world_pts: np.ndarray) -> np.ndarray:
    """world_points grid[h,w,3] → 픽셀별 표면 법선[h,w,3] (K-3D 외적, 정규화)."""
    Wg = world_pts.astype(np.float64)
    du = np.gradient(Wg, axis=1)
    dv = np.gradient(Wg, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    return n


def ceiling_kinks(local: np.ndarray, min_frac: float = 0.05) -> list[tuple[int, int]]:
    """seg 로컬맵 → 천장 하단 경계 폴리라인의 내부 꺾임 정점 = TC 후보 (grid 픽셀)."""
    h, w = local.shape
    is_c = local == L_CEIL
    c = np.full(w, -1, np.int32)
    for x in range(w):
        ys = np.flatnonzero(is_c[:, x])
        if ys.size:
            c[x] = ys.max()
    out: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if c[x] < 0:
            x += 1
            continue
        x0, last = x, x
        while x < w:
            if c[x] >= 0:
                last = x
                x += 1
            elif x - last <= 10 and np.any(c[x:min(w, x + 11)] >= 0):
                x += 1
            else:
                break
        xs = np.arange(x0, last + 1)
        ys = c[x0:last + 1].astype(np.float32)
        k = ys >= 0
        if k.sum() < 2 or xs.size < max(6, int(w * min_frac)):
            x = last + 1
            continue
        ys[~k] = np.interp(xs[~k], xs[k], ys[k])
        ys = np.convolve(ys, np.ones(9) / 9, "same")
        pts = np.stack([xs, ys], 1).astype(np.int32)
        apv = cv2.approxPolyDP(
            pts.reshape(-1, 1, 2), 0.012 * cv2.arcLength(pts.reshape(-1, 1, 2), False), False
        ).reshape(-1, 2)
        for vv in apv[1:-1]:
            out.append((int(vv[0]), int(vv[1])))
    return out


def _cluster_count(normals: list[np.ndarray], tol_deg: float = 28.0) -> int:
    """법선 리스트를 각도로 그리디 클러스터 → 크기 ≥3 클러스터 수 (면 개수 추정)."""
    tol = np.deg2rad(tol_deg)
    C: list[np.ndarray] = []
    M: list[list[np.ndarray]] = []
    for n in normals:
        b = -1
        for i, cc in enumerate(C):
            if np.arccos(np.clip(np.dot(n, cc / (np.linalg.norm(cc) + 1e-9)), -1, 1)) < tol:
                b = i
                break
        if b < 0:
            C.append(n.copy())
            M.append([n])
        else:
            M[b].append(n)
            C[b] = np.mean(M[b], 0)
    return len([m for m in M if len(m) >= 3])


def ring_plane_count(
    cx: int, cy: int, normals: np.ndarray, local: np.ndarray, r: int = 10, k: int = 28
) -> int:
    """(cx,cy) 주변 반경 r 링을 돌며 비-VOID 픽셀 법선의 서로 다른 면 개수.
    1=면내부, 2=경계선, ≥3=3-way 코너. 링 유효 픽셀 <50% 면 0."""
    H, W = local.shape
    ns: list[np.ndarray] = []
    val = 0
    for a in np.linspace(0, 2 * np.pi, k, endpoint=False):
        x, y = int(cx + r * np.cos(a)), int(cy + r * np.sin(a))
        if 0 <= x < W and 0 <= y < H and local[y, x] != VOID:
            ns.append(normals[y, x])
            val += 1
    return _cluster_count(ns) if val / k >= 0.5 else 0


def fuse3(pts: np.ndarray, tol: float) -> np.ndarray:
    """3D 점을 tol 반경 그리디 클러스터 → 클러스터 평균. (N,3) → (M,3)."""
    if len(pts) == 0:
        return np.zeros((0, 3), np.float64)
    used = [False] * len(pts)
    out = []
    for i in range(len(pts)):
        if used[i]:
            continue
        g = [pts[i]]
        used[i] = True
        for j in range(i + 1, len(pts)):
            if not used[j] and np.linalg.norm(pts[i] - pts[j]) < tol:
                g.append(pts[j])
                used[j] = True
        out.append(np.mean(g, 0))
    return np.asarray(out)


# ── 후보 추출 (뷰별 → 3D) ────────────────────────────────────────────────
def hawp_ceiling_candidates(
    juncs: np.ndarray,
    jscore: np.ndarray,
    seg_i: np.ndarray,
    world_i: np.ndarray,
    orig_hw: tuple[int, int],
    junc_score: float = 0.3,
    dilate_k: int = 9,
) -> np.ndarray:
    """HAWP junction(원본 px) 중 wall-ceiling 경계 마스크 안·js≥thresh → world 3D (N,3)."""
    from models.vggt_recon.seg import L_WALL

    H, W = seg_i.shape
    H0, W0 = orig_hw
    kk = np.ones((dilate_k, dilate_k), np.uint8)
    wc = (
        cv2.dilate((seg_i == L_CEIL).astype(np.uint8), kk)
        & cv2.dilate((seg_i == L_WALL).astype(np.uint8), kk)
    ).astype(bool)
    out = []
    for (jx, jy), js in zip(juncs, jscore):
        if js < junc_score:
            continue
        gx, gy = int(jx * W / W0), int(jy * H / H0)
        if 0 <= gx < W and 0 <= gy < H and wc[gy, gx]:
            X = world_i[gy, gx]
            if np.isfinite(X).all():
                out.append(X)
    return np.asarray(out) if out else np.zeros((0, 3), np.float64)


def kink_ceiling_candidates(
    seg_i: np.ndarray, world_i: np.ndarray, ring_min: int = 2
) -> np.ndarray:
    """천장 폴리라인 꺾임 중 DA3-depth 법선 3-way 링(≥ring_min) 통과 → world 3D (N,3).
    depth-only(HAWP 불필요) 대안 경로."""
    H, W = seg_i.shape
    n_i = world_normals(world_i)
    out = []
    for (kx, ky) in ceiling_kinks(seg_i):
        if 0 <= kx < W and 0 <= ky < H and ring_plane_count(kx, ky, n_i, seg_i) >= ring_min:
            X = world_i[ky, kx]
            if np.isfinite(X).all():
                out.append(X)
    return np.asarray(out) if out else np.zeros((0, 3), np.float64)


def new_tc_corners(
    footprint_tc: np.ndarray, candidates3d: np.ndarray, diag: float, tol_frac: float = 0.05
) -> np.ndarray:
    """footprint 천장 코너 ∪ 후보 3D 를 fuse → footprint 에 없던 '새 코너'만 반환 (N,3).

    footprint 코너는 이미 TC 링 정점으로 출력되므로, MIX 가 더하는 것은 fuse 후
    어떤 footprint 코너에도 tol 밖인 코너뿐이다(중복 회피)."""
    if len(candidates3d) == 0:
        return np.zeros((0, 3), np.float64)
    tol = diag * tol_frac
    fused = fuse3(np.vstack([footprint_tc, candidates3d]), tol)
    extra = []
    for f in fused:
        if len(footprint_tc) == 0 or min(np.linalg.norm(f - r) for r in footprint_tc) >= tol:
            extra.append(f)
    return np.asarray(extra) if extra else np.zeros((0, 3), np.float64)
