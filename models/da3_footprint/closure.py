"""폐곡 조립 — 무한연장 격자 + occupancy 라스터 contour + Xc/Yc 스냅 + staircase.

`~/cv-to-3d-reconstruction`의 `footprint_infinite.py` 조립을 이식했다. 각도-정렬
정렬 후 무한직선 교점을 잡던 옛 방식(recall gap/notch 에서 대각현 발생)을 대체한다.

핵심(대각 없음, concave notch 처리):
① 병합 벽선의 offset 을 축별로 모아 V/H 격자 좌표 Xc/Yc (스냅 타깃) 로 만든다.
② 천장+바닥 top-down 2D 점 (+ 벽 점) 을 yaw 프레임 라스터로 찍어 occupancy 이미지 생성
   → dilate + MORPH_CLOSE → 최대 external contour.
③ contour 를 approxPolyDP 로 단순화 → world-yaw 좌표로 역변환 → 각 정점을 Xc/Yc 로 스냅.
④ staircase(): 인접 정점을 축정렬(수평/수직)로 강제 → 모든 변이 축정렬인 직교 폴리곤.
⑤ yaw 역회전(@Rp.T) 으로 top-down(비회전) 좌표계 폴리곤 반환.

반환 계약은 model.py `_build_output` 과 호환 (polygon + interior/corners/gap_edges).
occupancy 조립은 내부벽/개별코너/gap 을 산출하지 않으므로 그 항목은 빈 리스트로 둔다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import rot2

_RES = 520


def _snap(v: float, arr: list, tol: float) -> float:
    if not arr:
        return v
    d = np.abs(np.array(arr) - v)
    i = int(d.argmin())
    return arr[i] if d[i] < tol else v


def _staircase(poly: np.ndarray) -> np.ndarray:
    """정점열을 축정렬(수평/수직) 변으로 강제 → 직교 폴리곤 (collinear/dup 제거)."""
    P = [poly[0].astype(float)]
    for i in range(1, len(poly) + 1):
        cur = P[-1]
        nx = poly[i % len(poly)].astype(float)
        dx, dy = nx - cur
        P.append(
            np.array([nx[0], cur[1]]) if abs(dx) >= abs(dy) else np.array([cur[0], nx[1]])
        )
    P = P[:-1]
    out: list = []
    m = len(P)
    for i in range(m):
        a, b, c = P[(i - 1) % m], P[i], P[(i + 1) % m]
        if np.linalg.norm(b - a) < 1e-6:
            continue
        # collinear 제거 (외적 ≈ 0)
        if abs((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]) < 1e-6:
            continue
        out.append(b)
    return np.array(out) if len(out) >= 4 else np.array(P)


def close_footprint(
    merged: list,
    aggregate_wall_pts: np.ndarray,
    diag: float,
    yaw: float,
    occ_pts: np.ndarray | None = None,
    res: int = _RES,
):
    """병합 벽선 + occupancy 점 → 대각 없는 직교 footprint 폴리곤.

    Parameters
    ----------
    merged : [(a,b), ...] 병합 벽 선분 (top-down 2D, 비회전).
    aggregate_wall_pts : (M,2) 전 뷰 벽 점 (top-down, 비회전) — occupancy 보강.
    diag : 장면 대각.
    yaw : 집합 벽점 minAreaRect 주방향 (rad) — 격자/라스터 정렬 프레임.
    occ_pts : (K,2) 천장+바닥 top-down 2D 점 (비회전). occupancy 라스터의 주 재료.
              None 이면 aggregate_wall_pts 만으로 라스터를 만든다(권장 X, 폴백).

    Returns
    -------
    dict {
      "polygon": [np.ndarray(2,), ...],  # 순서있는 직교 폴리곤 정점 (비회전 top-down)
      "interior": [],                     # occupancy 조립은 내부벽을 분리하지 않음
      "corners": [],                      # 개별 코너 산출 없음 (폴리곤 정점이 곧 코너)
      "gap_edges": [],                    # gap 개념 없음 (contour 로 항상 폐합)
    }
    """
    empty = {"polygon": [], "interior": [], "corners": [], "gap_edges": []}
    if len(merged) == 0:
        return empty

    Rp = rot2(yaw)
    Rm = rot2(-yaw)

    # ① 병합 벽선 offset → 축별 스냅 타깃 Xc / Yc (yaw 프레임)
    Xs: list = []
    Ys: list = []
    for a, b in merged:
        a = np.asarray(a, float) @ Rm.T
        b = np.asarray(b, float) @ Rm.T
        d = b - a
        if abs(d[0]) <= abs(d[1]):
            # near-vertical → 상수 x = V-line offset
            Xs.append(float(0.5 * (a[0] + b[0])))
        else:
            Ys.append(float(0.5 * (a[1] + b[1])))
    Xc = sorted(Xs)
    Yc = sorted(Ys)

    # ② occupancy 점 (천장+바닥 [+벽]) 을 yaw 프레임으로
    A = np.asarray(aggregate_wall_pts, float)
    pts_list = []
    if occ_pts is not None and len(occ_pts):
        pts_list.append(np.asarray(occ_pts, float))
    if len(A):
        pts_list.append(A)
    if not pts_list:
        return empty
    occ = np.vstack(pts_list) @ Rm.T
    wyaw = A @ Rm.T if len(A) else occ
    P2 = np.vstack([occ, wyaw])
    ylo = P2.min(0) - diag * 0.05
    yhi = P2.max(0) + diag * 0.05

    def toimg(P):
        return ((P - ylo) / (yhi - ylo + 1e-9) * (res - 1)).astype(np.int32)

    img = np.zeros((res, res), np.uint8)
    q = toimg(occ)
    q = q[(q >= 0).all(1) & (q < res).all(1)]
    if len(q) == 0:
        return empty
    img[q[:, 1], q[:, 0]] = 255
    img = cv2.dilate(img, np.ones((5, 5), np.uint8))
    kc = max(1, int(res * 0.05))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return empty

    # ③ 최대 contour → approxPolyDP → world-yaw 역변환 → Xc/Yc 스냅
    cnt = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(cnt, 0.012 * cv2.arcLength(cnt, True), True).reshape(-1, 2)
    if len(ap) < 3:
        return empty
    yc = ylo + ap / (res - 1) * (yhi - ylo)
    st = diag * 0.06
    yc = np.array([[_snap(p[0], Xc, st), _snap(p[1], Yc, st)] for p in yc])

    # ④ staircase → ⑤ yaw 역회전
    poly_yaw = _staircase(yc)
    if len(poly_yaw) < 3:
        return empty
    poly_w = poly_yaw @ Rp.T
    return {
        "polygon": [poly_w[k] for k in range(len(poly_w))],
        "interior": [],
        "corners": [],
        "gap_edges": [],
    }
