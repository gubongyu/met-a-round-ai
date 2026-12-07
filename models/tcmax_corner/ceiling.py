"""소스 C — 천장(wall-ceiling) 경계 폴리라인의 꺾임 정점 = TC 코너.

seg 의 wall-ceiling 경계를 컬럼별 최하단 천장행으로 1D 곡선화 → median 평활 →
연속 run 마다 approxPolyDP → **방향이 꺾이는 내부 정점**이 곧 TC.
HAWP 가 놓친 저대비 천장 코너를 기하만으로 회복한다 (recall 의 robust 증가원).

GPU·가중치 불필요 — 순수 기하. 단위 테스트 대상.
(cv-to-3d-reconstruction 실험 `best_work/tc_max.py` 에서 이식)
"""

import cv2
import numpy as np

from models.hawp_corner.labels import CEILING


def ceiling_boundary_runs(seg_map, gap_tol=10, med_k=9, min_run_frac=0.05):
    """Wall-ceiling 경계를 순서 있는 (x, y) 점 run 들로 반환.

    컬럼마다 y = 최하단 CEILING 행(천장-벽 전이). 천장이 안 보이는 컬럼은 곡선을
    끊지만, 짧은 gap(<= gap_tol)은 선형 보간으로 메워 천장선을 가로지르는 wall-wall
    모서리가 곡선을 조각내지 않게 한다. 각 연속 run 은 median 평활.
    """
    h, w = seg_map.shape
    is_ceil = seg_map == CEILING
    c = np.full(w, -1, np.int32)
    for x in range(w):
        ys = np.flatnonzero(is_ceil[:, x])
        if ys.size:
            c[x] = ys.max()

    runs, x = [], 0
    min_run = max(8, int(w * min_run_frac))
    while x < w:
        if c[x] < 0:
            x += 1
            continue
        x0 = x
        last_valid = x
        while x < w:
            if c[x] >= 0:
                last_valid = x
                x += 1
            elif x - last_valid <= gap_tol and \
                    np.any(c[x:min(w, x + gap_tol + 1)] >= 0):
                x += 1                      # 짧은 가림 gap 허용
            else:
                break
        xs = np.arange(x0, last_valid + 1)
        ys = c[x0:last_valid + 1].astype(np.float32)
        known = ys >= 0
        if known.sum() < 2 or xs.size < min_run:
            continue
        ys[~known] = np.interp(xs[~known], xs[known], ys[known])
        if med_k >= 3:
            ys = _med1d(ys, med_k)
        runs.append(np.stack([xs.astype(np.float32), ys], axis=1))
    return runs


def _med1d(v, k):
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    return np.array([np.median(vp[i:i + k]) for i in range(len(v))], np.float32)


def _turn_angle(p_prev, p, p_next):
    """폴리라인 정점 p 에서의 방향 변화각(도). 0 = 직진."""
    a = np.array(p) - np.array(p_prev)
    b = np.array(p_next) - np.array(p)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cosang = float(np.clip(np.dot(a, b) / (na * nb), -1, 1))
    return float(np.degrees(np.arccos(cosang)))


def ceiling_polyline_corners(runs, w, h, eps_frac=0.012,
                             angle_thresh=18.0, edge_margin=12):
    """소스 C: 천장 경계 폴리라인의 내부 꺾임 정점 = TC.

    Returns: list[{"pt": (x, y), "source": "C", "conf": float}]
    """
    cands = []
    eps = max(2.0, eps_frac * w)
    for run in runs:
        if len(run) < 3:
            continue
        approx = cv2.approxPolyDP(run.reshape(-1, 1, 2).astype(np.float32), eps, False)
        pts = approx.reshape(-1, 2)
        for i in range(1, len(pts) - 1):     # 내부 정점만
            ang = _turn_angle(pts[i - 1], pts[i], pts[i + 1])
            if ang < angle_thresh:
                continue
            px, py = float(pts[i][0]), float(pts[i][1])
            if not (edge_margin <= px < w - edge_margin and edge_margin <= py < h - edge_margin):
                continue
            cands.append({"pt": (int(round(px)), int(round(py))), "source": "C",
                          "conf": float(min(1.0, ang / 90.0))})
    return cands
