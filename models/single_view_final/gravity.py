"""소스 G — 중력 방향 + disparity 기하 floor-drop (BC 외삽).

TC(천장-벽 코너)에서 3D 중력 방향을 이미지에 투영한 직선을 따라 벽 구간의
disparity 를 선형 적합해, 가려진 아래쪽으로 외삽 → 바닥 disparity 평면과의
교점을 BC(바닥-벽 코너)로 확정한다. 전부 순수 numpy.
(cv-to-3d-reconstruction 실험 `09_room_structure/room_structure.py` 에서 이식)
"""

import numpy as np

from models.hawp_corner.labels import CEILING, FLOOR, WALL


def gravity_dir2d(pt, K, g_vec):
    """이미지 점 pt 에서 3D 중력방향 g 의 2D 투영 방향 (아래쪽으로 정규화)."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    gx, gy, gz = g_vec
    dx = fx * gx - (pt[0] - cx) * gz
    dy = fy * gy - (pt[1] - cy) * gz
    n = float(np.hypot(dx, dy))
    if n < 1e-6:
        return np.array([0.0, 1.0])
    d = np.array([dx / n, dy / n])
    return d if d[1] > 0 else -d


def fit_floor_disparity_plane(depth, seg_map, min_frac=0.005):
    """바닥 disparity 평면 disp ≈ a·u + b·v + c (2회 inlier 재적합)."""
    h, w = seg_map.shape
    ys, xs = np.nonzero(seg_map == FLOOR)
    if xs.size < min_frac * h * w:
        return None
    idx = np.random.default_rng(0).choice(xs.size, min(6000, xs.size), replace=False)
    xs, ys = xs[idx].astype(np.float64), ys[idx].astype(np.float64)
    d = depth[ys.astype(int), xs.astype(int)].astype(np.float64)
    A = np.stack([xs, ys, np.ones_like(xs)], 1)
    coef = None
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A, d, rcond=None)
        resid = np.abs(A @ coef - d)
        keep = resid < max(1e-6, 2.0 * np.median(resid) + 1e-9)
        if keep.sum() < 50:
            return None
        A, d = A[keep], d[keep]
    return coef  # (a, b, c)


def gravity_drop_bc(tc_pt, K, g_vec, depth, seg_map, floor_plane,
                    min_samples=25, min_span=35.0, max_t_frac=1.4):
    """TC → 중력방향 직선 위 disparity 선형 외삽 ∩ 바닥 disparity 평면 = BC.

    3D 직선 위의 점들은 이미지 직선을 따라 disparity 가 선형이므로, 벽이 보이는
    구간에서 (t, disp) 를 적합해 가려진 아래쪽으로 외삽할 수 있다(상대깊이로 충분).
    """
    if floor_plane is None:
        return None
    h, w = seg_map.shape
    d2 = gravity_dir2d(tc_pt, K, g_vec)
    x0, y0 = float(tc_pt[0]), float(tc_pt[1])
    ts, ds = [], []
    t = 6.0
    while t < max_t_frac * h:
        x, y = x0 + t * d2[0], y0 + t * d2[1]
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            break
        lab = seg_map[yi, xi]
        if lab == FLOOR:
            break                       # 바닥이 보이면 그 지점까지가 벽
        if lab == WALL:
            ts.append(t)
            ds.append(float(depth[yi, xi]))
        elif lab != CEILING:            # 장애물(VOID) — 시각 증거 끝
            break
        t += 3.0
    if len(ts) < min_samples or (ts[-1] - ts[0]) < min_span:
        return None
    ts, ds = np.array(ts), np.array(ds)
    s, d0 = np.polyfit(ts, ds, 1)
    a, b, c = floor_plane
    denom = s - a * d2[0] - b * d2[1]
    if abs(denom) < 1e-9:
        return None
    t_star = (a * x0 + b * y0 + c - d0) / denom
    if t_star <= ts[-1] * 0.8 or t_star > max_t_frac * h:
        return None
    bx, by = x0 + t_star * d2[0], y0 + t_star * d2[1]
    if not (0 <= bx < w and 0 <= by < h + 0.12 * h):
        return None
    return (int(round(bx)), int(round(min(by, h - 1)))), d2
