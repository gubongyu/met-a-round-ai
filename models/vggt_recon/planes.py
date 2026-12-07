"""구조 평면 기하 — RANSAC 평면 적합 + 평면 교선/교점.

`~/cv-to-3d-reconstruction`의 vggt_corners(fit_plane_ransac, project) +
vggt_plane_corners(fit_one_plane, extract_wall_planes, plane_line, line_plane) 이식.
순수 numpy — GPU 불필요, 단위 테스트 대상.
"""
import numpy as np


def fit_plane_ransac(pts, iters=500, thresh=None, seed=0):
    """pts(M,3) → (n(3), d, n_inliers, thresh) with n·X + d = 0, |n|=1."""
    rng = np.random.default_rng(seed)
    M = len(pts)
    if M < 50:
        return None
    if thresh is None:
        thresh = 0.02 * np.linalg.norm(pts.std(0))  # 스케일 적응
    best_in, best = None, None
    for _ in range(iters):
        idx = rng.choice(M, 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = -n @ p0
        inl = np.abs(pts @ n + d) < thresh
        c = int(inl.sum())
        if best_in is None or c > best_in:
            best_in, best = c, (n, d, inl)
    if best is None:
        return None
    n, d, inl = best
    # inlier 로 재적합(최소제곱: centroid + SVD 최소특이벡터)
    P = pts[inl]
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)  # full=True 면 U=(M,M) OOM
    n = Vt[-1]
    n = n / np.linalg.norm(n)
    d = -n @ c
    return n, d, int(inl.sum()), float(thresh)


def fit_one_plane(pts, thresh, iters=400, seed=0):
    """단일 평면 RANSAC → (n, d, inlier_mask). 재적합은 SVD 최소특이벡터."""
    rng = np.random.default_rng(seed)
    M = len(pts)
    if M < 50:
        return None
    best = None
    for _ in range(iters):
        idx = rng.choice(M, 3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = -n @ p0
        inl = np.abs(pts @ n + d) < thresh
        c = int(inl.sum())
        if best is None or c > best[0]:
            best = (c, n, d, inl)
    if best is None:
        return None
    _, n, d, inl = best
    P = pts[inl]
    ctr = P.mean(0)
    _, _, Vt = np.linalg.svd(P - ctr, full_matrices=False)
    n = Vt[-1]
    n = n / np.linalg.norm(n)
    d = -n @ ctr
    inl = np.abs(pts @ n + d) < thresh
    return n, d, inl


def extract_wall_planes(wall_pts, v_up, thresh, max_planes=6, min_frac=0.04, vert_tol_deg=25):
    """벽 점군 순차 RANSAC → 개별 벽면 평면. 수직(법선 ⊥ v_up) 게이트 + Manhattan 수직 snap.
    반환: [{n, d, pts(inliers), n_raw}]. 비수직 dominant 평면(가구 등)은 inlier 만 제거하고 skip."""
    total = max(1, len(wall_pts))
    work = wall_pts.copy()
    planes = []
    sin_tol = np.sin(np.radians(vert_tol_deg))
    for k in range(max_planes):
        if len(work) < max(50, int(min_frac * total)):
            break
        res = fit_one_plane(work, thresh, seed=k)
        if res is None:
            break
        n, d, inl = res
        ninl = int(inl.sum())
        if ninl < max(50, int(min_frac * total)):
            break
        inl_pts = work[inl]
        if abs(float(n @ v_up)) < sin_tol:  # 수직 벽면만 채택
            n_h = n - (n @ v_up) * v_up  # 법선을 v_up 직교평면으로 투영(정확히 수직)
            nh = np.linalg.norm(n_h)
            if nh > 1e-6:
                n_h = n_h / nh
                d_h = -n_h @ inl_pts.mean(0)
                planes.append({"n": n_h, "d": float(d_h), "pts": inl_pts, "n_raw": n})
        work = work[~inl]
    return planes


def plane_line(p1, p2):
    """두 평면 교선 → (point p0, unit dir) 또는 None."""
    n1, d1 = p1["n"], p1["d"]
    n2, d2 = p2["n"], p2["d"]
    direction = np.cross(n1, n2)
    nd = np.linalg.norm(direction)
    if nd < 1e-6:
        return None
    direction = direction / nd
    A = np.array([n1, n2, direction])
    b = np.array([-d1, -d2, 0.0])
    try:
        p0 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return p0, direction


def line_plane(p0, direction, n, d):
    """직선(p0+t·dir) ∩ 평면(n·X+d=0) → 3D 점 또는 None."""
    den = float(n @ direction)
    if abs(den) < 1e-9:
        return None
    t = -(float(n @ p0) + d) / den
    return p0 + t * direction


def project(world_pts, R, t, K):
    """world_pts(M,3) → 픽셀 (M,2), valid mask (z>0)."""
    Xc = world_pts @ R.T + t  # (M,3)
    z = Xc[:, 2]
    valid = z > 1e-4
    uv = (K @ Xc.T).T
    px = np.full((len(world_pts), 2), -1.0)
    px[valid] = uv[valid, :2] / uv[valid, 2:3]
    return px, valid


def sub_sample(pts, cap=3000, seed=0):
    if len(pts) <= cap:
        return pts
    rng = np.random.default_rng(seed)
    return pts[rng.choice(len(pts), cap, replace=False)]


def nearest_dist(P, pts):
    """점 P(3,) 에서 점군 pts(M,3) 까지 최소거리."""
    if len(pts) == 0:
        return np.inf
    return float(np.sqrt(((pts - P) ** 2).sum(1).min()))
