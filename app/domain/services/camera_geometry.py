"""핀홀 카메라 기하 — 투영/깊이보존 역투영/ray-평면 교차 (순수 numpy).

규약:
  extr : cam-from-world (3,4) [R|t], x_cam = R @ X + t
  intr : (3,3) K
  평면 : n·X + d = 0, |n| = 1
픽셀 좌표는 이 모듈에서는 항상 카메라 처리 해상도 기준 — 원본↔proc 스케일 변환은 호출자 책임.
"""
import numpy as np

_EPS = 1e-9


def project_point(intr: np.ndarray, extr: np.ndarray, X) -> tuple[float, float, float] | None:
    """world 3D → (u, v, z_cam). 카메라 뒤(z<=0)면 None."""
    x_cam = extr[:, :3] @ np.asarray(X, dtype=float) + extr[:, 3]
    z = float(x_cam[2])
    if z <= _EPS:
        return None
    uv = intr @ (x_cam / z)
    return float(uv[0]), float(uv[1]), z


def unproject_depth(intr: np.ndarray, extr: np.ndarray, u: float, v: float, z_cam: float) -> np.ndarray:
    """픽셀 (u,v) + 카메라 깊이 z_cam → world 3D (깊이 보존 역투영). z_cam > 0 (카메라 앞) 전제 — 위반 시 결과 미정의."""
    x_cam = z_cam * (np.linalg.inv(intr) @ np.array([u, v, 1.0]))
    R, t = extr[:, :3], extr[:, 3]
    return R.T @ (x_cam - t)


def pixel_ray(intr: np.ndarray, extr: np.ndarray, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """픽셀 → (world 카메라 중심, world 단위 방향 벡터)."""
    R, t = extr[:, :3], extr[:, 3]
    d_world = R.T @ (np.linalg.inv(intr) @ np.array([u, v, 1.0]))
    return -R.T @ t, d_world / np.linalg.norm(d_world)


def ray_plane(origin: np.ndarray, direction: np.ndarray, n: np.ndarray, d: float) -> np.ndarray | None:
    """ray ∩ 평면(n·X + d = 0). 전방(t>0) 교점 없으면 None."""
    denom = float(np.dot(n, direction))
    if abs(denom) < _EPS:
        return None
    t = -(float(np.dot(n, origin)) + d) / denom
    if t <= _EPS:
        return None
    return np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)


def ray_ray_closest(
    o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray
) -> tuple[float, float, float] | None:
    """두 직선의 최근접점 파라미터와 거리 → (t1, t2, dist). 평행이면 None.

    t 는 각 직선의 `o + t·d` 파라미터 — ray 로 쓸 때 t<0 이면 최근접점이 원점 뒤다.
    """
    d1 = np.asarray(d1, dtype=float)
    d2 = np.asarray(d2, dtype=float)
    w0 = np.asarray(o1, dtype=float) - np.asarray(o2, dtype=float)
    a, b, c = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2)
    d, e = float(d1 @ w0), float(d2 @ w0)
    denom = a * c - b * b
    if denom < _EPS:
        return None
    t1 = (b * e - c * d) / denom
    t2 = (a * e - b * d) / denom
    p1 = np.asarray(o1, dtype=float) + t1 * d1
    p2 = np.asarray(o2, dtype=float) + t2 * d2
    return t1, t2, float(np.linalg.norm(p1 - p2))


def triangulate_rays(origins: list, directions: list) -> np.ndarray | None:
    """여러 ray 의 최소제곱 교점 — Σ (I - d dᵀ)(X - o) = 0 을 푼다. 퇴화(near-parallel)면 None."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, directions, strict=True):
        d = np.asarray(d, dtype=float)
        d = d / np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ np.asarray(o, dtype=float)
    if np.linalg.cond(A) > 1e8:
        return None
    return np.linalg.solve(A, b)
