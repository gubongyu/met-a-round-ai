"""기하 헬퍼 — 언프로젝션 · grid 법선 · 중력 up · 수평 기저.

`~/cv-to-3d-reconstruction`의 nh_*.py (normal-vote Hough top-down footprint) 연구
파이프라인에서 순수 기하 부분을 이식했다. DA3/GeoCalib 같은 무거운 모델 의존은 없고
numpy 만 쓴다 — 단위 테스트 가능.
"""
from __future__ import annotations

import numpy as np


def unproject_to_world(
    depth: np.ndarray, intr: np.ndarray, extr: np.ndarray
) -> np.ndarray:
    """depth[N,h,w], intr[N,3,3], extr[N,3,4](w2c) → world_points[N,h,w,3].

    X_c = depth · K⁻¹ · [u,v,1];  extr=[R|t] cam-from-world → X_w = Rᵀ(X_c − t).
    """
    N, H, W = depth.shape
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    pix = np.stack([us, vs, np.ones_like(us)], -1).astype(np.float64)  # (H,W,3)
    out = np.empty((N, H, W, 3), np.float32)
    for i in range(N):
        Kinv = np.linalg.inv(intr[i].astype(np.float64))
        dirs = pix.reshape(-1, 3) @ Kinv.T  # (HW,3) K⁻¹[u,v,1]
        Xc = dirs * depth[i].reshape(-1, 1).astype(np.float64)  # 카메라 좌표
        R = extr[i][:, :3].astype(np.float64)
        t = extr[i][:, 3].astype(np.float64)
        Xw = (Xc - t) @ R  # Rᵀ(Xc−t) = (Xc−t)@R
        out[i] = Xw.reshape(H, W, 3).astype(np.float32)
    return out


def camera_center(extr_i: np.ndarray) -> np.ndarray:
    """extr=[R|t] (w2c) → 카메라 중심 C = −Rᵀt (world)."""
    R = extr_i[:, :3].astype(np.float64)
    t = extr_i[:, 3].astype(np.float64)
    return -R.T @ t


def grid_normals(world_pts: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
    """world_points grid[h,w,3] → 픽셀별 표면 법선[h,w,3].

    n = cross(∂P/∂u, ∂P/∂v) 를 정규화하고 카메라 중심을 향하도록 부호를 맞춘다.
    """
    Wg = world_pts.astype(np.float64)
    du = np.gradient(Wg, axis=1)
    dv = np.gradient(Wg, axis=0)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9
    toward = cam_center[None, None, :] - Wg
    n[np.sum(n * toward, axis=2) < 0] *= -1
    return n


def world_up_from_gravity(
    gravity_cam: list[np.ndarray], extr: np.ndarray
) -> np.ndarray:
    """뷰별 카메라-프레임 중력 벡터 → world up (정규화).

    up_i = −R_iᵀ g_i (world), 뷰 평균 후 정규화. 부호(천장/바닥)는 상위에서 flip.
    """
    ups = []
    for i, g in enumerate(gravity_cam):
        R = extr[i][:, :3].astype(np.float64)
        gw = R.T @ np.asarray(g, np.float64)
        ups.append(-gw / (np.linalg.norm(gw) + 1e-9))
    up = np.mean(ups, axis=0)
    return up / (np.linalg.norm(up) + 1e-9)


def horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """up 에 직교하는 수평 기저 (e1, e2) 를 반환 (up, e1, e2 오른손 직교)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - ref.dot(up) * up
    e1 /= np.linalg.norm(e1) + 1e-9
    e2 = np.cross(up, e1)
    return e1, e2


def rot2(a: float) -> np.ndarray:
    """2D 회전행렬."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])
