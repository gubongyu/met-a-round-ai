"""MASt3R GA → VGGT-Z 어댑터 순수 테스트 (GPU 불필요).

`~/cv-to-3d-reconstruction/tests/unit/test_mastr_backbone.py` 포팅 — npz 로딩
대신 in-memory ga dict 를 입력받도록 적응. w2c 역변환·grid 통일·intrinsics 스케일.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from models.mastr_recon.adapter import ga_to_z, w2c_from_cam2w  # noqa: E402


def _rand_rotation(rng):
    """det>0 인 랜덤 직교행렬 (QR)."""
    R, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    return R


def test_w2c_inverts_cam2w():
    rng = np.random.default_rng(0)
    Rc = _rand_rotation(rng)
    tc = rng.standard_normal(3)
    cam2w = np.eye(4)
    cam2w[:3, :3] = Rc
    cam2w[:3, 3] = tc

    extr = w2c_from_cam2w(cam2w[None])[0]
    R, t = extr[:, :3], extr[:, 3]

    Xc = rng.standard_normal(3)
    Xw = Rc @ Xc + tc          # cam→world
    back = R @ Xw + t          # world→cam
    assert np.allclose(back, Xc, atol=1e-4)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-4)


def test_w2c_single_and_batch_shapes():
    rng = np.random.default_rng(1)
    cam2w = np.stack([np.eye(4) for _ in range(3)])
    for i in range(3):
        cam2w[i, :3, :3] = _rand_rotation(rng)
        cam2w[i, :3, 3] = rng.standard_normal(3)
    assert w2c_from_cam2w(cam2w).shape == (3, 3, 4)
    assert w2c_from_cam2w(cam2w[0]).shape == (3, 4)


def _uniform_ga(n=2, Hg=24, Wg=32):
    rng = np.random.default_rng(2)
    pts3d = rng.standard_normal((n, Hg, Wg, 3)).astype(np.float32)
    confs = rng.random((n, Hg, Wg)).astype(np.float32)
    depths = rng.random((n, Hg, Wg)).astype(np.float32)
    cam2w = np.stack([np.eye(4, dtype=np.float32) for _ in range(n)])
    K = np.array([[100.0, 0, Wg / 2], [0, 100.0, Hg / 2], [0, 0, 1]], np.float32)
    intrinsics = np.stack([K.copy() for _ in range(n)])
    return {"pts3d": pts3d, "confs": confs, "depths": depths,
            "cam2w": cam2w, "intrinsics": intrinsics,
            "focals": np.full(n, 100.0, np.float32)}


def test_ga_to_z_uniform_shapes_and_principal_point():
    ga = _uniform_ga(n=2, Hg=24, Wg=32)
    Z = ga_to_z(ga)
    N, H, W, c = Z["world_points"].shape
    assert (N, H, W, c) == (2, 24, 32, 3)
    assert Z["conf"].shape == (2, 24, 32)
    assert Z["extr"].shape == (2, 3, 4)
    assert Z["intr"].shape == (2, 3, 3)
    # 주점이 이미지 중심 근처 (스케일 안 바뀐 균일 grid 라 정확히 W/2)
    assert abs(Z["intr"][0][0, 2] - W / 2) < W * 0.15
    assert abs(Z["intr"][0][1, 2] - H / 2) < H * 0.15
    assert Z["world_points"].dtype == np.float32


def test_ga_to_z_object_array_mixed_grids_unifies_to_min_common():
    rng = np.random.default_rng(3)
    # 뷰 0: 24×32, 뷰 1: 48×64 (2배) → 최소 공통 24×32.
    grids = [(24, 32), (48, 64)]
    pts = np.empty(2, dtype=object)
    cnf = np.empty(2, dtype=object)
    dep = np.empty(2, dtype=object)
    intrinsics = np.empty((2, 3, 3), np.float32)
    for i, (Hg, Wg) in enumerate(grids):
        pts[i] = rng.standard_normal((Hg, Wg, 3)).astype(np.float32)
        cnf[i] = rng.random((Hg, Wg)).astype(np.float32)
        dep[i] = rng.random((Hg, Wg)).astype(np.float32)
        intrinsics[i] = np.array([[100.0, 0, Wg / 2],
                                  [0, 100.0, Hg / 2], [0, 0, 1]], np.float32)
    cam2w = np.stack([np.eye(4, dtype=np.float32) for _ in range(2)])
    ga = {"pts3d": pts, "confs": cnf, "depths": dep, "cam2w": cam2w,
          "intrinsics": intrinsics, "focals": np.full(2, 100.0, np.float32)}

    Z = ga_to_z(ga)
    N, H, W, _ = Z["world_points"].shape
    assert (N, H, W) == (2, 24, 32)      # 최소 공통 grid
    assert Z["conf"].shape == (2, 24, 32)

    # 뷰 0 은 원본과 동일 grid → fx 무변, cx=Wg/2.
    assert abs(Z["intr"][0][0, 0] - 100.0) < 1e-3
    assert abs(Z["intr"][0][0, 2] - 16.0) < 1e-3
    # 뷰 1 은 64→32 (sx=0.5) 로 다운샘플 → fx 스케일 100×0.5=50, cx 32*0.5=16.
    assert abs(Z["intr"][1][0, 0] - 50.0) < 1e-3
    assert abs(Z["intr"][1][0, 2] - 16.0) < 1e-3
    assert abs(Z["intr"][1][1, 1] - 50.0) < 1e-3
