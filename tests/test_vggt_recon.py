"""vggt_recon 순수 기하 단위 테스트 (GPU/VGGT 불필요).

합성 axis-aligned 박스 방으로 평면 적합 + 벽쌍 교선 ∩ {천장,바닥} 코너를 검증한다.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.vggt_recon.corners import plane_intersection_corners
from models.vggt_recon.planes import (
    fit_plane_ransac,
    line_plane,
    plane_line,
)


def test_fit_plane_ransac_recovers_z0_plane():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 4, size=(500, 2))
    pts = np.c_[xy, np.zeros(len(xy))]  # z=0 평면
    n, d, ninl, _ = fit_plane_ransac(pts, thresh=0.01)
    # 법선은 ±z
    assert abs(abs(n[2]) - 1.0) < 1e-3
    assert abs(d) < 1e-3
    assert ninl >= 480


def test_plane_line_and_line_plane():
    # x=0 평면 ∩ y=0 평면 = z축 직선
    p1 = {"n": np.array([1.0, 0, 0]), "d": 0.0}
    p2 = {"n": np.array([0, 1.0, 0]), "d": 0.0}
    p0, direction = plane_line(p1, p2)
    assert abs(abs(direction[2]) - 1.0) < 1e-9  # 수직
    # 그 직선 ∩ (z=2.5 평면) = (0,0,2.5)
    X = line_plane(p0, direction, np.array([0, 0, 1.0]), -2.5)
    assert np.allclose(X, [0, 0, 2.5], atol=1e-6)


def _wall(n, d, pts):
    return {"n": np.asarray(n, float), "d": float(d), "pts": np.asarray(pts, float)}


def _grid_plane(fixed_axis, fixed_val, a_range, b_range, num=20):
    """fixed_axis(0/1/2)=fixed_val 인 평면 위 점격자."""
    a = np.linspace(*a_range, num)
    b = np.linspace(*b_range, num)
    A, B = np.meshgrid(a, b)
    pts = np.zeros((A.size, 3))
    axes = [i for i in range(3) if i != fixed_axis]
    pts[:, axes[0]] = A.ravel()
    pts[:, axes[1]] = B.ravel()
    pts[:, fixed_axis] = fixed_val
    return pts


def test_box_room_plane_intersection_corners():
    # 박스: x∈[0,4], y∈[0,3], z∈[0,2.5], v_up=+z
    v_up = np.array([0, 0, 1.0])
    floor_pts = _grid_plane(2, 0.0, (0, 4), (0, 3))
    ceil_pts = _grid_plane(2, 2.5, (0, 4), (0, 3))
    floor = {"n": np.array([0, 0, 1.0]), "d": 0.0, "pts": floor_pts}
    ceil = {"n": np.array([0, 0, 1.0]), "d": -2.5, "pts": ceil_pts}
    walls = [
        _wall([1, 0, 0], 0.0, _grid_plane(0, 0.0, (0, 3), (0, 2.5))),   # x=0
        _wall([1, 0, 0], -4.0, _grid_plane(0, 4.0, (0, 3), (0, 2.5))),  # x=4
        _wall([0, 1, 0], 0.0, _grid_plane(1, 0.0, (0, 4), (0, 2.5))),   # y=0
        _wall([0, 1, 0], -3.0, _grid_plane(1, 3.0, (0, 4), (0, 2.5))),  # y=3
    ]
    scene_diag = float(
        np.linalg.norm(np.percentile(floor_pts, 95, 0) - np.percentile(floor_pts, 5, 0))
    )
    out = plane_intersection_corners(walls, floor, ceil, v_up, scene_diag)

    # 평행벽쌍(x=0∥x=4, y=0∥y=3)은 교선 없음 → 인접벽쌍 4개만 코너
    assert len(out["tc"]) == 4
    assert len(out["bc"]) == 4
    tc_xy = sorted([(round(c["X"][0], 2), round(c["X"][1], 2)) for c in out["tc"]])
    assert tc_xy == [(0.0, 0.0), (0.0, 3.0), (4.0, 0.0), (4.0, 3.0)]
    # TC 는 z=2.5, BC 는 z=0
    assert all(abs(c["X"][2] - 2.5) < 1e-6 for c in out["tc"])
    assert all(abs(c["X"][2] - 0.0) < 1e-6 for c in out["bc"])


def test_empty_walls_no_corners():
    v_up = np.array([0, 0, 1.0])
    floor = {"n": np.array([0, 0, 1.0]), "d": 0.0, "pts": _grid_plane(2, 0.0, (0, 4), (0, 3))}
    out = plane_intersection_corners([], floor, None, v_up, 5.0)
    assert out["tc"] == [] and out["bc"] == []
