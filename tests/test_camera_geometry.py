import numpy as np
import pytest

from app.domain.services.camera_geometry import (
    pixel_ray,
    project_point,
    ray_plane,
    ray_ray_closest,
    triangulate_rays,
    unproject_depth,
)

# 카메라: (2,-5,1.25)에서 world +y 방향 응시, z-up world
_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_C = np.array([2.0, -5.0, 1.25])
EXTR = np.hstack([_R, (-_R @ _C).reshape(3, 1)])
INTR = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])


def test_project_unproject_roundtrip():
    X = np.array([1.0, 2.0, 0.5])
    u, v, z = project_point(INTR, EXTR, X)
    assert z > 0
    X_back = unproject_depth(INTR, EXTR, u, v, z)
    np.testing.assert_allclose(X_back, X, atol=1e-9)


def test_project_behind_camera_returns_none():
    assert project_point(INTR, EXTR, np.array([2.0, -10.0, 1.25])) is None


def test_pixel_ray_passes_through_point():
    X = np.array([3.0, 1.0, 2.0])
    u, v, _ = project_point(INTR, EXTR, X)
    origin, direction = pixel_ray(INTR, EXTR, u, v)
    np.testing.assert_allclose(origin, _C, atol=1e-9)
    t = np.dot(X - origin, direction)
    np.testing.assert_allclose(origin + t * direction, X, atol=1e-9)


def test_ray_plane_intersection():
    # 바닥 z=0: n=[0,0,1], d=0
    X = ray_plane(np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, -1.0]),
                  np.array([0.0, 0.0, 1.0]), 0.0)
    np.testing.assert_allclose(X, [0.0, 0.0, 0.0], atol=1e-12)


def test_ray_plane_parallel_or_backward_returns_none():
    n, d = np.array([0.0, 0.0, 1.0]), 0.0
    assert ray_plane(np.array([0, 0, 2.0]), np.array([1.0, 0, 0]), n, d) is None  # 평행
    assert ray_plane(np.array([0, 0, 2.0]), np.array([0, 0, 1.0]), n, d) is None  # 후방


def test_ray_ray_closest_intersecting():
    # (1, 1, 0) 에서 교차하는 두 ray
    o1, d1 = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    r = ray_ray_closest(o1, d1, o2, d2)
    assert r is not None
    t1, t2, dist = r
    assert t1 == pytest.approx(1.0) and t2 == pytest.approx(1.0)
    assert dist == pytest.approx(0.0, abs=1e-12)


def test_ray_ray_closest_skew_distance():
    # z 로 0.5 벌어진 skew 쌍 → dist 0.5
    o1, d1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([0.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.0])
    t1, t2, dist = ray_ray_closest(o1, d1, o2, d2)
    assert dist == pytest.approx(0.5)


def test_ray_ray_closest_behind_camera_has_negative_t():
    # 교점이 두 원점 뒤 → t1, t2 < 0 (B1 오병합 게이트의 근거)
    o1, d1 = np.array([2.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    o2, d2 = np.array([-2.0, 0.0, 0.0]), np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)
    t1, t2, _ = ray_ray_closest(o1, d1, o2, d2)
    assert t1 < 0 and t2 < 0


def test_ray_ray_closest_parallel_returns_none():
    d = np.array([1.0, 0.0, 0.0])
    assert ray_ray_closest(np.zeros(3), d, np.array([0.0, 1.0, 0.0]), d) is None


def test_triangulate_rays_recovers_intersection():
    X = np.array([1.0, 2.0, 3.0])
    origins = [np.array([0.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])]
    dirs = [(X - o) / np.linalg.norm(X - o) for o in origins]
    got = triangulate_rays(origins, dirs)
    np.testing.assert_allclose(got, X, atol=1e-9)


def test_triangulate_rays_least_squares_midpoint():
    # 평행하지 않은 skew 쌍 → 최근접 구간의 중점
    o1, d1 = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    o2, d2 = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    got = triangulate_rays([o1, o2], [d1, d2])
    np.testing.assert_allclose(got, [0.0, 0.0, 0.5], atol=1e-9)


def test_triangulate_rays_degenerate_returns_none():
    d = np.array([1.0, 0.0, 0.0])
    assert triangulate_rays([np.zeros(3), np.array([0.0, 1.0, 0.0])], [d, d]) is None
