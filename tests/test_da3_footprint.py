"""da3_footprint 순수 기하 단위 테스트 (GPU/DA3/모델 다운로드 불필요).

합성 데이터로 (a) 법선-투표 Hough 벽 복원, (b) span-aware 병합, (c) 폐곡 조립,
(d) contract dict 모양(스텁 reconstruct 출력), (e) TC 코너 MIX 조합/추가를 검증한다.
"""
import os
import sys
from uuid import UUID

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.da3_footprint import corner_mix as CM
from models.da3_footprint import metric_anchor as MA
from models.da3_footprint.closure import close_footprint
from models.da3_footprint.merge import merge_span
from models.da3_footprint.walls import normal_hough


def _seg(ax, ay, bx, by):
    return (np.array([ax, ay], float), np.array([bx, by], float))


# ── (a) 법선-투표 Hough 가 알려진 2벽을 복원 ──────────────────────────────
def _wall_points(a, b, offset_normal, num=1500, noise=0.002, seed=0):
    """선분 a→b 위(약간의 노이즈) 점 + 바깥 법선(offset_normal 방향)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t = rng.uniform(0, 1, num)[:, None]
    pts = a + (b - a) * t + rng.normal(0, noise, (num, 2))
    nrm = np.asarray(offset_normal, float)
    nrm = nrm / np.linalg.norm(nrm)
    th = np.full(num, np.arctan2(nrm[1], nrm[0]))
    th += rng.normal(0, np.deg2rad(2), num)
    return pts, th


def test_normal_hough_recovers_two_walls():
    diag = 10.0
    # 벽1: y=0 을 따라 x∈[0,5], 법선 +y
    p1, t1 = _wall_points([0, 0], [5, 0], [0, 1], seed=1)
    # 벽2: x=5 를 따라 y∈[0,5], 법선 +x
    p2, t2 = _wall_points([5, 0], [5, 5], [1, 0], seed=2)
    P = np.vstack([p1, p2])
    TH = np.concatenate([t1, t2])
    segs, used = normal_hough(P, TH, diag)
    assert len(segs) >= 2  # 두 벽 이상 검출
    # 검출 방향 집합에 수평(≈0°)과 수직(≈90°)이 모두 있어야 함
    dirs = []
    for a, b in segs:
        ang = np.degrees(np.arctan2(*(b - a)[::-1])) % 180
        dirs.append(ang)
    dirs = np.array(dirs)
    assert np.any(np.minimum(dirs, 180 - dirs) < 15)      # 수평 벽 존재
    assert np.any(np.abs(dirs - 90) < 15)                  # 수직 벽 존재
    assert used.mean() > 0.5                                # 대부분 점 사용


# ── (b) span-aware 병합: 겹치는 중복은 합치고 떨어진 동일방향 벽은 분리 ──
def test_merge_keeps_separated_collinear_apart_but_merges_overlaps():
    diag = 10.0

    # 겹치는 중복 두 개 (y=0, x 구간 겹침) → 1개로 병합
    dup = [_seg(0, 0.0, 3, 0.0), _seg(1, 0.05, 4, 0.05)]
    m = merge_span(dup, diag)
    assert len(m) == 1
    # 같은 방향(y=0)이지만 멀리 떨어진 두 벽 (gap > 5%diag=0.5) → 분리 유지
    far = [_seg(0, 0.0, 2, 0.0), _seg(6, 0.0, 8, 0.0)]
    m2 = merge_span(far, diag)
    assert len(m2) == 2


# ── (c) 폐곡 조립: 4벽 → 4코너 폴리곤, 교차 없음 ─────────────────────────
def _polygon_self_intersects(poly):
    """정점 순회 폴리곤의 인접 아닌 변끼리 교차하면 True."""
    def seg_int(p1, p2, p3, p4):
        d1 = p2 - p1
        d2 = p4 - p3
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            return False
        s = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
        u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / den
        return 0.01 < s < 0.99 and 0.01 < u < 0.99

    n = len(poly)
    E = [(np.asarray(poly[i]), np.asarray(poly[(i + 1) % n])) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            if seg_int(*E[i], *E[j]):
                return True
    return False


def _all_edges_axis_aligned(poly, yaw, tol_deg=10.0):
    """poly 의 모든 변이 yaw 프레임에서 수평/수직인지 (대각 없음 검사)."""
    from models.da3_footprint.geometry import rot2

    Rm = rot2(-yaw)
    Q = np.array([np.asarray(p, float) @ Rm.T for p in poly])
    n = len(Q)
    for i in range(n):
        d = Q[(i + 1) % n] - Q[i]
        if np.linalg.norm(d) < 1e-6:
            continue
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180.0
        near = min(ang, abs(ang - 90.0), abs(ang - 180.0))
        if near > tol_deg:
            return False
    return True


def test_closure_rectilinear_quad_no_diagonal():
    """정사각형 방: occupancy 조립이 대각 없는 직교 폴리곤을 낸다."""
    diag = 10.0
    yaw = 0.0

    # 정사각형 4벽 (모서리 살짝 못 미치게)
    walls = [
        _seg(0.1, 0.0, 4.9, 0.0),   # bottom  (H, y=0)
        _seg(5.0, 0.1, 5.0, 4.9),   # right   (V, x=5)
        _seg(4.9, 5.0, 0.1, 5.0),   # top     (H, y=5)
        _seg(0.0, 4.9, 0.0, 0.1),   # left    (V, x=0)
    ]
    rng = np.random.default_rng(0)
    # 내부벽 판정용 벽 점군 (둘레)
    A = []
    for a, b in walls:
        t = rng.uniform(0, 1, 400)[:, None]
        A.append(a + (b - a) * t)
    A = np.vstack(A)
    # occupancy: 바닥/천장 채운 점 (사각형 내부 격자)
    gx, gy = np.meshgrid(np.linspace(0.1, 4.9, 60), np.linspace(0.1, 4.9, 60))
    occ = np.stack([gx.ravel(), gy.ravel()], 1)

    out = close_footprint(walls, A, diag, yaw, occ_pts=occ)
    poly = out["polygon"]
    assert len(poly) >= 4                       # 사각형 최소 4 정점
    assert out["interior"] == []                # 새 계약: 빈 리스트
    assert out["corners"] == []
    assert out["gap_edges"] == []
    assert not _polygon_self_intersects(poly)   # 교차 없음
    assert _all_edges_axis_aligned(poly, yaw)   # 대각 없음 (모든 변 축정렬)


def test_closure_concave_notch_no_diagonal():
    """L 자(concave notch) 방: contour 조립이 대각현 없이 오목 코너를 낸다."""
    diag = 12.0
    yaw = 0.0
    # L 모양 occupancy: [0,6]x[0,6] 에서 [3,6]x[3,6] 사분면 제거
    gx, gy = np.meshgrid(np.linspace(0, 6, 80), np.linspace(0, 6, 80))
    P = np.stack([gx.ravel(), gy.ravel()], 1)
    keep = ~((P[:, 0] > 3.0) & (P[:, 1] > 3.0))
    occ = P[keep]
    # L 둘레를 대략 덮는 벽선 (offset 스냅 타깃 제공)
    walls = [
        _seg(0.0, 0.0, 6.0, 0.0),   # y=0
        _seg(6.0, 0.0, 6.0, 3.0),   # x=6
        _seg(6.0, 3.0, 3.0, 3.0),   # y=3 (notch)
        _seg(3.0, 3.0, 3.0, 6.0),   # x=3 (notch)
        _seg(3.0, 6.0, 0.0, 6.0),   # y=6
        _seg(0.0, 6.0, 0.0, 0.0),   # x=0
    ]
    A = occ.copy()
    out = close_footprint(walls, A, diag, yaw, occ_pts=occ)
    poly = out["polygon"]
    assert len(poly) >= 6                        # L 자는 6 코너
    assert not _polygon_self_intersects(poly)
    assert _all_edges_axis_aligned(poly, yaw)    # notch 에도 대각현 없음


# ── (d) contract 모양: 스텁 reconstruct 출력의 키/타입 검증 ───────────────
def test_build_output_contract_shape():
    from models.da3_footprint.model import Da3FootprintModel

    m = Da3FootprintModel()
    up = np.array([0.0, 0.0, 1.0])
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    poly = [np.array([0.0, 0.0]), np.array([4.0, 0.0]),
            np.array([4.0, 4.0]), np.array([0.0, 4.0])]
    # 위를 내려다보는 단순 카메라 1대 (world 위 5m 에서 −z 바라봄이 아니라 정면)
    extr = np.array([[[1, 0, 0, -2.0], [0, 0, -1, 2.0], [0, 1, 0, 6.0]]], float)
    intr = np.array([[[200.0, 0, 100.0], [0, 200.0, 80.0], [0, 0, 1.0]]], float)
    images = [np.zeros((160, 200, 3), np.uint8)]
    out = m._build_output(poly, hf=0.0, hc=2.5, up=up, e1=e1, e2=e2,
                          extr=extr, intr=intr, proc_hw=(160, 200), images=images)

    assert set(out) == {"vertices", "edges", "views", "meta"}
    # 정점 = 폴리곤 × 2 (BC + TC)
    assert len(out["vertices"]) == 8
    for v in out["vertices"]:
        assert set(v) >= {"id", "x", "y", "z"}
        UUID(v["id"])  # id 는 UUID 파싱 가능해야 함 (facade 계약)
    ids = {v["id"] for v in out["vertices"]}
    # edges = 바닥 ring(4) + 천장 ring(4) + 수직(4) = 12
    assert len(out["edges"]) == 12
    for e in out["edges"]:
        assert e["start"] in ids and e["end"] in ids
    # views: 원본 픽셀, vertex_id 참조
    for pv in out["views"]:
        assert set(pv) == {"image_index", "vertex_id", "x", "y"}
        assert pv["vertex_id"] in ids
    # meta 평면: n·X + d = 0. 바닥 정점(z=hf=0)이 floor_plane 을 만족
    meta = out["meta"]
    n = np.array(meta["floor_plane"]["n"])
    d = meta["floor_plane"]["d"]
    assert np.allclose(meta["v_up"], [0.0, 1.0, 0.0])  # 정준 프레임 (Three.js +Y)
    bc = out["vertices"][0]
    X = np.array([bc["x"], bc["y"], bc["z"]])
    assert abs(n @ X + d) < 1e-6


# ── (e) TC 코너 MIX ───────────────────────────────────────────────────────
def test_fuse3_dedups_close_points():
    pts = np.array([[0.0, 0, 0], [0.01, 0, 0], [5.0, 5, 5]])
    out = CM.fuse3(pts, tol=0.1)
    assert len(out) == 2
    assert CM.fuse3(np.zeros((0, 3)), 0.1).shape == (0, 3)


def test_new_tc_corners_keeps_only_off_footprint():
    footprint = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    cand = np.array([[0.01, 0, 0],   # footprint[0] 근처 → 흡수(추가 안 됨)
                     [5.0, 5, 5]])    # 멀리 → 새 코너
    extra = CM.new_tc_corners(footprint, cand, diag=10.0, tol_frac=0.05)  # tol=0.5
    assert len(extra) == 1
    assert np.allclose(extra[0], [5, 5, 5])
    # 후보 없으면 빈 배열
    assert CM.new_tc_corners(footprint, np.zeros((0, 3)), diag=10.0).shape == (0, 3)


def test_ring_plane_count_three_way_vs_flat():
    H = W = 41
    normals = np.zeros((H, W, 3))
    local = np.ones((H, W), int)  # 전부 wall(비-VOID)
    cx, cy = 20, 20
    dirs = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    for y in range(H):
        for x in range(W):
            ang = np.arctan2(y - cy, x - cx)
            s = int(((ang + np.pi) / (2 * np.pi)) * 3) % 3
            normals[y, x] = dirs[s]
    assert CM.ring_plane_count(cx, cy, normals, local, r=10) == 3  # 3면 코너
    flat = np.zeros((H, W, 3)); flat[..., 2] = 1.0
    assert CM.ring_plane_count(cx, cy, flat, local, r=10) == 1     # 면 내부


def test_ceiling_kinks_finds_v_apex():
    from models.vggt_recon.seg import L_CEIL, L_WALL
    H, W = 30, 60
    local = np.full((H, W), L_WALL, int)
    for x in range(W):
        b = int(20 - abs(x - 30) * 0.5)  # V 형 천장 하단 경계(정점 x=30)
        local[: b + 1, x] = L_CEIL
    kinks = CM.ceiling_kinks(local)
    assert len(kinks) >= 1
    assert min(abs(kx - 30) for kx, ky in kinks) <= 6  # 정점 근처


def test_hawp_ceiling_candidates_lifts_boundary_junction():
    from models.vggt_recon.seg import L_CEIL, L_WALL
    H = W = 20
    seg = np.full((H, W), L_WALL, int)
    seg[:10] = L_CEIL  # 상단 천장 / 하단 벽 → 중간에 wall-ceiling 경계
    world = np.zeros((H, W, 3), np.float32)
    world[..., 0] = np.arange(W)[None, :]  # 유한한 world 좌표
    world[..., 1] = np.arange(H)[:, None]
    juncs = np.array([[20.0, 20.0]])  # 원본 40×40 의 중앙 → grid (10,10) = 경계
    jscore = np.array([0.9])
    cand = CM.hawp_ceiling_candidates(juncs, jscore, seg, world, orig_hw=(40, 40))
    assert len(cand) == 1
    assert np.allclose(cand[0], world[10, 10])
    # 저점수 junction 은 배제
    assert len(CM.hawp_ceiling_candidates(juncs, np.array([0.1]), seg, world, (40, 40))) == 0


def test_build_output_appends_mix_tc_without_new_edges():
    from models.da3_footprint.model import Da3FootprintModel

    m = Da3FootprintModel()
    up = np.array([0.0, 0.0, 1.0]); e1 = np.array([1.0, 0.0, 0.0]); e2 = np.array([0.0, 1.0, 0.0])
    poly = [np.array([0.0, 0.0]), np.array([4.0, 0.0]),
            np.array([4.0, 4.0]), np.array([0.0, 4.0])]
    extr = np.array([[[1, 0, 0, -2.0], [0, 0, -1, 2.0], [0, 1, 0, 6.0]]], float)
    intr = np.array([[[200.0, 0, 100.0], [0, 200.0, 80.0], [0, 0, 1.0]]], float)
    images = [np.zeros((160, 200, 3), np.uint8)]
    extra_tc = np.array([[2.0, 2.0, 2.5]])  # footprint 밖 MIX 코너 1개
    out = m._build_output(poly, hf=0.0, hc=2.5, up=up, e1=e1, e2=e2, extr=extr, intr=intr,
                          proc_hw=(160, 200), images=images, extra_tc=extra_tc)
    # 정점 = 8(footprint BC+TC) + 1(MIX) = 9
    assert len(out["vertices"]) == 9
    mix = [v for v in out["vertices"] if v.get("source") == "corner_mix"]
    assert len(mix) == 1 and mix[0]["kind"] == "tc"
    # edge 는 footprint 12개 그대로 (MIX 는 독립 정점, 링 안 깨짐)
    assert len(out["edges"]) == 12
    ids = {v["id"] for v in out["vertices"]}
    for e in out["edges"]:
        assert e["start"] in ids and e["end"] in ids
    assert mix[0]["id"] not in {e["start"] for e in out["edges"]} | {e["end"] for e in out["edges"]}
    # backward-compat: extra_tc 없으면 8정점
    out0 = m._build_output(poly, 0.0, 2.5, up, e1, e2, extr, intr, (160, 200), images)
    assert len(out0["vertices"]) == 8


# ── (f) metric 앵커 ────────────────────────────────────────────────────────
def test_view_scale_ratio_and_median():
    from models.vggt_recon.seg import L_WALL
    H = W = 40
    da3 = np.full((H, W), 1.0, np.float32)
    metric = np.full((H, W), 2.5, np.float32)  # metric/da3 = 2.5
    seg = np.full((H, W), L_WALL, int)
    assert abs(MA.view_scale_ratio(da3, metric, seg) - 2.5) < 1e-6
    # 유효 픽셀 부족 → None (min_pts 초과 요구)
    seg_empty = np.zeros((H, W), int)  # VOID
    assert MA.view_scale_ratio(da3, metric, seg_empty) is None
    # median_scale 는 None 을 건너뜀
    assert abs(MA.median_scale([2.0, None, 3.0]) - 2.5) < 1e-6
    assert MA.median_scale([None]) == 1.0  # 유효 뷰 없음 → 미적용


def test_build_output_metric_scale_applied():
    from models.da3_footprint.model import Da3FootprintModel

    m = Da3FootprintModel()
    up = np.array([0.0, 0.0, 1.0]); e1 = np.array([1.0, 0.0, 0.0]); e2 = np.array([0.0, 1.0, 0.0])
    poly = [np.array([0.0, 0.0]), np.array([4.0, 0.0]),
            np.array([4.0, 4.0]), np.array([0.0, 4.0])]
    extr = np.array([[[1, 0, 0, -2.0], [0, 0, -1, 2.0], [0, 1, 0, 6.0]]], float)
    intr = np.array([[[200.0, 0, 100.0], [0, 200.0, 80.0], [0, 0, 1.0]]], float)
    images = [np.zeros((160, 200, 3), np.uint8)]
    rel = m._build_output(poly, 0.0, 2.5, up, e1, e2, extr, intr, (160, 200), images)
    met = m._build_output(poly, 0.0, 2.5, up, e1, e2, extr, intr, (160, 200), images, scale=3.0)
    # 좌표 = 상대 × 3
    for vr, vm in zip(rel["vertices"], met["vertices"]):
        assert abs(vm["x"] - vr["x"] * 3.0) < 1e-6
        assert abs(vm["z"] - vr["z"] * 3.0) < 1e-6
    # 평면 offset 도 스케일, 방향(n)·meta 플래그
    assert abs(met["meta"]["ceil_plane"]["d"] - rel["meta"]["ceil_plane"]["d"] * 3.0) < 1e-6
    assert met["meta"]["metric_scale"] == 3.0 and met["meta"]["metric"] is True
    assert "metric_note" in met["meta"]
    # views(픽셀 재투영)는 스케일 불변 — 투영은 상대 프레임으로 수행
    assert len(met["views"]) == len(rel["views"])
    for pv_m, pv_r in zip(met["views"], rel["views"]):
        assert abs(pv_m["x"] - pv_r["x"]) < 1e-6 and abs(pv_m["y"] - pv_r["y"]) < 1e-6
    # 기본(scale=1.0) 은 metric=False
    assert rel["meta"]["metric"] is False and rel["meta"]["metric_scale"] == 1.0


def test_build_output_metric_meta_cameras_match_vertices():
    """metric 정점을 meta 카메라로 재투영하면 views 픽셀과 같아야 한다.

    extrinsic t 가 상대 단위로 남으면 Phase 2 lift(깊이 보존 역투영)가 정점을
    ray 따라 밀어 직육면체가 사다리꼴로 찌그러진다(DA3_METRIC=true 회귀).
    """
    from app.domain.services.camera_geometry import project_point
    from models.da3_footprint.model import Da3FootprintModel

    m = Da3FootprintModel()
    up = np.array([0.0, 0.0, 1.0]); e1 = np.array([1.0, 0.0, 0.0]); e2 = np.array([0.0, 1.0, 0.0])
    poly = [np.array([0.0, 0.0]), np.array([4.0, 0.0]),
            np.array([4.0, 4.0]), np.array([0.0, 4.0])]
    extr = np.array([[[1, 0, 0, -2.0], [0, 0, -1, 2.0], [0, 1, 0, 6.0]]], float)
    intr = np.array([[[200.0, 0, 100.0], [0, 200.0, 80.0], [0, 0, 1.0]]], float)
    images = [np.zeros((160, 200, 3), np.uint8)]
    out = m._build_output(poly, 0.0, 2.5, up, e1, e2, extr, intr, (160, 200), images, scale=3.0)

    mv = out["meta"]["views"][0]
    K, E = np.array(mv["intrinsic"]), np.array(mv["extrinsic"])
    pos = {v["id"]: np.array([v["x"], v["y"], v["z"]]) for v in out["vertices"]}
    assert out["views"]
    for pv in out["views"]:
        p = project_point(K, E, pos[pv["vertex_id"]])
        assert p is not None
        assert abs(p[0] - pv["x"]) < 1e-6 and abs(p[1] - pv["y"]) < 1e-6


def test_build_output_canonical_y_up_frame():
    """출력 = Three.js 기본 프레임: 위=+Y, 바닥 y=0, 벽=X/Z 축 정렬, 바닥 중심 원점.

    DA3 world(첫 카메라 기준)는 v_up 이 −Y 근처로 기울고 벽이 임의 yaw 로 돌아가 있다 —
    기울어진 up·yaw 를 넣어도 정준 프레임으로 나와야 하고, meta 카메라 재투영은 views 와 일치.
    """
    from app.domain.services.camera_geometry import project_point
    from models.da3_footprint.model import Da3FootprintModel

    m = Da3FootprintModel()
    # 실측과 비슷한 기울어진 up(−Y 에서 ~4°) + yaw 37° 돌아간 수평축
    up = np.array([0.0, -0.997, -0.075]); up /= np.linalg.norm(up)
    a = np.cross(up, [0.0, 0.0, 1.0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    yaw = np.deg2rad(37.0)
    e1 = np.cos(yaw) * a + np.sin(yaw) * b
    e2 = np.cross(up, e1)
    poly = [np.array([0.0, 0.0]), np.array([4.0, 0.0]),
            np.array([4.0, 3.0]), np.array([0.0, 3.0])]
    hf, hc = -1.5, 0.9
    # 방 안(바닥 위 1m, footprint 중앙)에서 첫 벽을 바라보는 카메라
    C = 2.0 * e1 + 1.5 * e2 + (hf + 1.0) * up
    fwd = -e2
    Rc = np.stack([np.cross(-up, fwd), -up, fwd])  # x=오른쪽, y=아래, z=앞
    extr = np.concatenate([Rc, (-Rc @ C)[:, None]], 1)[None]
    intr = np.array([[[60.0, 0, 100.0], [0, 60.0, 80.0], [0, 0, 1.0]]], float)  # 광각
    images = [np.zeros((160, 200, 3), np.uint8)]
    out = m._build_output(poly, hf, hc, up, e1, e2, extr, intr, (160, 200), images, scale=2.0)

    P = {v["id"]: np.array([v["x"], v["y"], v["z"]]) for v in out["vertices"]}
    bc = [P[v["id"]] for v in out["vertices"] if v["kind"] == "bc"]
    tc = [P[v["id"]] for v in out["vertices"] if v["kind"] == "tc"]
    # 바닥 y=0, 천장 y=(hc−hf)·scale
    assert np.allclose([p[1] for p in bc], 0.0, atol=1e-6)
    assert np.allclose([p[1] for p in tc], (hc - hf) * 2.0, atol=1e-6)
    # 바닥 중심이 원점 (x,z)
    assert np.allclose(np.mean(bc, 0)[[0, 2]], 0.0, atol=1e-6)
    # 모든 엣지가 X/Y/Z 축 중 하나와 평행
    for e in out["edges"]:
        d = P[e["end"]] - P[e["start"]]
        d /= np.linalg.norm(d)
        assert np.max(np.abs(d)) > 1 - 1e-6
    # 크기 보존 (4×3 × scale 2)
    xs, zs = sorted({round(p[0], 6) for p in bc}), sorted({round(p[2], 6) for p in bc})
    assert sorted([xs[-1] - xs[0], zs[-1] - zs[0]]) == pytest.approx([6.0, 8.0])
    # meta 정준화
    meta = out["meta"]
    assert np.allclose(meta["v_up"], [0.0, 1.0, 0.0])
    assert np.allclose(meta["floor_plane"]["n"], [0.0, 1.0, 0.0])
    assert abs(meta["floor_plane"]["d"]) < 1e-6
    assert abs(meta["ceil_plane"]["d"] + (hc - hf) * 2.0) < 1e-6
    # 회전부는 직교, 재투영 = views
    mv = meta["views"][0]
    K, E = np.array(mv["intrinsic"]), np.array(mv["extrinsic"])
    assert np.allclose(E[:, :3] @ E[:, :3].T, np.eye(3), atol=1e-9)
    assert np.linalg.det(E[:, :3]) == pytest.approx(1.0)
    assert out["views"]
    for pv in out["views"]:
        p = project_point(K, E, P[pv["vertex_id"]])
        assert p is not None
        assert abs(p[0] - pv["x"]) < 1e-6 and abs(p[1] - pv["y"]) < 1e-6
