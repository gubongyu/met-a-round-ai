"""MASt3R 순수 매칭 함수 단위 테스트 (GPU/torch 불필요).

`~/cv-to-3d-reconstruction/tests/unit/test_mastr_transfer.py` 5 케이스 이식
(proc_size×2, transfer_point×2, dedup) + run_verify / prune_dets 규칙 케이스.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from models.mastr_recon.matching import (
    dedup_points,
    proc_size,
    prune_dets,
    run_verify,
    transfer_point,
)

# ─────────────────────── proc_size ───────────────────────

def test_proc_size_divisible_by_16_and_long_side_512():
    w, h = proc_size(1280, 960)
    assert w % 16 == 0 and h % 16 == 0
    assert max(w, h) == 512


def test_proc_size_portrait():
    w, h = proc_size(960, 1280)
    assert max(w, h) == 512 and h == 512


# ─────────────────────── transfer_point ───────────────────────

def test_transfer_point_median():
    # 소스 매칭점 4개가 pt 주변, 목적지는 (100,200) 주변
    m_src = np.array([[10, 10], [12, 10], [10, 12], [12, 12], [400, 400]], float)
    m_dst = np.array([[100, 200], [102, 200], [100, 202], [102, 202], [999, 999]], float)
    pt, n = transfer_point((11, 11), m_src, m_dst, r=8.0, min_matches=4)
    assert n == 4
    assert abs(pt[0] - 101) <= 1.5 and abs(pt[1] - 201) <= 1.5


def test_transfer_point_insufficient_matches_returns_none():
    m_src = np.array([[10, 10]], float)
    m_dst = np.array([[100, 200]], float)
    pt, n = transfer_point((11, 11), m_src, m_dst, r=8.0, min_matches=4)
    assert pt is None and n < 4


# ─────────────────────── dedup_points ───────────────────────

def test_dedup_points_merges_within_radius():
    pts = [(10.0, 10.0), (14.0, 10.0), (200.0, 200.0)]
    out = dedup_points(pts, r=16.0)
    assert len(out) == 2


# ─────────────────────── run_verify ───────────────────────

def _identity_matches(n_pts=6):
    """두 뷰가 동일 좌표를 가리키는 항등 매칭 (dense grid). grid_px 작게."""
    xs = np.linspace(10, 200, n_pts)
    m = np.stack([xs, xs], axis=1).astype(np.float32)
    return m.copy(), m.copy()


def test_run_verify_mutual_agreement_sets_verified_both():
    # 두 뷰가 같은 코너 (50,50)-ish 을 검출, 항등 매칭으로 상호 대응 → 둘 다 verified
    m0, m1 = _identity_matches()
    matches = {(0, 1): (m0, m1, 1.0)}  # grid_px 1 → r=max(12, 2*1)=12
    view_dets = [
        [{"pt": (50.0, 50.0), "type": "wall-ceiling"}],
        [{"pt": (50.0, 50.0), "type": "wall-ceiling"}],
    ]
    # 매칭점을 코너 근처에 심어 transfer_point 가 최소매칭 충족하도록
    near = np.array([[48, 48], [50, 50], [52, 52], [49, 51], [51, 49],
                     [50, 48], [48, 50], [52, 50]], np.float32)
    matches = {(0, 1): (near, near.copy(), 1.0)}
    out = run_verify(view_dets, matches, r_mult=2.0, min_matches=4, agree_tol=32.0)
    assert out[0][0]["verified"] is True
    assert out[1][0]["verified"] is True


def test_run_verify_transfer_impossible_is_neutral():
    # 매칭점이 코너에서 멀어 transfer 불가 → 중립 (verified False, n_refute 0)
    far = np.array([[500, 500], [510, 510]], np.float32)
    matches = {(0, 1): (far, far.copy(), 1.0)}
    view_dets = [
        [{"pt": (50.0, 50.0), "type": "wall-ceiling"}],
        [{"pt": (50.0, 50.0), "type": "wall-ceiling"}],
    ]
    out = run_verify(view_dets, matches, r_mult=2.0, min_matches=4, agree_tol=32.0)
    assert out[0][0]["verified"] is False
    assert out[0][0]["n_refute"] == 0  # 증거 결손은 부정이 아니다


# ─────────────────────── prune_dets ───────────────────────

def test_prune_dets_keeps_verified_and_low_refute_strips_flags():
    view_dets = [[
        {"pt": (10, 10), "type": "wall-ceiling", "verified": True, "n_refute": 5},
        {"pt": (20, 20), "type": "wall-floor", "verified": False, "n_refute": 1},
        {"pt": (30, 30), "type": "wall-floor", "verified": False, "n_refute": 2},
    ]]
    out = prune_dets(view_dets)
    kept = out[0]
    # verified(설령 n_refute 높아도) + n_refute<2 미검증 유지, n_refute>=2 미검증 제거
    assert len(kept) == 2
    pts = {d["pt"] for d in kept}
    assert (10, 10) in pts and (20, 20) in pts and (30, 30) not in pts
    # 플래그 제거 확인
    for d in kept:
        assert "verified" not in d and "n_refute" not in d
