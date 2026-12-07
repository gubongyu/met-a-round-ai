import numpy as np
import pytest

from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.single_view_final.fusion import fuse_tc, fuse_type, ring_check
from models.single_view_final.gravity import (
    fit_floor_disparity_plane,
    gravity_dir2d,
    gravity_drop_bc,
)


def _synthetic_scene(h=240, w=320, floor_y=180):
    """위=천장, 가운데=벽, 아래=바닥. disparity 는 아래로 갈수록 커지는 선형."""
    seg = np.full((h, w), WALL, np.int64)
    seg[:60] = CEILING
    seg[floor_y:] = FLOOR
    depth = np.tile(np.linspace(0.2, 1.0, h)[:, None], (1, w)).astype(np.float32)
    # 바닥은 벽보다 disparity 기울기가 커야 벽선 외삽이 바닥 평면과 교차한다
    # (전체가 y 에 완전 동일 선형이면 두 평면이 평행해 교점이 정의되지 않음).
    floor_boost = np.arange(h, dtype=np.float32) - floor_y
    floor_boost[:floor_y] = 0.0
    depth += (floor_boost * 0.004)[:, None]
    K = np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]], np.float32)
    g = np.array([0.0, 1.0, 0.0], np.float32)  # 중력 = 이미지 아래 방향
    return seg, depth, K, g


class TestGravity:
    def test_gravity_dir2d_points_down(self):
        _, _, K, g = _synthetic_scene()
        d = gravity_dir2d((160, 120), K, g)
        assert d[1] > 0.9  # 거의 순수 아래 방향

    def test_floor_plane_fits_linear_disparity(self):
        seg, depth, _, _ = _synthetic_scene()
        coef = fit_floor_disparity_plane(depth, seg)
        assert coef is not None
        a, b, c = coef
        # disparity 는 y 에만 선형: a≈0, b>0
        assert abs(a) < 1e-3 and b > 0

    def test_gravity_drop_bc_lands_near_floor_boundary(self):
        seg, depth, K, g = _synthetic_scene(floor_y=180)
        plane = fit_floor_disparity_plane(depth, seg)
        r = gravity_drop_bc((160, 62), K, g, depth, seg, plane)
        assert r is not None
        (bx, by), _ = r
        assert abs(bx - 160) <= 3
        assert abs(by - 180) <= 12  # 외삽 오차 허용

    def test_gravity_drop_bc_none_without_plane(self):
        seg, depth, K, g = _synthetic_scene()
        assert gravity_drop_bc((160, 62), K, g, depth, seg, None) is None


class TestFuseType:
    def test_two_sources_pass_vote(self):
        cands = [
            {"pt": (100, 50), "type": "wall-ceiling", "source": "A", "conf": 0.8},
            {"pt": (105, 52), "type": "wall-ceiling", "source": "G", "conf": 0.6},
        ]
        out = fuse_type(cands, {"A", "G"}, vote_thresh=0.30)
        assert len(out) == 1
        assert out[0]["sources"] == "AG"

    def test_low_conf_single_source_filtered(self):
        cands = [{"pt": (100, 50), "type": "wall-floor", "source": "G", "conf": 0.3}]
        # G weight 0.55 * 0.3 = 0.165 < 0.30
        assert fuse_type(cands, {"G"}, vote_thresh=0.30) == []

    def test_inferred_flag_when_no_visual_source(self):
        cands = [{"pt": (100, 50), "type": "wall-floor", "source": "G", "conf": 1.0}]
        out = fuse_type(cands, {"G"}, vote_thresh=0.30)
        assert out[0]["inferred"] is True


class TestRingCheck:
    def test_three_plane_corner_passes(self):
        h, w = 100, 100
        struct = np.ones((h, w), bool)
        nrm = np.zeros((h, w, 3), np.float32)
        nrm[:50, :50] = [1, 0, 0]
        nrm[:50, 50:] = [0, 1, 0]
        nrm[50:, :] = [0, 0, 1]
        planes, frac, cov = ring_check((50, 50), nrm, struct)
        assert planes >= 3 and frac == pytest.approx(1.0)

    def test_two_plane_edge_fails(self):
        h, w = 100, 100
        struct = np.ones((h, w), bool)
        nrm = np.zeros((h, w, 3), np.float32)
        nrm[:, :50] = [1, 0, 0]
        nrm[:, 50:] = [0, 1, 0]
        planes, _, _ = ring_check((50, 50), nrm, struct)
        assert planes == 2


class TestFuseTc:
    def _ctx(self):
        h, w = 100, 100
        nrm = np.zeros((h, w, 3), np.float32)
        nrm[:50, :50] = [1, 0, 0]
        nrm[:50, 50:] = [0, 1, 0]
        nrm[50:, :] = [0, 0, 1]
        return {"lines": np.zeros((0, 4)), "lscore": np.zeros(0),
                "nrm": nrm, "struct_mask": np.ones((h, w), bool)}

    def test_psoft_bonus_pushes_over_vote(self):
        # A(1.0)*0.5 = 0.5 < 0.60, psoft 3면 +0.25 → 0.75 통과
        cands = [{"pt": (50, 50), "source": "A", "conf": 0.5}]
        out = fuse_tc(cands, self._ctx(), {"A"}, vote=0.60, ring_mode="psoft")
        assert len(out) == 1

    def test_below_vote_filtered(self):
        cands = [{"pt": (20, 80), "source": "C", "conf": 0.4}]  # C 0.7*0.4=0.28
        out = fuse_tc(cands, self._ctx(), {"C"}, vote=0.60, ring_mode=None)
        assert out == []

    def test_snap_relocates_dl_candidates(self):
        cands = [
            {"pt": (50, 50), "source": "C", "conf": 0.9},
            {"pt": (60, 55), "source": "D", "conf": 0.9,
             "snap_pt": (50, 50), "snap_d": 11.2},
        ]
        out = fuse_tc(cands, self._ctx(), {"C", "D"}, vote=0.60,
                      ring_mode=None, snap=24)
        assert len(out) == 1
        assert out[0]["pt"] == (50, 50)
