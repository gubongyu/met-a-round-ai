"""HawpCornerModel 단위 테스트.

기하 헬퍼(label_pair_boundary / line_intersection / build_edges / classify_junctions
/ corners_from_lines)는 GPU·가중치 없이 검증한다.
실제 추론(predict_batch)은 CUDA + 체크포인트가 있을 때만 도는 통합 테스트로 분리한다.
"""
import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # torch 미설치 시 모듈 전체 skip

from models.hawp_corner import (  # noqa: E402
    CEILING,
    FLOOR,
    WALL,
    HawpCornerModel,
    build_edges,
    classify_junctions,
    corners_from_lines,
    has_vertical_support,
    label_pair_boundary,
    line_intersection,
)

CKPT_HAWP = "checkpoints/hawpv3-imagenet-03a84.pth"
CKPT_SEG = "checkpoints/mask2former"


def _seg_wall_ceiling(h=200, w=200, split=80) -> np.ndarray:
    """위쪽 ceiling, 아래쪽 wall 인 seg_map."""
    seg = np.full((h, w), WALL, dtype=np.int64)
    seg[:split, :] = CEILING
    return seg


class TestGeometryHelpers:
    def test_label_pair_boundary_nonempty_at_interface(self):
        seg = _seg_wall_ceiling()
        bnd = label_pair_boundary(seg, WALL, CEILING, dilate_k=7)
        assert bnd.shape == seg.shape
        # 경계는 split 행 부근에만 존재
        rows = np.where(bnd.any(axis=1))[0]
        assert rows.min() < 80 < rows.max()

    def test_label_pair_boundary_empty_when_no_contact(self):
        seg = np.full((100, 100), WALL, dtype=np.int64)
        bnd = label_pair_boundary(seg, WALL, CEILING)
        assert bnd.sum() == 0

    def test_line_intersection_basic(self):
        pt = line_intersection((0, 0, 10, 10), (0, 10, 10, 0))
        assert pt is not None
        assert abs(pt[0] - 5) < 1e-6 and abs(pt[1] - 5) < 1e-6

    def test_line_intersection_parallel_none(self):
        assert line_intersection((0, 0, 10, 0), (0, 5, 10, 5)) is None

    def test_build_edges_connects_collinear_corners(self):
        # 한 수평선 위 3개 코너 → 인접쌍 2개 edge
        corners = [{"pt": (10, 50)}, {"pt": (50, 50)}, {"pt": (90, 50)}]
        lines = np.array([[0, 50, 100, 50]], dtype=np.float32)
        lscore = np.array([0.9], dtype=np.float32)
        edges = build_edges(corners, lines, lscore, line_thresh=0.3, dist=14.0)
        assert edges == {(0, 1), (1, 2)}

    def test_build_edges_ignores_far_corners(self):
        corners = [{"pt": (10, 50)}, {"pt": (50, 150)}]  # 두 번째는 선에서 멀다
        lines = np.array([[0, 50, 100, 50]], dtype=np.float32)
        lscore = np.array([0.9], dtype=np.float32)
        assert build_edges(corners, lines, lscore) == set()

    def test_classify_junctions_wellformed(self):
        seg = _seg_wall_ceiling()
        wc = label_pair_boundary(seg, WALL, CEILING, dilate_k=7)
        wf = np.zeros_like(wc)
        juncs = np.array([[100.0, 80.0]], dtype=np.float32)  # 경계 위
        jscore = np.array([0.9], dtype=np.float32)
        corners = classify_junctions(juncs, jscore, seg, wc, wf, score_thresh=0.3)
        assert all({"pt", "type", "score"} <= set(c) for c in corners)
        assert all(c["type"] in ("wall-ceiling", "wall-floor") for c in corners)

    def test_corners_from_lines_returns_list(self):
        seg = _seg_wall_ceiling()
        wc = label_pair_boundary(seg, WALL, CEILING, dilate_k=7)
        wf = np.zeros_like(wc)
        lines = np.array([[100, 0, 100, 160],     # 수직
                          [0, 80, 200, 80]],       # 수평 (경계)
                         dtype=np.float32)
        lscore = np.array([0.9, 0.9], dtype=np.float32)
        out = corners_from_lines(lines, lscore, seg, wc, wf, line_thresh=0.3)
        assert isinstance(out, list)


class TestHasVerticalSupport:
    def test_long_vertical_line_near_point(self):
        lines = np.array([[100.0, 50.0, 102.0, 300.0]])  # 길이 250, 거의 수직
        lscore = np.array([0.9])
        assert has_vertical_support((101, 200), lines, lscore) is True

    def test_short_vertical_line_rejected(self):
        lines = np.array([[100.0, 50.0, 100.0, 120.0]])  # 길이 70 < min_len 120
        lscore = np.array([0.9])
        assert has_vertical_support((100, 80), lines, lscore) is False

    def test_horizontal_line_rejected(self):
        lines = np.array([[50.0, 100.0, 400.0, 105.0]])
        lscore = np.array([0.9])
        assert has_vertical_support((200, 100), lines, lscore) is False

    def test_far_line_rejected(self):
        lines = np.array([[100.0, 50.0, 102.0, 300.0]])
        lscore = np.array([0.9])
        assert has_vertical_support((300, 200), lines, lscore) is False

    def test_empty_lines(self):
        assert has_vertical_support((10, 10), np.zeros((0, 4)), np.zeros(0)) is False


def _seg_wall_floor(h=400, w=200, split=250) -> np.ndarray:
    """위쪽 wall, 아래쪽 floor 인 seg_map (BC 경계 테스트용)."""
    seg = np.full((h, w), WALL, dtype=np.int64)
    seg[split:, :] = FLOOR
    return seg


class TestRequireVertForBc:
    """require_vert_for_bc 게이트: 수직선 증거 없는 BC junction 은 걸러진다."""

    def _bc_setup(self):
        seg = _seg_wall_floor()
        wc = np.zeros_like(seg, dtype=np.uint8)
        wf = label_pair_boundary(seg, WALL, FLOOR, dilate_k=7)
        # BC 경계(y≈250) 위의 junction
        juncs = np.array([[100.0, 250.0]], dtype=np.float32)
        jscore = np.array([0.9], dtype=np.float32)
        return seg, wc, wf, juncs, jscore

    def test_bc_passes_without_gate(self):
        seg, wc, wf, juncs, jscore = self._bc_setup()
        out = classify_junctions(juncs, jscore, seg, wc, wf, score_thresh=0.3)
        assert any(c["type"] == "wall-floor" for c in out)

    def test_bc_kept_with_vertical_support(self):
        seg, wc, wf, juncs, jscore = self._bc_setup()
        # 코너 근처의 긴 near-vertical 선 → 게이트 통과
        lines = np.array([[100.0, 40.0, 102.0, 250.0]], dtype=np.float32)
        lscore = np.array([0.9], dtype=np.float32)
        out = classify_junctions(juncs, jscore, seg, wc, wf, score_thresh=0.3,
                                 lines=lines, lscore=lscore,
                                 require_vert_for_bc=True)
        assert any(c["type"] == "wall-floor" for c in out)

    def test_bc_dropped_without_vertical_support(self):
        seg, wc, wf, juncs, jscore = self._bc_setup()
        # 수평선만 있음 → 수직지지 없음 → BC 게이트로 제거
        lines = np.array([[0.0, 250.0, 200.0, 251.0]], dtype=np.float32)
        lscore = np.array([0.9], dtype=np.float32)
        out = classify_junctions(juncs, jscore, seg, wc, wf, score_thresh=0.3,
                                 lines=lines, lscore=lscore,
                                 require_vert_for_bc=True)
        assert not any(c["type"] == "wall-floor" for c in out)


class TestModelGuards:
    def test_predict_before_load_raises(self):
        m = HawpCornerModel()
        with pytest.raises(RuntimeError):
            m.predict_batch([np.zeros((64, 64, 3), np.uint8)])

    def test_default_operating_point(self):
        m = HawpCornerModel()
        assert m.scales == (512, 768, 1024)
        assert m.hflip is True
        assert m.line_corners is True


@pytest.mark.skipif(
    not (torch.cuda.is_available()
         and os.path.exists(CKPT_HAWP) and os.path.isdir(CKPT_SEG)),
    reason="CUDA + HAWP/Mask2Former 체크포인트가 있을 때만 실행",
)
class TestInferenceIntegration:
    def test_predict_batch_schema(self):
        m = HawpCornerModel()
        m.load(CKPT_HAWP, CKPT_SEG)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
        out = m.predict_batch([img])
        assert len(out) == 1
        res = out[0]
        assert "vertices" in res and "edges" in res
        vids = {v["id"] for v in res["vertices"]}
        for v in res["vertices"]:
            uuid.UUID(v["id"])
            assert v["z"] == 0.0
        for e in res["edges"]:
            assert e["start"] in vids and e["end"] in vids
