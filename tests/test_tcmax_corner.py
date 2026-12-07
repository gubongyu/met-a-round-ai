"""TcMaxCornerModel 단위 테스트.

소스 C(천장 폴리라인)와 fusion 은 GPU·가중치 없이 검증한다.
실제 추론(predict_batch)은 CUDA + 체크포인트가 있을 때만 도는 통합 테스트로 분리한다.
"""
import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # torch 미설치 시 모듈 전체 skip

from models.hawp_corner import CEILING, WALL  # noqa: E402
from models.tcmax_corner import (  # noqa: E402
    SRC_WEIGHT,
    TC,
    TcMaxCornerModel,
    ceiling_boundary_runs,
    ceiling_polyline_corners,
    fuse,
)

CKPT_HAWP = "checkpoints/hawpv3-imagenet-03a84.pth"
CKPT_SEG = "checkpoints/mask2former"


def _seg_ceiling_peak(h=200, w=200) -> np.ndarray:
    """천장-벽 경계가 중앙에서 꺾이는(텐트형) seg_map — 정점 1개 기대."""
    seg = np.full((h, w), WALL, dtype=np.int64)
    for x in range(w):
        b = 40 + int(0.5 * min(x, w - 1 - x))   # 중앙이 가장 낮은 텐트 (apex)
        seg[:b + 1, x] = CEILING
    return seg


class TestCeilingSourceC:
    def test_boundary_runs_spans_width(self):
        seg = _seg_ceiling_peak()
        runs = ceiling_boundary_runs(seg)
        assert len(runs) == 1                       # 끊김 없는 단일 run
        assert runs[0].shape[1] == 2                # (x, y) 점들
        assert len(runs[0]) > 100

    def test_polyline_corner_at_kink(self):
        seg = _seg_ceiling_peak(h=200, w=200)
        runs = ceiling_boundary_runs(seg)
        cands = ceiling_polyline_corners(runs, w=200, h=200)
        assert cands, "텐트 apex 에서 TC 후보가 나와야 한다"
        assert all(c["source"] == "C" for c in cands)
        # 후보 중 하나는 중앙(x≈100) 꺾임점 근처
        assert any(abs(c["pt"][0] - 100) <= 15 for c in cands)

    def test_flat_ceiling_no_corner(self):
        seg = np.full((200, 200), WALL, dtype=np.int64)
        seg[:80, :] = CEILING                       # 평평한 경계 → 꺾임 없음
        runs = ceiling_boundary_runs(seg)
        assert ceiling_polyline_corners(runs, 200, 200) == []


class TestFusion:
    def test_single_weak_source_below_threshold_dropped(self):
        cands = [{"pt": (10, 10), "source": "C", "conf": 0.2}]
        # score = 0.7 * 0.2 = 0.14 < 0.30
        assert fuse(cands, {"A", "C"}, vote_thresh=0.30) == []

    def test_strong_single_source_kept(self):
        cands = [{"pt": (10, 10), "source": "A", "conf": 0.9}]
        out = fuse(cands, {"A", "C"}, vote_thresh=0.30)
        assert len(out) == 1
        assert out[0]["type"] == TC and out[0]["sources"] == "A"

    def test_multi_source_agreement_boosts_score(self):
        cands = [
            {"pt": (10, 10), "source": "A", "conf": 0.5},
            {"pt": (12, 11), "source": "C", "conf": 0.5},   # 반경 내 합의
        ]
        out = fuse(cands, {"A", "C"}, vote_thresh=0.30)
        assert len(out) == 1
        # score = 1.0*0.5 + 0.7*0.5 = 0.85
        assert out[0]["sources"] == "AC"
        assert out[0]["fused_score"] == pytest.approx(SRC_WEIGHT["A"] * 0.5 + SRC_WEIGHT["C"] * 0.5)

    def test_source_filter_excludes_unlisted(self):
        cands = [{"pt": (10, 10), "source": "B", "conf": 0.9}]
        assert fuse(cands, {"A", "C"}, vote_thresh=0.30) == []


class TestModelGuards:
    def test_predict_before_load_raises(self):
        m = TcMaxCornerModel()
        with pytest.raises(RuntimeError):
            m.predict_batch([np.zeros((64, 64, 3), np.uint8)])

    def test_default_operating_point(self):
        m = TcMaxCornerModel()
        assert m.sources == ("A", "C")
        assert m.vote_thresh == 0.30
        assert m.scales == (512, 768, 1024)
        assert m.hflip is True
        assert m.line_corners is False          # tc_max 는 line∩boundary(B) 미사용


@pytest.mark.skipif(
    not (torch.cuda.is_available()
         and os.path.exists(CKPT_HAWP) and os.path.isdir(CKPT_SEG)),
    reason="CUDA + HAWP/Mask2Former 체크포인트가 있을 때만 실행",
)
class TestInferenceIntegration:
    def test_predict_batch_tc_only_schema(self):
        m = TcMaxCornerModel()
        m.load(CKPT_HAWP, CKPT_SEG)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
        out = m.predict_batch([img])
        assert len(out) == 1
        res = out[0]
        assert "vertices" in res and "edges" in res
        vids = [v["id"] for v in res["vertices"]]
        for v in res["vertices"]:
            uuid.UUID(v["id"])
            assert v["z"] == 0.0
        # 천장 아웃라인: edges 는 x 순 인접 연결, 정점 수보다 1 적다
        assert len(res["edges"]) == max(0, len(vids) - 1)
        for e in res["edges"]:
            assert e["start"] in vids and e["end"] in vids
