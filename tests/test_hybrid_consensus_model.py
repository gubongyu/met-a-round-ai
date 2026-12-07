"""HybridConsensusModel + HybridConsensusStrategy 계약 테스트 (GPU 불필요).

VGGT(run_vggt) 와 단일뷰 검출(_detect_view)을 fake 로 주입해 registration 계약
(vertices/edges/views/meta)만 검증한다. strategy 가드/위임/DI 분기도 확인한다.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def model(monkeypatch):
    from models.hybrid_consensus.model import HybridConsensusModel

    m = HybridConsensusModel()
    H, W = 100, 100
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    extr = np.stack([np.hstack([np.eye(3), np.zeros((3, 1))]),
                     np.hstack([np.eye(3), np.array([[-1.0], [0], [0]])])])
    wp = np.full((2, H, W, 3), 0.0)
    wp[..., 2] = 3.0
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    for i in range(2):
        t = extr[i][:, 3]
        wp[i, ..., 0] = (us - 50) / 100 * 3.0 - t[0]
        wp[i, ..., 1] = (vs - 50) / 100 * 3.0
    monkeypatch.setattr(
        "models.hybrid_consensus.model.run_vggt",
        lambda paths: {"world_points": wp, "conf": None,
                       "extr": extr, "intr": np.stack([K, K]),
                       "images": np.zeros((2, H, W, 3), np.uint8), "HW": (H, W)})

    seg = np.full((H, W), 0, np.int64)   # WALL
    seg[70:] = 3                          # FLOOR
    tc = {"pt": (60, 30), "type": "wall-ceiling", "inferred": False}
    bc = {"pt": (60, 70), "type": "wall-floor", "inferred": False}
    fake_pool = {"wall-ceiling": [(60.0, 30.0)], "wall-floor": [(60.0, 70.0)]}
    monkeypatch.setattr(m, "_detect_view", lambda rgb: ([tc, bc], seg, fake_pool))
    # 로드 가드 우회: reconstruct 는 내부 단일뷰 모델 존재를 확인한다 — 센티널 주입.
    m._single = object()
    return m


class TestHybridConsensusModel:
    def test_registration_contract(self, model):
        imgs = [np.zeros((100, 100, 3), np.uint8)] * 2
        out = model.reconstruct(imgs)
        assert set(out) >= {"vertices", "edges", "views", "meta"}
        ids = {v["id"] for v in out["vertices"]}
        for e in out["edges"]:
            assert e["start"] in ids and e["end"] in ids
        for view in out["views"]:
            assert set(view) >= {"image_index", "vertex_id", "x", "y"}
            assert view["vertex_id"] in ids
        assert out["meta"] is None or set(out["meta"]) >= {
            "views", "floor_plane", "v_up"}

    def test_empty_input(self, model):
        out = model.reconstruct([])
        assert out == {"vertices": [], "edges": [], "views": [], "meta": None}


class TestMatchPrune:
    """match_prune 스테이지: 확신 FP(n_refute≥2·미검증) 제거, 나머지 유지."""

    def _build_model(self, monkeypatch, *, n_views, view_dets):
        """n_views 뷰·주어진 검출로 fake VGGT/검출을 주입한 HybridConsensusModel."""
        from models.hybrid_consensus.model import HybridConsensusModel

        m = HybridConsensusModel(match_prune=True)
        H, W = 100, 100
        K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
        extr = np.stack([
            np.hstack([np.eye(3), np.array([[-float(i)], [0], [0]])])
            for i in range(n_views)
        ])
        wp = np.full((n_views, H, W, 3), 0.0)
        wp[..., 2] = 3.0
        us, vs = np.meshgrid(np.arange(W), np.arange(H))
        for i in range(n_views):
            t = extr[i][:, 3]
            wp[i, ..., 0] = (us - 50) / 100 * 3.0 - t[0]
            wp[i, ..., 1] = (vs - 50) / 100 * 3.0
        monkeypatch.setattr(
            "models.hybrid_consensus.model.run_vggt",
            lambda paths: {"world_points": wp, "conf": None,
                           "extr": extr, "intr": np.stack([K] * n_views),
                           "images": np.zeros((n_views, H, W, 3), np.uint8),
                           "HW": (H, W)})

        seg = np.full((H, W), 0, np.int64)
        seg[70:] = 3  # FLOOR

        # _detect_view 는 뷰 인덱스 순서대로 view_dets 를 하나씩 반환한다.
        calls = {"i": 0}

        def fake_detect(rgb):
            idx = calls["i"]
            calls["i"] += 1
            dets = [dict(d) for d in view_dets[idx]]
            pool = {"wall-ceiling": [tuple(map(float, d["pt"])) for d in dets
                                     if d["type"] == "wall-ceiling"],
                    "wall-floor": [tuple(map(float, d["pt"])) for d in dets
                                   if d["type"] == "wall-floor"]}
            return dets, seg, pool

        monkeypatch.setattr(m, "_detect_view", fake_detect)
        m._single = object()
        return m

    def test_confident_fp_pruned_others_kept(self, monkeypatch):
        # 3뷰. 공통 TC(60,30)+BC(60,70) 는 세 뷰 모두에 존재 → 검증/유지.
        # 뷰 0 에만 있는 FP TC(20,20) 는 뷰 1·2 로 전이되지만 대응 검출이 없어 refuted×2 → 제거.
        common = [{"pt": (60, 30), "type": "wall-ceiling", "inferred": False},
                  {"pt": (60, 70), "type": "wall-floor", "inferred": False}]
        fp = {"pt": (20, 20), "type": "wall-ceiling", "inferred": False}
        view_dets = [[*common, fp], list(common), list(common)]

        # identity 매칭: 각 뷰의 검출 좌표 주변에 동일좌표 대응점을 촘촘히 깐다.
        all_pts = np.array([[60, 30], [60, 70], [20, 20]], np.float32)
        grid = np.array([[dx, dy] for dx in (-2, 0, 2) for dy in (-2, 0, 2)], np.float32)
        dense = (all_pts[:, None, :] + grid[None, :, :]).reshape(-1, 2).astype(np.float32)

        def fake_match(images, pairs, **kw):
            return {(i, j): (dense.copy(), dense.copy(), 1.0) for (i, j) in pairs}

        monkeypatch.setattr("models.mastr_recon.client.run_match_pairs", fake_match)

        m = self._build_model(monkeypatch, n_views=3, view_dets=view_dets)
        out = m.reconstruct([np.zeros((100, 100, 3), np.uint8)] * 3)

        # FP TC(20,20) 는 어떤 뷰의 view 에도 남지 않아야 한다.
        assert not any(abs(v["x"] - 20) < 5 and abs(v["y"] - 20) < 5
                       for v in out["views"]), "확신 FP 가 제거되지 않았다"
        # 공통 TC/BC 는 vertices 로 살아남아야 한다.
        assert len(out["vertices"]) >= 2

    def test_match_prune_disabled_never_calls_client(self, monkeypatch):
        def sentinel(*a, **kw):
            raise AssertionError("match_prune=False 인데 run_match_pairs 가 호출됨")

        monkeypatch.setattr("models.mastr_recon.client.run_match_pairs", sentinel)

        view_dets = [
            [{"pt": (60, 30), "type": "wall-ceiling", "inferred": False}],
            [{"pt": (60, 30), "type": "wall-ceiling", "inferred": False}],
        ]
        m = self._build_model(monkeypatch, n_views=2, view_dets=view_dets)
        m.match_prune = False  # 기본값 확인용 명시적 OFF
        out = m.reconstruct([np.zeros((100, 100, 3), np.uint8)] * 2)
        assert set(out) >= {"vertices", "edges", "views", "meta"}


class TestHybridConsensusStrategy:
    async def test_register_without_load_raises(self):
        from app.core.exceptions import ModelInferenceError
        from app.infrastructure.ai import HybridConsensusStrategy

        s = HybridConsensusStrategy()
        with pytest.raises(ModelInferenceError):
            await s.register([np.zeros((10, 10, 3), np.uint8)], [], [])

    async def test_register_delegates(self):
        from app.infrastructure.ai import HybridConsensusStrategy

        s = HybridConsensusStrategy()

        class FakeModel:
            def reconstruct(self, images):
                return {"vertices": [], "edges": [], "views": [], "meta": None}

        s._model = FakeModel()
        out = await s.register([np.zeros((10, 10, 3), np.uint8)] * 2, [], [])
        assert out == {"vertices": [], "edges": [], "views": [], "meta": None}


def test_di_builds_hybrid_consensus(monkeypatch):
    from app.core import dependencies as deps
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "registration_strategy", "hybrid_consensus")
    s = deps._build_registration_strategy()
    assert type(s).__name__ == "HybridConsensusStrategy"
