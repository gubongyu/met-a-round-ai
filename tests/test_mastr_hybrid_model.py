"""MastrHybridModel + MastrHybridStrategy 계약 테스트 (GPU 불필요).

client.run_ga(subprocess) 를 합성 GA dict fake 로, 단일뷰 검출(_detect_view)을
fake 로 주입해 registration 계약(vertices/edges/views/meta)과 meta.metric 을
검증한다. VGGT 러너(run_vggt)가 절대 호출되지 않음을 센티널로 확인한다.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _synthetic_ga(n=2, Hg=24, Wg=32):
    """알려진 평면(바닥 z=0, 천장 z=2.5)을 가진 GA dict. cam2w=단위(카메라=월드)."""
    us, vs = np.meshgrid(np.arange(Wg), np.arange(Hg))
    pts = np.zeros((n, Hg, Wg, 3), np.float32)
    for i in range(n):
        pts[i, ..., 0] = (us - Wg / 2) / Wg * 3.0 - float(i)
        pts[i, ..., 1] = (vs - Hg / 2) / Hg * 3.0
        pts[i, ..., 2] = 3.0
    # conf 는 20-percentile 게이트가 일부를 남기도록 변주(전부 동일하면 gate 가 전부 배제).
    confs = np.linspace(0.1, 1.0, n * Hg * Wg, dtype=np.float32).reshape(n, Hg, Wg)
    depths = np.full((n, Hg, Wg), 3.0, np.float32)
    cam2w = np.stack([np.eye(4, dtype=np.float32) for _ in range(n)])
    for i in range(n):
        cam2w[i, 0, 3] = -float(i)  # 카메라 x 이동
    K = np.array([[100.0, 0, Wg / 2], [0, 100.0, Hg / 2], [0, 0, 1]], np.float32)
    intrinsics = np.stack([K.copy() for _ in range(n)])
    return {"pts3d": pts, "confs": confs, "depths": depths, "cam2w": cam2w,
            "intrinsics": intrinsics, "focals": np.full(n, 100.0, np.float32)}


@pytest.fixture
def model(monkeypatch):
    from models.mastr_recon.model import MastrHybridModel

    m = MastrHybridModel()

    # VGGT 러너는 절대 호출되면 안 된다 (백본 교체 증명).
    def vggt_sentinel(paths):
        raise AssertionError("MASt3R 백본인데 run_vggt 가 호출됨")

    monkeypatch.setattr("models.hybrid_consensus.model.run_vggt", vggt_sentinel)

    # client.run_ga → 합성 GA dict.
    ga = _synthetic_ga(n=2, Hg=24, Wg=32)
    monkeypatch.setattr("models.mastr_recon.model.client.run_ga",
                        lambda images, **kw: ga)

    # 단일뷰 검출 fake: 이미지 좌표계(100×100)에서 TC/BC.
    seg = np.full((100, 100), 0, np.int64)  # WALL
    seg[70:] = 3                             # FLOOR
    seg[:20] = 5                             # CEILING
    tc = {"pt": (60, 30), "type": "wall-ceiling", "inferred": False}
    bc = {"pt": (60, 70), "type": "wall-floor", "inferred": False}
    pool = {"wall-ceiling": [(60.0, 30.0)], "wall-floor": [(60.0, 70.0)]}
    monkeypatch.setattr(m, "_detect_view", lambda rgb: ([tc, bc], seg, pool))
    m._single = object()  # 로드 가드 우회
    return m


class TestMastrHybridModel:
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

    def test_meta_metric_present(self, model):
        out = model.reconstruct([np.zeros((100, 100, 3), np.uint8)] * 2)
        assert out["meta"] is not None
        metric = out["meta"].get("metric")
        assert metric is not None
        assert metric["scale_source"] == "mastr_ga_metric"
        assert metric["unit"] == "meters"

    def test_vggt_runner_never_called(self, model):
        # fixture 의 vggt_sentinel 이 호출되면 AssertionError → 통과하면 미호출 증명.
        model.reconstruct([np.zeros((100, 100, 3), np.uint8)] * 2)

    def test_empty_input(self, model):
        out = model.reconstruct([])
        assert out == {"vertices": [], "edges": [], "views": [], "meta": None}


class TestMastrHybridStrategy:
    async def test_register_without_load_raises(self):
        from app.core.exceptions import ModelInferenceError
        from app.infrastructure.ai import MastrHybridStrategy

        s = MastrHybridStrategy()
        with pytest.raises(ModelInferenceError):
            await s.register([np.zeros((10, 10, 3), np.uint8)], [], [])

    async def test_register_delegates(self):
        from app.infrastructure.ai import MastrHybridStrategy

        s = MastrHybridStrategy()

        class FakeModel:
            def reconstruct(self, images):
                return {"vertices": [], "edges": [], "views": [], "meta": None}

        s._model = FakeModel()
        out = await s.register([np.zeros((10, 10, 3), np.uint8)] * 2, [], [])
        assert out == {"vertices": [], "edges": [], "views": [], "meta": None}


def test_di_builds_hybrid_mastr(monkeypatch):
    from app.core import dependencies as deps
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "registration_strategy", "hybrid_mastr")
    s = deps._build_registration_strategy()
    assert type(s).__name__ == "MastrHybridStrategy"
