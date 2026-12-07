import numpy as np
import pytest

from models.hawp_corner.labels import CEILING, FLOOR, WALL


@pytest.fixture
def model(monkeypatch):
    from models.single_view_final.model import SingleViewFinalModel

    m = SingleViewFinalModel()
    h, w = 240, 320
    seg = np.full((h, w), WALL, np.int64)
    seg[:60] = CEILING
    seg[180:] = FLOOR
    # 바닥 disparity 기울기를 벽보다 크게 분리(퇴화 회피 — geometry fixture 패턴).
    depth = np.tile(np.linspace(0.2, 1.0, h)[:, None], (1, w)).astype(np.float32)
    floor_boost = np.arange(h, dtype=np.float32) - 180
    floor_boost[:180] = 0.0
    depth += (floor_boost * 0.004)[:, None]
    # seg/HAWP/스테이지 전부 결정적 fake 로 대체 (GPU 불필요)
    monkeypatch.setattr(m, "_segment", lambda rgb: seg)
    monkeypatch.setattr(
        "models.single_view_final.model.infer_hawp",
        lambda *a, **k: (np.array([[160.0, 60.0], [160.0, 180.0]]),
                         np.array([0.9, 0.9]),
                         np.array([[160.0, 20.0, 160.0, 220.0]]),
                         np.array([0.9])))
    monkeypatch.setattr("models.single_view_final.model.run_depth",
                        lambda rgb, ckpt, dev: depth)
    nrm = np.zeros((h, w, 3), np.float32)
    nrm[:120, :160] = [1, 0, 0]
    nrm[:120, 160:] = [0, 1, 0]
    nrm[120:] = [0, 0, 1]
    monkeypatch.setattr("models.single_view_final.model.run_normal",
                        lambda rgb, dev: nrm)
    monkeypatch.setattr(
        "models.single_view_final.model.run_geocalib",
        lambda rgb, dev: {"f": 300.0,
                          "K": [[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]],
                          "gravity": [0.0, 1.0, 0.0],
                          "roll_deg": 0.0, "pitch_deg": 0.0})
    monkeypatch.setattr(
        "models.single_view_final.model.run_linea",
        lambda rgbs, ckpt: [(np.array([[162.0, 20.0, 162.0, 220.0]]),
                             np.array([0.8])) for _ in rgbs])
    # 부모의 엄격한 미로드 가드(_hawp/_seg_model None)를 통과시키는 센티널 주입.
    # _segment 와 infer_hawp 는 monkeypatch 되어 실제 모델을 안 쓴다.
    m._hawp = object()
    m._seg_model = object()
    return m


class TestSingleViewFinalModel:
    def test_layout_dict_contract(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        assert set(out) >= {"vertices", "edges"}
        for v in out["vertices"]:
            assert set(v) >= {"id", "x", "y", "z"} and v["z"] == 0.0
        ids = {v["id"] for v in out["vertices"]}
        for e in out["edges"]:
            assert e["start"] in ids and e["end"] in ids

        # wall 기반 수직 edge: start=wall-ceiling 코너, end=wall-floor 코너.
        # structure.corners 와 vertices 는 같은 순서 → vertex index 로 type 매핑.
        id_to_idx = {v["id"]: i for i, v in enumerate(out["vertices"])}
        corner_types = [c["type"] for c in out["structure"]["corners"]]
        wall_edges = [e for e in out["edges"]
                      if corner_types[id_to_idx[e["start"]]] == "wall-ceiling"
                      and corner_types[id_to_idx[e["end"]]] == "wall-floor"]
        assert len(wall_edges) >= 1

    def test_detects_tc_and_bc(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        types = [v["type"] for v in out["structure"]["corners"]]
        assert "wall-ceiling" in types and "wall-floor" in types

    def test_structure_extras_present(self, model):
        rgb = np.zeros((240, 320, 3), np.uint8)
        out = model.predict_batch([rgb])[0]
        st = out["structure"]
        assert "ceiling_polyline" in st and "wall_edges" in st and "camera" in st


class TestGravityEdges:
    """opt-in gravity_edges — 미매칭 벽 BC 보충 + 중력 수직축 아웃라인 정렬."""

    def test_default_off(self, model):
        assert model.gravity_edges is False

    def test_fill_skips_matched_walls(self, model):
        det = model._detect(np.zeros((240, 320, 3), np.uint8))
        assert all(w["bc_idx"] is not None for w in det["walls"])
        assert model._gravity_bc_fill(det) == []

    def test_fill_drops_bc_for_unmatched_wall(self, model):
        det = model._detect(np.zeros((240, 320, 3), np.uint8))
        det["walls"][0]["bc_idx"] = None
        add = model._gravity_bc_fill(det)
        assert len(add) == 1
        e = add[0]
        assert e["type"] == "wall-floor" and e["inferred"] and e["sources"] == ["G-edge"]
        bx, by = e["pt"]
        assert abs(bx - 160) <= 5 and abs(by - 180) <= 15   # 바닥 경계(y=180) 근처

    def test_fill_none_without_floor_plane(self, model):
        det = model._detect(np.zeros((240, 320, 3), np.uint8))
        det["walls"][0]["bc_idx"] = None
        det["ctx"]["floor_plane"] = None
        assert model._gravity_bc_fill(det) == []

    def test_g_axis_horizontal_when_gravity_down(self):
        from models.single_view_final.model import SingleViewFinalModel

        K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], np.float32)
        ax = SingleViewFinalModel._g_axis([], K, np.array([0, 1, 0], np.float32), (240, 320))
        assert abs(abs(ax[0]) - 1.0) < 1e-6 and abs(ax[1]) < 1e-6

    def test_layout_contract_with_gravity_edges(self, model):
        model.gravity_edges = True
        out = model.predict_batch([np.zeros((240, 320, 3), np.uint8)])[0]
        ids = {v["id"] for v in out["vertices"]}
        assert out["vertices"] and all(e["start"] in ids and e["end"] in ids for e in out["edges"])
