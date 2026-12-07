"""Mock 모델 단위 테스트 — numpy만 의존하므로 torch 없이도 실행 가능."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import uuid

from models.mock_depth import MockDepthModel
from models.mock_layout import MockLayoutModel


def make_image(h: int = 64, w: int = 96) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


class TestMockDepthModel:
    def setup_method(self):
        self.model = MockDepthModel()
        self.model.load("checkpoints/mock.pt")

    def test_single_image_shape(self):
        img = make_image(64, 96)
        results = self.model.predict_batch([img])
        assert len(results) == 1
        assert results[0].shape == (64, 96)

    def test_batch_returns_one_per_image(self):
        imgs = [make_image(32, 48), make_image(64, 64), make_image(16, 32)]
        results = self.model.predict_batch(imgs)
        assert len(results) == 3
        for img, depth in zip(imgs, results):
            assert depth.shape == img.shape[:2]

    def test_depth_range(self):
        img = make_image()
        depth = self.model.predict_batch([img])[0]
        assert depth.min() >= MockDepthModel.DEPTH_MIN - 0.01
        assert depth.max() <= MockDepthModel.DEPTH_MAX + 0.01

    def test_dtype_is_float32(self):
        img = make_image()
        depth = self.model.predict_batch([img])[0]
        assert depth.dtype == np.float32

    def test_deterministic(self):
        img = make_image()
        d1 = self.model.predict_batch([img])[0]
        d2 = self.model.predict_batch([img])[0]
        np.testing.assert_array_equal(d1, d2)


class TestMockLayoutModel:
    def setup_method(self):
        self.model = MockLayoutModel()
        self.model.load("checkpoints/mock.pt")

    def test_single_image_keys(self):
        img = make_image()
        results = self.model.predict_batch([img])
        assert len(results) == 1
        assert "vertices" in results[0]
        assert "edges" in results[0]

    def test_vertex_count(self):
        """바닥 4 + 천장 4 = 8개 vertices."""
        img = make_image()
        result = self.model.predict_batch([img])[0]
        assert len(result["vertices"]) == 8

    def test_edge_count(self):
        """바닥 4 + 천장 4 + 기둥 4 = 12개 edges."""
        img = make_image()
        result = self.model.predict_batch([img])[0]
        assert len(result["edges"]) == 12

    def test_vertex_ids_are_valid_uuids(self):
        img = make_image()
        result = self.model.predict_batch([img])[0]
        for v in result["vertices"]:
            uuid.UUID(v["id"])  # raises if invalid

    def test_edge_references_valid_vertex_ids(self):
        img = make_image()
        result = self.model.predict_batch([img])[0]
        vertex_ids = {v["id"] for v in result["vertices"]}
        for e in result["edges"]:
            assert e["start"] in vertex_ids
            assert e["end"] in vertex_ids

    def test_floor_vertices_z_is_zero(self):
        img = make_image()
        result = self.model.predict_batch([img])[0]
        floor_verts = result["vertices"][:4]
        for v in floor_verts:
            assert v["z"] == 0.0

    def test_ceiling_vertices_z_positive(self):
        img = make_image()
        result = self.model.predict_batch([img])[0]
        ceiling_verts = result["vertices"][4:]
        for v in ceiling_verts:
            assert v["z"] > 0.0

    def test_batch_independence(self):
        """서로 다른 이미지는 서로 다른 좌표를 반환한다."""
        img_a = make_image(64, 96)
        img_b = make_image(32, 48)
        results = self.model.predict_batch([img_a, img_b])
        vx_a = results[0]["vertices"][0]["x"]
        vx_b = results[1]["vertices"][0]["x"]
        assert vx_a != vx_b

    def test_deterministic(self):
        img = make_image()
        r1 = self.model.predict_batch([img])[0]
        r2 = self.model.predict_batch([img])[0]
        assert r1["vertices"][0] == r2["vertices"][0]
