from app.infrastructure.ai.mappers import LayoutMapper


class TestStructureMeta:
    def test_to_structure_meta_passthrough(self):
        raw = {"vertices": [], "edges": [],
               "structure": {"ceiling_polyline": [[[0, 1], [2, 3]]],
                             "floor_polyline": [],
                             "wall_edges": [{"top": [1, 2], "bot": [1, 9], "src": "fused"}],
                             "camera": {"f": 300.0}}}
        meta = LayoutMapper.to_structure_meta(raw)
        assert meta["ceiling_polyline"] == [[[0, 1], [2, 3]]]
        assert meta["wall_edges"][0]["src"] == "fused"

    def test_absent_structure_returns_none(self):
        assert LayoutMapper.to_structure_meta({"vertices": [], "edges": []}) is None

    def test_map_ignores_structure(self):
        raw = {"vertices": [], "edges": [], "structure": {"ceiling_polyline": []}}
        v, e = LayoutMapper.map(raw)
        assert v == [] and e == []
