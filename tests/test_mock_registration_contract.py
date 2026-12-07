import numpy as np

from models.mock_registration import MockRegistrationModel


def _images(n=2, h=960, w=1280):
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_register_returns_new_contract_keys():
    out = MockRegistrationModel().register(_images())
    assert set(out) == {"vertices", "edges", "views", "meta"}
    assert len(out["vertices"]) == 8          # 4m×3m×2.5m 박스 8코너
    assert len(out["edges"]) == 12            # 바닥4 + 천장4 + 수직4
    assert out["meta"]["v_up"] == [0.0, 0.0, 1.0]
    assert out["meta"]["floor_plane"] == {"n": [0.0, 0.0, 1.0], "d": 0.0}
    assert out["meta"]["ceil_plane"] == {"n": [0.0, 0.0, 1.0], "d": -2.5}
    assert len(out["meta"]["views"]) == 2


def test_views_reference_vertices_and_are_geometrically_deterministic():
    m = MockRegistrationModel()
    out1, out2 = m.register(_images()), m.register(_images())
    # 코너 id 는 호출마다 새 uuid4 (DB PK 충돌 회피) — 좌표/메타는 결정적
    coords1 = sorted((v["x"], v["y"], v["z"]) for v in out1["vertices"])
    coords2 = sorted((v["x"], v["y"], v["z"]) for v in out2["vertices"])
    assert coords1 == coords2
    assert out1["meta"] == out2["meta"]
    # 두 호출의 id 집합은 서로소여야 한다 (고유 id 보장)
    ids1 = {v["id"] for v in out1["vertices"]}
    ids2 = {v["id"] for v in out2["vertices"]}
    assert ids1.isdisjoint(ids2)
    # views 는 자기 호출의 vertex id 만 참조
    for pv in out1["views"]:
        assert pv["vertex_id"] in ids1
        assert pv["image_index"] in (0, 1)


def test_views_scaled_to_original_pixels():
    out = MockRegistrationModel().register(_images(n=1, h=960, w=1280))
    # proc 해상도 (480,640) → 원본 (960,1280): 픽셀은 원본 좌표계
    for pv in out["views"]:
        assert 0 <= pv["x"] < 1280 and 0 <= pv["y"] < 960
    mv = out["meta"]["views"][0]
    assert mv["proc_hw"] == [480, 640] and mv["orig_hw"] == [960, 1280]


def test_projection_consistent_with_camera_geometry():
    from app.domain.services.camera_geometry import project_point

    out = MockRegistrationModel().register(_images(n=1))
    mv = out["meta"]["views"][0]
    intr, extr = np.array(mv["intrinsic"]), np.array(mv["extrinsic"])
    ph, pw = mv["proc_hw"]
    oh, ow = mv["orig_hw"]
    verts = {v["id"]: v for v in out["vertices"]}
    for pv in out["views"]:
        v = verts[pv["vertex_id"]]
        p = project_point(intr, extr, [v["x"], v["y"], v["z"]])
        assert p is not None
        assert abs(p[0] * (ow / pw) - pv["x"]) < 1e-6
        assert abs(p[1] * (oh / ph) - pv["y"]) < 1e-6
