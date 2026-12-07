import numpy as np

from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.single_view_final.candidates import (
    add_gravity_bc,
    build_bc_candidates,
    build_tc_candidates,
    build_walls,
    walledge_ceiling_corners,
)
from models.tcmax_corner.ceiling import ceiling_boundary_runs


def _seg(h=240, w=320, ceil_y=60, floor_y=180):
    seg = np.full((h, w), WALL, np.int64)
    seg[:ceil_y] = CEILING
    seg[floor_y:] = FLOOR
    return seg


def _synthetic_scene(h=240, w=320, floor_y=180):
    """Task 4 test_single_view_final_geometry 의 퇴화 회피 장면 재사용."""
    seg = np.full((h, w), WALL, np.int64)
    seg[:60] = CEILING
    seg[floor_y:] = FLOOR
    depth = np.tile(np.linspace(0.2, 1.0, h)[:, None], (1, w)).astype(np.float32)
    floor_boost = np.arange(h, dtype=np.float32) - floor_y
    floor_boost[:floor_y] = 0.0
    depth += (floor_boost * 0.004)[:, None]
    K = np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]], np.float32)
    g = np.array([0.0, 1.0, 0.0], np.float32)
    return seg, depth, K, g


class TestWalledgeCeiling:
    def test_vertical_line_crossing_ceiling_boundary_yields_corner(self):
        seg = _seg()
        runs = ceiling_boundary_runs(seg)
        lines = np.array([[160.0, 20.0, 160.0, 200.0]])   # 천장 경계(y=60) 관통 수직선
        scores = np.array([0.9])
        out = walledge_ceiling_corners(lines, scores, runs, 320, 240, line_thresh=0.3)
        # dense per-column ceiling run → 같은 코너의 raw 중복(다운스트림 fuse 가 정리).
        # 검증 의도: 수직선이 천장 경계를 관통해 D 코너(~160, ~60)를 낸다.
        assert len(out) >= 1
        uniq = {c["pt"] for c in out}
        assert len(uniq) == 1
        (cx, cy) = out[0]["pt"]
        assert abs(cx - 160) <= 3 and abs(cy - 60) <= 6
        assert all(c["source"] == "D" for c in out)

    def test_horizontal_line_ignored(self):
        seg = _seg()
        runs = ceiling_boundary_runs(seg)
        lines = np.array([[40.0, 60.0, 280.0, 62.0]])
        out = walledge_ceiling_corners(lines, np.array([0.9]), runs, 320, 240)
        assert out == []


class TestBuildTcCandidates:
    def test_sources_present_and_snap_attached(self):
        seg = _seg()
        ctx = {
            "seg_map": seg, "depth": np.ones(seg.shape, np.float32),
            "juncs": np.array([[160.0, 60.0]]), "jscore": np.array([0.9]),
            "lines": np.array([[160.0, 20.0, 160.0, 200.0]]),
            "lscore": np.array([0.9]),
        }
        op = dict(junc_score=0.3, wall_proximity=3, wc_dilate=18, wf_dilate=25,
                  line_thresh=0.3)
        linea_lines = np.array([[162.0, 20.0, 162.0, 200.0]])
        linea_scores = np.array([0.8])
        cands = build_tc_candidates(ctx, op, linea_lines, linea_scores)
        srcs = {c["source"] for c in cands}
        assert "A" in srcs and "D" in srcs and "L" in srcs
        # D/L 후보에 스냅 정보가 붙는다 (C 후보가 있을 때)
        dl = [c for c in cands if c["source"] in ("D", "L")]
        if any(c["source"] == "C" for c in cands):
            assert all("snap_pt" in c for c in dl)


class TestBuildBcCandidates:
    def test_junction_on_floor_boundary_with_vert_support(self):
        seg = _seg()
        ctx = {
            "seg_map": seg, "depth": np.ones(seg.shape, np.float32),
            "juncs": np.array([[160.0, 180.0]]), "jscore": np.array([0.9]),
            "lines": np.array([[160.0, 40.0, 160.0, 200.0]]),
            "lscore": np.array([0.9]),
        }
        op = dict(junc_score=0.3, wall_proximity=3, wc_dilate=18, wf_dilate=25,
                  line_thresh=0.3, vert_bc=True)
        out = build_bc_candidates(ctx, op)
        assert any(c["source"] == "A" and c["type"] == "wall-floor" for c in out)


class TestAddGravityBc:
    def test_gravity_bc_from_fused_tc(self):
        seg, depth, K, g = _synthetic_scene(floor_y=180)
        ctx = {
            "seg_map": seg, "depth": depth,
            "lines": np.array([[160.0, 20.0, 160.0, 200.0]]),
            "lscore": np.array([0.9]),
            "gc": {"K": K.tolist(), "gravity": g.tolist()},
        }
        tcs = [{"pt": (160, 62), "type": "wall-ceiling"}]
        out = add_gravity_bc(tcs, ctx)
        assert all(c["source"] == "G" and c["type"] == "wall-floor" for c in out)
        assert len(out) == 1
        bx, by = out[0]["pt"]
        assert abs(bx - 160) <= 4 and abs(by - 180) <= 14


class TestBuildWalls:
    def test_tc_matches_bc_into_wall(self):
        seg, depth, K, g = _synthetic_scene()
        tcs = [{"pt": (160, 62)}]
        bcs = [{"pt": (160, 180)}]
        walls = build_walls(tcs, bcs, K, g, img_h=240)
        assert len(walls) == 1
        assert walls[0]["top"] == (160, 62)
        assert walls[0]["bot"] == (160, 180)
        assert walls[0]["src"] == "fused"

    def test_tc_without_bc_falls_to_gravity(self):
        seg, depth, K, g = _synthetic_scene()
        tcs = [{"pt": (160, 62)}]
        walls = build_walls(tcs, [], K, g, img_h=240)
        assert len(walls) == 1
        assert walls[0]["src"] == "grav"
        assert walls[0]["bot"][1] == 239.0
