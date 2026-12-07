"""SingleViewFinalModel — 단일뷰 최종 운영점 (tc_boost + room_structure).

TC: A(HAWP junction)+C(천장 폴리라인)+D(HAWP 수직선∩천장)+L(LINEA 수직선∩천장)
    +E(LINEA 끝점) 5소스 soft-vote, ring(psoft) 법선 검증. real vote 0.60.
BC: A(HAWP junction, vert_bc 게이트) + G(GeoCalib 중력 floor-drop) vote 0.30.
실험 근거: real F1 0.623 (TC 0.636 / BC 0.588) — cv-to-3d-reconstruction REPORT_HYBRID.

스테이지 순서 (8GB VRAM — 로드→추론→해제 순차):
  seg+HAWP(상주, load()시) → DAV2 depth → LINEA(subprocess) → NormalBae → GeoCalib

좌표계: Phase 1 은 이미지별 2D 분석이므로 z=0.0 (실 3D 는 Phase 2 registration).
"""

import uuid

import cv2
import numpy as np

from models.hawp_corner.inference import infer_hawp
from models.hawp_corner.labels import CEILING, WALL
from models.hawp_corner.model import HawpCornerModel

from .candidates import (
    add_gravity_bc,
    build_bc_candidates,
    build_tc_candidates,
    build_walls,
)
from .fusion import fuse_tc, fuse_type
from .gravity import gravity_dir2d, gravity_drop_bc
from .stages import run_depth, run_geocalib, run_linea, run_normal


class SingleViewFinalModel(HawpCornerModel):
    """5소스 TC + 2소스 BC 융합 단일뷰 최종 운영점 검출기 (real F1 0.623)."""

    def __init__(self, scales=(512, 768, 1024), hflip=True,
                 junc_score=0.3, line_thresh=0.3, wall_proximity=3,
                 wc_dilate=18, wf_dilate=25, vert_bc=True,
                 tc_sources=("A", "C", "D", "L", "E"), tc_vote=0.60,
                 ring_mode="psoft", snap=None,
                 bc_sources=("A", "G"), bc_vote=0.30,
                 depth_checkpoint="checkpoints/depth_anything_v2_vitl.pth",
                 linea_checkpoint="checkpoints/linea_hgnetv2_l.pth",
                 gravity_edges=False):
        super().__init__(scales=scales, hflip=hflip, line_corners=False,
                         junc_score=junc_score, line_thresh=line_thresh,
                         wall_proximity=wall_proximity)
        self.wc_dilate = wc_dilate
        self.wf_dilate = wf_dilate
        self.vert_bc = vert_bc
        self.tc_sources = tuple(tc_sources)
        self.tc_vote = tc_vote
        self.ring_mode = ring_mode
        self.snap = snap
        self.bc_sources = tuple(bc_sources)
        self.bc_vote = bc_vote
        self.depth_checkpoint = depth_checkpoint
        self.linea_checkpoint = linea_checkpoint
        # 엣지 조립에 중력을 쓰는 경로(opt-in): 아웃라인 정렬축 = g⊥, 미매칭 벽은
        # 게이트 없이 중력 floor-drop 으로 BC 를 채워 수직 엣지를 살린다.
        self.gravity_edges = gravity_edges

    # ── 검출 (멀티뷰가 재사용) ──────────────────────────────────────────
    def _detect(self, rgb: np.ndarray) -> dict:
        seg_map = self._segment(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        juncs, jscore, lines, lscore = infer_hawp(
            gray, self._hawp, self.device, line_thresh=self.line_thresh,
            scales=self.scales, hflip=self.hflip)

        depth = run_depth(rgb, self.depth_checkpoint, self.device)
        (linea_lines, linea_scores), = run_linea([rgb], self.linea_checkpoint)

        op = dict(junc_score=self.junc_score, wall_proximity=self.wall_proximity,
                  wc_dilate=self.wc_dilate, wf_dilate=self.wf_dilate,
                  line_thresh=self.line_thresh, vert_bc=self.vert_bc)
        ctx = {"seg_map": seg_map, "depth": depth, "juncs": juncs,
               "jscore": jscore, "lines": lines, "lscore": lscore}

        tc_cands = build_tc_candidates(ctx, op, linea_lines, linea_scores)
        ctx["nrm"] = run_normal(rgb, self.device)
        ctx["struct_mask"] = (seg_map == WALL) | (seg_map == CEILING)
        tcs = fuse_tc(tc_cands, ctx, set(self.tc_sources), self.tc_vote,
                      ring_mode=self.ring_mode, snap=self.snap)

        gc = run_geocalib(rgb, self.device)
        ctx["gc"] = gc
        bc_cands = build_bc_candidates(ctx, op)
        bc_cands += add_gravity_bc(tcs, ctx)
        bcs = fuse_type(bc_cands, set(self.bc_sources), self.bc_vote)

        walls = build_walls(tcs, bcs, np.array(gc["K"], np.float32),
                            np.array(gc["gravity"], np.float32), seg_map.shape[0])

        return {"tcs": tcs, "bcs": bcs, "walls": walls, "tc_cands": tc_cands,
                "bc_cands": bc_cands, "ctx": ctx, "gc": gc, "seg_map": seg_map}

    # ── 중력 기반 엣지 조립 (opt-in) ──────────────────────────────────
    def _gravity_bc_fill(self, det):
        """미매칭 벽(src="grav")의 TC 에서 게이트 없이 중력 floor-drop → BC 보충.

        `add_gravity_bc` 는 has_vertical_support 게이트를 통과한 TC 에서만 BC 를 만든다
        (precision 보호). 여기서는 **엣지를 세우기 위한** 보충이므로 게이트를 우회하되,
        결과는 inferred=True·source="G-edge" 로 표시해 원 검출과 구분한다.
        바닥 disparity 평면이 없으면(가림 심함) 아무것도 만들지 않는다.
        """
        ctx, gc = det["ctx"], det["gc"]
        fp = ctx.get("floor_plane")
        if fp is None:
            return []
        K = np.array(gc["K"], np.float32)
        g = np.array(gc["gravity"], np.float32)
        add = []
        for w in det["walls"]:
            if w["bc_idx"] is not None:
                continue
            r = gravity_drop_bc(w["top"], K, g, ctx["depth"], det["seg_map"],
                                np.array(fp, np.float64))
            if r is None:
                continue
            (bx, by), _ = r
            add.append({"pt": (bx, by), "type": "wall-floor", "score": 0.3,
                        "sources": ["G-edge"], "inferred": True})
        return add

    @staticmethod
    def _g_axis(corners, K, g_vec, shape):
        """중력에 수직인 이미지 방향(수평축) — 아웃라인 정렬 기준.

        raw x 순 정렬은 카메라 roll 이 있으면 코너 순서가 뒤섞인다. 이미지 중심에서
        중력 투영 방향 d2 를 구해 그 수직(-d2.y, d2.x)으로 사영한 값으로 정렬한다.
        """
        c = (shape[1] * 0.5, shape[0] * 0.5)
        d2 = gravity_dir2d(c, K, g_vec)
        return np.array([-d2[1], d2[0]], float)

    # ── layout dict 포장 ───────────────────────────────────────────────
    def _predict_single(self, rgb: np.ndarray) -> dict:
        det = self._detect(rgb)

        if self.gravity_edges:
            extra = self._gravity_bc_fill(det)
            if extra:
                # 보충 BC 를 넣어 벽 매칭을 다시 돌린다(중력선 ↔ BC 재매칭).
                bcs = det["bcs"] + [{"pt": e["pt"], "type": "wall-floor",
                                     "score": e["score"], "sources": e["sources"],
                                     "inferred": True} for e in extra]
                det["bcs"] = bcs
                det["walls"] = build_walls(
                    det["tcs"], bcs, np.array(det["gc"]["K"], np.float32),
                    np.array(det["gc"]["gravity"], np.float32), det["seg_map"].shape[0])

        corners = det["tcs"] + det["bcs"]  # structure.corners 와 동일 순서
        n_tc = len(det["tcs"])

        vertices = [{"id": str(uuid.uuid4()),
                     "x": float(c["pt"][0]), "y": float(c["pt"][1]), "z": 0.0}
                    for c in corners]

        if self.gravity_edges:
            ax = self._g_axis(corners, np.array(det["gc"]["K"], np.float32),
                              np.array(det["gc"]["gravity"], np.float32), det["seg_map"].shape)
            def key(i):
                return float(np.dot(np.asarray(corners[i]["pt"], float), ax))
        else:
            def key(i):
                return corners[i]["pt"][0]  # 기존: raw x 순

        edges = []
        # (a) wall TC↔BC 수직 모서리
        for w in det["walls"]:
            if w["bc_idx"] is not None:
                edges.append({"start": vertices[w["tc_idx"]]["id"],
                              "end": vertices[n_tc + w["bc_idx"]]["id"]})
        # (b) TC 아웃라인 (중력 수직축 순 / 기존 x순)
        tc_order = sorted(range(n_tc), key=key)
        for a, b in zip(tc_order, tc_order[1:]):
            edges.append({"start": vertices[a]["id"], "end": vertices[b]["id"]})
        # (c) BC 아웃라인
        bc_order = sorted(range(n_tc, len(corners)), key=key)
        for a, b in zip(bc_order, bc_order[1:]):
            edges.append({"start": vertices[a]["id"], "end": vertices[b]["id"]})

        structure = {
            "corners": [{"pt": list(c["pt"]), "type": c["type"],
                         "score": c["score"], "sources": c["sources"],
                         "inferred": bool(c.get("inferred"))} for c in corners],
            "ceiling_polyline": [run.tolist() for run in det["ctx"].get("runs", [])],
            "floor_polyline": [],   # NCR 미이식 — 소스 부재
            "wall_edges": [{"top": list(map(float, w["top"])),
                            "bot": list(map(float, w["bot"])), "src": w["src"]}
                           for w in det["walls"]],
            "camera": det["gc"],
        }
        return {"vertices": vertices, "edges": edges, "structure": structure}
