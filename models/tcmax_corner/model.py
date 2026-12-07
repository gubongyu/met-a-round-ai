"""TcMaxCornerModel — 단일이미지 TC(천장-벽) 코너 검출 (multi-cue fusion).

`cv-to-3d-reconstruction` 실험의 **tc_max** (real TC F1 0.533, P0.500 R0.571) 이식.
TC 는 천장이 가려지지 않아 단일-뷰에서 정보가 충분한 코너다. HAWP junction(소스 A)에
**천장 경계 폴리라인 꺾임 정점(소스 C)**을 더해 가중 투표로 융합 → recall·precision 동시 향상.

운영점: 소스 **A+C**, vote_thresh 0.30 (실험 real 최고). depth 는 TC 분류 게이트에
쓰이지 않으므로(메타데이터 전용) 이 경로는 depth 모델 없이 동작한다.

HawpCornerModel 을 상속해 load / Mask2Former seg / HAWP 셋업을 재사용하고,
`_predict_single` 만 fusion 경로로 오버라이드한다. **BC(바닥) 는 검출하지 않으며**,
edges 는 검출된 TC 를 x 순으로 인접 연결한 천장 아웃라인이다.

좌표계: Phase 1 은 이미지별 2D 분석이므로 z=0.0 (실 3D 는 Phase 2 registration).
향후 recall 레버: 소스 D(wall-edge ∩ 천장선) 추가 (실험 `tc_max.py` 참조).
"""

import uuid

import cv2

from models.hawp_corner.corners import classify_junctions
from models.hawp_corner.geometry import label_pair_boundary
from models.hawp_corner.inference import infer_hawp
from models.hawp_corner.labels import CEILING, FLOOR, WALL
from models.hawp_corner.model import HawpCornerModel

from .ceiling import ceiling_boundary_runs, ceiling_polyline_corners
from .fusion import TC, fuse


class TcMaxCornerModel(HawpCornerModel):
    """HAWP junction + 천장 폴리라인 융합 TC 검출기 (tc_max 운영점)."""

    def __init__(self, scales=(512, 768, 1024), hflip=True,
                 junc_score=0.3, line_thresh=0.3, wall_proximity=3,
                 wc_dilate=18, wf_dilate=25,
                 sources=("A", "C"), vote_thresh=0.30, fuse_radius=22):
        super().__init__(scales=scales, hflip=hflip, line_corners=False,
                         junc_score=junc_score, line_thresh=line_thresh,
                         wall_proximity=wall_proximity)
        self.wc_dilate = wc_dilate
        self.wf_dilate = wf_dilate
        self.sources = tuple(sources)
        self.vote_thresh = vote_thresh
        self.fuse_radius = fuse_radius

    def _predict_single(self, rgb) -> dict:
        seg_map = self._segment(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = seg_map.shape

        juncs, jscore, lines, lscore = infer_hawp(
            gray, self._hawp, self.device, line_thresh=self.line_thresh,
            scales=self.scales, hflip=self.hflip)

        wc_bound = label_pair_boundary(seg_map, WALL, CEILING, dilate_k=7)
        wf_bound = label_pair_boundary(seg_map, WALL, FLOOR, dilate_k=7)

        # 소스 A — HAWP junction 을 TC 로 분류한 것만
        junc_corners = classify_junctions(
            juncs, jscore, seg_map, wc_bound, wf_bound,
            score_thresh=self.junc_score, wc_dilate=self.wc_dilate,
            wf_dilate=self.wf_dilate, wall_proximity=self.wall_proximity)
        cands = [{"pt": tuple(map(int, c["pt"])), "source": "A",
                  "conf": float(c.get("score", 0.5))}
                 for c in junc_corners if c["type"] == TC]

        # 소스 C — 천장 경계 폴리라인 꺾임 정점
        runs = ceiling_boundary_runs(seg_map)
        cands += ceiling_polyline_corners(runs, w, h)

        fused = fuse(cands, set(self.sources),
                     vote_thresh=self.vote_thresh, radius=self.fuse_radius)

        # vertices = TC 코너, edges = x 순 인접 연결(천장 아웃라인)
        fused.sort(key=lambda c: c["pt"][0])
        vertices = [{"id": str(uuid.uuid4()),
                     "x": float(c["pt"][0]), "y": float(c["pt"][1]), "z": 0.0}
                    for c in fused]
        edges = [{"start": vertices[i]["id"], "end": vertices[i + 1]["id"]}
                 for i in range(len(vertices) - 1)]
        return {"vertices": vertices, "edges": edges}
