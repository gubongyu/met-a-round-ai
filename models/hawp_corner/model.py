"""HawpCornerModel — Mask2Former seg + HAWP TTA 기반 단일이미지 코너 검출 래퍼.

Mock 계열과 동일한 교체 인터페이스:
    load(hawp_ckpt, seg_dir, device) ;  predict_batch(list[RGB]) -> list[dict]

검출 파이프라인:
  1. Mask2Former(ADE20K) → wall/floor/ceiling mask
  2. HAWPv3 wireframe parser (멀티스케일 + hflip TTA) → junction + line
  3. junction → TC/BC 코너 분류 (semantic boundary + Y-prior)
  4. line∩boundary 코너 복원 (near-vertical × near-horizontal 교차)
  5. 코너 = vertices, 같은 구조선 위 인접 코너 연결 = edges

좌표계: Phase 1 은 이미지별 2D 분석이므로 z=0.0 (실 3D 는 Phase 2 registration).
"""

import uuid

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from . import _vendor  # noqa: F401  — import 시 vendor/hawp 를 sys.path 에 등록
from .corners import classify_junctions, corners_from_lines
from .geometry import cluster_corners, label_pair_boundary
from .inference import infer_hawp
from .labels import CEILING, FLOOR, WALL
from .wireframe import build_edges


class HawpCornerModel:
    """Mask2Former + HAWP 기반 단일이미지 코너 검출기.

    기본 동작점은 실험의 recall-강화 운영점(멀티스케일+hflip TTA + line corners).
    """

    def __init__(self, scales=(512, 768, 1024), hflip=True, line_corners=True,
                 junc_score=0.3, line_thresh=0.3, wall_proximity=3):
        self.scales = tuple(scales)
        self.hflip = hflip
        self.line_corners = line_corners
        self.junc_score = junc_score
        self.line_thresh = line_thresh
        self.wall_proximity = wall_proximity
        self.device = None
        self._seg_proc = None
        self._seg_model = None
        self._hawp = None

    # ── 로딩 ────────────────────────────────────────────────────────────
    def load(self, hawp_ckpt: str, seg_dir: str, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._seg_proc = AutoImageProcessor.from_pretrained(seg_dir)
        self._seg_model = (Mask2FormerForUniversalSegmentation
                           .from_pretrained(seg_dir).to(self.device).eval())
        self._hawp = self._setup_hawp(hawp_ckpt, self.device)

    @staticmethod
    def _setup_hawp(ckpt: str, device: torch.device):
        from hawp.fsl.config import cfg as model_config
        from hawp.ssl.models import MODELS

        model_config.merge_from_file(str(_vendor.HAWP_CONFIG))
        model = MODELS["HAWP"](model_config, gray_scale=True)
        state_dict = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        return model.eval().to(device)

    # ── 추론 ────────────────────────────────────────────────────────────
    def _segment(self, rgb: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(rgb)
        inputs = self._seg_proc(images=pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._seg_model(**inputs)
        seg = self._seg_proc.post_process_semantic_segmentation(
            outputs, target_sizes=[pil.size[::-1]])[0]
        return seg.cpu().numpy()

    def _predict_single(self, rgb: np.ndarray) -> dict:
        seg_map = self._segment(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        juncs, jscore, lines, lscore = infer_hawp(
            gray, self._hawp, self.device, line_thresh=self.line_thresh,
            scales=self.scales, hflip=self.hflip)

        wc_bound = label_pair_boundary(seg_map, WALL, CEILING, dilate_k=7)
        wf_bound = label_pair_boundary(seg_map, WALL, FLOOR, dilate_k=7)

        corners = classify_junctions(
            juncs, jscore, seg_map, wc_bound, wf_bound,
            score_thresh=self.junc_score, wall_proximity=self.wall_proximity)
        if self.line_corners:
            rec = corners_from_lines(
                lines, lscore, seg_map, wc_bound, wf_bound,
                line_thresh=self.line_thresh, wall_proximity=self.wall_proximity)
            corners = cluster_corners(corners + rec, radius=20)

        edge_pairs = build_edges(corners, lines, lscore, line_thresh=self.line_thresh)

        vertices = [{"id": str(uuid.uuid4()),
                     "x": float(c["pt"][0]), "y": float(c["pt"][1]), "z": 0.0}
                    for c in corners]
        edges = [{"start": vertices[i]["id"], "end": vertices[j]["id"]}
                 for (i, j) in edge_pairs]
        return {"vertices": vertices, "edges": edges}

    def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._hawp is None or self._seg_model is None:
            raise RuntimeError("모델이 로드되지 않았습니다. load()를 먼저 호출하세요.")
        return [self._predict_single(img) for img in images]
