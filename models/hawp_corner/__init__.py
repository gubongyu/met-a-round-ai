"""HawpCornerModel 패키지 — 단일 RGB 이미지에서 방의 구조 코너 검출.

방의 구조 코너(TC = wall-ceiling, BC = wall-floor junction)를 검출해
layout dict(vertices / edges)로 반환한다. cv-to-3d-reconstruction 실험의
recall-강화 HAWP 경로를 이식한 것.

반환 형식 (이미지 1장당):
  {
    "vertices": [{"id": str(UUID), "x": float, "y": float, "z": 0.0}, ...],
    "edges":    [{"start": str(UUID), "end": str(UUID)}, ...]
  }

서브모듈 (기능별 분리):
  labels     — ADE20K 라벨 상수 (WALL/FLOOR/CEILING)
  geometry   — 순수 기하 헬퍼 (경계/교차/클러스터링/각도)
  inference  — HAWP 멀티스케일+hflip TTA 추론
  corners    — junction/line → TC/BC 코너 분류·복원
  wireframe  — 코너 → edge 와이어프레임
  model      — HawpCornerModel 오케스트레이션

공개 API 는 기존 단일 모듈(models.hawp_corner)과 호환된다.
"""

from .corners import classify_junctions, corners_from_lines
from .geometry import (
    cluster_corners,
    has_vertical_support,
    label_pair_boundary,
    line_intersection,
    near_segment,
    seg_angle_deg,
)
from .inference import infer_hawp
from .labels import CEILING, FLOOR, STRUCTURAL_LABELS, WALL
from .model import HawpCornerModel
from .wireframe import build_edges

__all__ = [
    # 라벨
    "WALL", "FLOOR", "CEILING", "STRUCTURAL_LABELS",
    # 기하
    "label_pair_boundary", "line_intersection", "cluster_corners",
    "seg_angle_deg", "near_segment", "has_vertical_support",
    # 추론
    "infer_hawp",
    # 코너 분류
    "classify_junctions", "corners_from_lines",
    # 와이어프레임
    "build_edges",
    # 모델
    "HawpCornerModel",
]
