"""tcmax_corner — 단일이미지 TC(천장-벽) 코너 검출 (multi-cue fusion).

`cv-to-3d-reconstruction` 실험의 tc_max(real TC F1 0.533) 운영점 이식.
HAWP junction(소스 A) + 천장 경계 폴리라인(소스 C)을 가중 투표로 융합.
models/hawp_corner 의 HAWP·seg·geometry 빌딩블록을 재사용한다 (depth 불필요).
"""

from .ceiling import ceiling_boundary_runs, ceiling_polyline_corners
from .fusion import SRC_WEIGHT, TC, fuse
from .model import TcMaxCornerModel

__all__ = [
    "TcMaxCornerModel",
    "ceiling_boundary_runs",
    "ceiling_polyline_corners",
    "fuse",
    "SRC_WEIGHT",
    "TC",
]
