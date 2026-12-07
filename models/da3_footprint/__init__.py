"""da3_footprint — DA3 멀티뷰 top-down footprint 코너 (Phase 2 정합).

공개 API:
  Da3FootprintModel — load(seg_dir) → reconstruct(list[RGB ndarray]) → layout dict
  기하 헬퍼(단위 테스트용): normal_hough / extract_wall_segments / merge_span /
  close_footprint / unproject_to_world / world_up_from_gravity / horizontal_basis
"""
from .closure import close_footprint
from .geometry import (
    grid_normals,
    horizontal_basis,
    unproject_to_world,
    world_up_from_gravity,
)
from .merge import merge_span
from .model import Da3FootprintModel
from .walls import extract_wall_segments, normal_hough, ransac_manhattan

__all__ = [
    "Da3FootprintModel",
    "normal_hough",
    "ransac_manhattan",
    "extract_wall_segments",
    "merge_span",
    "close_footprint",
    "unproject_to_world",
    "world_up_from_gravity",
    "horizontal_basis",
    "grid_normals",
]
