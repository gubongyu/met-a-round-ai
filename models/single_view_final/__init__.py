"""단일뷰 최종 구조 코너 검출 (real F1 0.623) — cv-to-3d-reconstruction 이식.

순수 기하(gravity/fusion)·후보 생성(candidates)·오케스트레이션(model)을 재노출한다.
"""

from .candidates import (
    add_gravity_bc,
    build_bc_candidates,
    build_tc_candidates,
    build_walls,
    walledge_ceiling_corners,
)
from .fusion import (
    BC,
    BC_SRC_WEIGHT,
    FUSE_RADIUS,
    K_BONUS,
    RING_MIN_FRAC,
    RING_NSAMP,
    RING_RADII,
    RING_TOL_DEG,
    TC,
    TC_SRC_WEIGHT,
    V_BONUS,
    fuse_tc,
    fuse_type,
    ring_check,
)
from .gravity import (
    fit_floor_disparity_plane,
    gravity_dir2d,
    gravity_drop_bc,
)
from .model import SingleViewFinalModel

__all__ = [
    "SingleViewFinalModel",
    "BC",
    "BC_SRC_WEIGHT",
    "FUSE_RADIUS",
    "K_BONUS",
    "RING_MIN_FRAC",
    "RING_NSAMP",
    "RING_RADII",
    "RING_TOL_DEG",
    "TC",
    "TC_SRC_WEIGHT",
    "V_BONUS",
    "fuse_tc",
    "fuse_type",
    "ring_check",
    "fit_floor_disparity_plane",
    "gravity_dir2d",
    "gravity_drop_bc",
    "add_gravity_bc",
    "build_bc_candidates",
    "build_tc_candidates",
    "build_walls",
    "walledge_ceiling_corners",
]
