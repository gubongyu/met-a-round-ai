"""3D 코너 뷰별 투영 단위 테스트 (GPU 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.vggt_recon.projection import project_corners_to_views

_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_C = np.array([2.0, -5.0, 1.25])
EXTR = np.hstack([_R, (-_R @ _C).reshape(3, 1)])[None]          # (1,3,4)
INTR = np.array([[[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]])  # (1,3,3)


def test_visible_corner_projected_and_scaled():
    verts = [{"id": "v1", "x": 0.0, "y": 0.0, "z": 0.0}]
    views = project_corners_to_views(verts, EXTR, INTR, (480, 640), [(960, 1280)])
    assert len(views) == 1
    pv = views[0]
    assert pv["image_index"] == 0 and pv["vertex_id"] == "v1"
    # proc (u=120, v=365) → 원본 2배 스케일
    assert pv["x"] == 240.0 and pv["y"] == 730.0


def test_behind_camera_and_out_of_frame_gated():
    verts = [
        {"id": "behind", "x": 2.0, "y": -10.0, "z": 1.25},   # 카메라 뒤
        {"id": "off", "x": 100.0, "y": 1.0, "z": 0.0},        # 프레임 밖
    ]
    views = project_corners_to_views(verts, EXTR, INTR, (480, 640), [(480, 640)])
    assert views == []
