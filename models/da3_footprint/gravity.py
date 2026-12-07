"""GeoCalib 중력 추정 래퍼 — 뷰별 카메라-프레임 중력 벡터.

`~/cv-to-3d-reconstruction`의 nh_*.py GeoCalib 사용 이식. RGB 이미지마다 중력 벡터
(카메라 프레임)를 얻는다. geometry.world_up_from_gravity 가 이를 world up 으로 합친다.
GeoCalib 가중치는 지연 로드 후 즉시 해제(작아서 seg 와 공존 무해).
"""
from __future__ import annotations

import numpy as np


def estimate_gravity(images: list[np.ndarray]) -> list[np.ndarray]:
    """RGB uint8 ndarray N개 → 뷰별 카메라-프레임 중력 벡터 [np.ndarray(3,), ...]."""
    import torch
    from geocalib import GeoCalib

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gk = GeoCalib().to(device)
    grav: list[np.ndarray] = []
    with torch.no_grad():
        for rgb in images:
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
            out = gk.calibrate(t)
            grav.append(out["gravity"].vec3d[0].detach().cpu().numpy())
    del gk
    if device == "cuda":
        torch.cuda.empty_cache()
    return grav
