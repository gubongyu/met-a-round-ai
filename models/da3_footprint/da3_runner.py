"""DA3 멀티뷰 forward — N뷰 이미지 → depth/conf + 카메라(extr,intr).

Depth-Anything-3 (`depth-anything/DA3-BASE`) 가중치는 HuggingFace 에서 지연 로드,
forward 후 즉시 해제한다(VRAM peak ~1.4GB — Mask2Former 와 공존 가능). world_points 는
여기서 만들지 않는다 — geometry.unproject_to_world 가 담당(연구 da3_backbone 과 동일 분리).
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def run_da3(
    images: list[np.ndarray], model_name: str = "DA3-BASE"
) -> dict[str, Any]:
    """RGB uint8 ndarray N개 → DA3 예측 dict.

    반환 키:
      depth  (N,h,w) float32 — DA3 내부 grid
      conf   (N,h,w) float32
      extr   (N,3,4) float32 — cam-from-world [R|t]
      intr   (N,3,3) float32 — DA3 grid 프레임 K
      HW     (h, w)
    """
    import torch
    from depth_anything_3.api import DepthAnything3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, rgb in enumerate(images):
            fp = Path(td) / f"view_{i:03d}.png"
            Image.fromarray(rgb).save(fp)
            paths.append(str(fp))
        model = DepthAnything3.from_pretrained(f"depth-anything/{model_name}").to(device)
        model.eval()
        with torch.no_grad():
            pred = model.inference(paths)
        depth = np.asarray(pred.depth, np.float32)      # (N,h,w)
        conf = np.asarray(pred.conf, np.float32)        # (N,h,w)
        extr = np.asarray(pred.extrinsics, np.float32)  # (N,3,4) w2c
        intr = np.asarray(pred.intrinsics, np.float32)  # (N,3,3) DA3 grid 프레임
        del model, pred
        if device == "cuda":
            torch.cuda.empty_cache()
    N, H, W = depth.shape
    return {"depth": depth, "conf": conf, "extr": extr, "intr": intr, "HW": (H, W)}
