"""Mask2Former(ADE20K) 분할 → 로컬 구조 라벨(VOID/WALL/FLOOR/CEILING).

`~/cv-to-3d-reconstruction`의 occlusion_fill_structural 의 seg 헬퍼를 이식.
ADE20K 라벨 상수는 단일 출처 `models/hawp_corner/labels.py` 를 재사용한다.
"""

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from models.hawp_corner.labels import CEILING, FLOOR, WALL

# 내부 단일 라벨 코드 (0 = VOID)
VOID, L_WALL, L_FLOOR, L_CEIL = 0, 1, 2, 3
_ADE_TO_LOCAL = {WALL: L_WALL, FLOOR: L_FLOOR, CEILING: L_CEIL}


def setup_seg_model(model_path: str, device: torch.device):
    processor = AutoImageProcessor.from_pretrained(str(model_path))
    model = (
        Mask2FormerForUniversalSegmentation.from_pretrained(str(model_path))
        .to(device)
        .eval()
    )
    return processor, model


def segment(image_pil: Image.Image, processor, model, device) -> np.ndarray:
    """PIL RGB → ADE20K semantic seg map (int32 H×W)."""
    with torch.no_grad():
        inputs = processor(images=image_pil, return_tensors="pt").to(device)
        outputs = model(**inputs)
        seg_map = processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image_pil.size[::-1]]
        )[0].cpu().numpy()
    return seg_map.astype(np.int32)


def to_local_labels(seg_map: np.ndarray) -> np.ndarray:
    """ADE20K seg → {VOID, L_WALL, L_FLOOR, L_CEIL} 로컬 라벨맵."""
    local = np.zeros_like(seg_map, dtype=np.uint8)
    for ade, loc in _ADE_TO_LOCAL.items():
        local[seg_map == ade] = loc
    return local
