"""VGGT 멀티뷰 forward — N뷰 이미지 → 카메라(extr,intr) + 공통좌표 pointmap.

`~/cv-to-3d-reconstruction`의 vggt_corners.run_vggt 를 이식. VGGT-1B 가중치는
HuggingFace(`facebook/VGGT-1B`)에서 로드한다(로컬 checkpoints 불필요).
"""
import functools
from typing import Any

import numpy as np


def _chunk_point_head(model: Any, frames_chunk_size: int = 1) -> None:
    """VGGT point_head(DPT)를 프레임 청킹으로 강제 — activation peak 를 뷰 수와 무관하게 유계로.

    VGGT.forward 는 point_head 를 frames_chunk_size 인자 없이 호출해 기본값 8(≥N)로
    전뷰를 한 번에 처리한다 — 뷰 5+ 면 고해상도 DPT activation 이 8GB peak 를 넘겨 OOM
    (CLAUDE.md VGGT OOM). 프레임은 서로 독립이라 청킹은 결과 불변, peak 메모리만 절감한다.
    """
    model.point_head.forward = functools.partial(
        model.point_head.forward, frames_chunk_size=frames_chunk_size
    )


def run_vggt(paths: list[str]) -> dict[str, Any]:
    """이미지 경로 N개 → dict.

    반환 키:
      images        (N,H,W,3) uint8 RGB — VGGT 처리해상도(518px 폭)로 전처리된 뷰
      world_points  (N,H,W,3) float32 — 공통 metric 좌표계 dense pointmap
      conf          (N,H,W)   float32 또는 None — pointmap 신뢰도
      extr          (N,3,4)   float32 — cam-from-world [R|t]
      intr          (N,3,3)   float32 — per-view K
      HW            (H, W)
    """
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    # 이 파이프라인은 world_points(point_head) + pose_enc(camera_head) 만 사용한다.
    # VGGT.forward 는 기본적으로 depth_head 도 무조건 계산하는데, depth 는 버려지면서도
    # 별도 DPT head 의 고해상도 activation peak 를 더해 8GB 카드에서 OOM 을 유발한다.
    # depth_head/track_head 를 제거하면 4뷰 peak 가 ~7.5GB→~7.0GB 로 내려가 8GB 안에 든다
    # (track_head 는 query_points 없이는 실행되지 않지만 파라미터 메모리를 점유하므로 함께 제거).
    model.depth_head = None
    model.track_head = None
    # point_head(DPT)는 기본 frames_chunk_size=8 로 전뷰를 한 번에 처리한다 — 뷰 5+ 면
    # activation peak 가 8GB 를 넘겨 OOM. 1뷰씩 청킹해 뷰 수와 무관하게 peak 를 유계로 만든다.
    _chunk_point_head(model, frames_chunk_size=1)
    images = load_and_preprocess_images(paths).to(device)  # (N,3,H,W)
    N, _, H, W = images.shape
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=dtype):
                pred = model(images)
        else:
            pred = model(images)

    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (H, W))
    conf_t = pred.get("world_points_conf")
    out = {
        "images": (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).astype(np.uint8),
        "world_points": pred["world_points"][0].float().cpu().numpy(),  # (N,H,W,3)
        "conf": (conf_t[0].float().cpu().numpy() if conf_t is not None else None),
        "extr": extr[0].float().cpu().numpy(),  # (N,3,4)
        "intr": intr[0].float().cpu().numpy(),  # (N,3,3)
        "HW": (H, W),
    }
    # VGGT(~6GB)는 즉시 해제 — 이어지는 Mask2Former seg 와의 8GB GPU 동시상주 OOM 회피.
    del model, images, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
