"""Depth Pro metric 앵커 — DA3 상대좌표 → 미터 스칼라 (opt-in).

연구 `room3d_strategy.py` 확정 방식 이식:
  scale = median_뷰( median( DepthPro_metric_depth / DA3_상대_depth ) )   [구조 픽셀만]
DA3/VGGT 는 up-to-scale 이라, 각 뷰에서 Depth Pro 절대 depth 와의 픽셀별 비율 median 을
뷰 간 median 한 스칼라를 좌표·높이에 곱하면 미터가 된다. **F1/shape 불변**(후처리 배율).

한계: 절대값은 EXIF 초점 좋은 방만 신뢰 · 스크린샷 등 focal bias 면 **±20%(줄자 GT 대기)**.
그래서 기본 off(`DA3_METRIC`), meta 에 scale·주의문을 함께 실어 다운스트림이 오해 없게 한다.
Depth Pro 는 HF `apple/DepthPro-hf` 로 로드 — 로컬 가중치 불필요(DA3/Mask2Former 와 동일).
"""
from __future__ import annotations

import numpy as np

from models.vggt_recon.seg import L_CEIL, L_FLOOR, L_WALL

METRIC_NOTE = (
    "DA3 relative→meters via Depth Pro depth-ratio scale. Absolute values trustworthy only for "
    "good-EXIF captures; screenshots/focal-bias ±20% pending tape-measure GT. F1/shape unaffected."
)


# ── 순수 스케일 산출 (단위 테스트 가능) ──────────────────────────────────
def view_scale_ratio(
    da3_depth: np.ndarray, metric_depth: np.ndarray, seg_local: np.ndarray, min_pts: int = 500
) -> float | None:
    """동일 (H,W) 의 DA3 depth · Depth Pro metric depth · seg(local) → median(metric/da3).

    구조(wall/floor/ceil)·유효 depth 픽셀만. 유효 픽셀 < min_pts 면 None(이 뷰 제외)."""
    m = (
        np.isin(seg_local, [L_WALL, L_FLOOR, L_CEIL])
        & np.isfinite(da3_depth)
        & (da3_depth > 1e-3)
        & (metric_depth > 1e-3)
    )
    if int(m.sum()) < min_pts:
        return None
    return float(np.median(metric_depth[m] / da3_depth[m]))


def median_scale(ratios: list[float | None]) -> float:
    """뷰별 비율 → 전체 median 스칼라. 유효 뷰 없으면 1.0(=미적용)."""
    r = [x for x in ratios if x is not None]
    return float(np.median(r)) if r else 1.0


# ── Depth Pro 모델 (HF, 로컬 가중치 불필요) ──────────────────────────────
def load_depthpro(device, fp16: bool = True):
    """apple/DepthPro-hf 로드 → (processor, model, dtype)."""
    import torch
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor

    dtype = torch.float16 if (fp16 and str(device) != "cpu") else torch.float32
    proc = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = (
        DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", torch_dtype=dtype)
        .to(device)
        .eval()
    )
    return proc, model, dtype


def infer_metric_depth(proc, model, dtype, rgb: np.ndarray, device) -> np.ndarray:
    """RGB uint8 (H0,W0,3) → metric depth (meters) (H0,W0) float32. CUDA OOM 시 CPU 폴백."""
    import torch

    h, w = rgb.shape[:2]
    inputs = proc(images=rgb, return_tensors="pt")
    inputs = {
        k: (v.to(device, dtype) if v.is_floating_point() else v.to(device))
        for k, v in inputs.items()
    }
    try:
        with torch.no_grad():
            out = model(**inputs)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        model = model.to("cpu").float()
        inputs = {
            k: (v.to("cpu").float() if v.dtype != torch.long else v.to("cpu"))
            for k, v in inputs.items()
        }
        with torch.no_grad():
            out = model(**inputs)
    post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
    return post["predicted_depth"].detach().float().cpu().numpy().astype(np.float32)
