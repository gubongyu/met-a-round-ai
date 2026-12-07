"""MASt3R 전략 GPU e2e 스모크 — 서버 기동 없이 모델 직접 호출.

두 신규 경로를 실사진(room1 4장)으로 완주 검증한다:
  - hybrid_prune: HybridConsensusModel(match_prune=True) — 전략 B (MASt3R match-prune)
  - hybrid_mastr: MastrHybridModel                       — 전략 A (MASt3R GA 백본)

계약 dict(vertices/edges/views/meta) 키·참조 무결성을 assert 하고, GPU peak /
wall time / 검출 카운트를 출력한다. assert 실패 시 nonzero exit.

실행: poetry run python scripts/smoke_mastr_strategies.py [--strategy both] [--max_views 4]
기준 (연구 room1): 천장고 ~2.2m (mastr GA 미터), hybrid GPU peak ~883MB(VGGT),
     MASt3R GA subprocess peak ~2.9GB.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

EXP = Path.home() / "cv-to-3d-reconstruction"
ROOM1 = EXP / "data/real_rooms/room1"
HAWP_CKPT = "checkpoints/hawpv3-imagenet-03a84.pth"
SEG_DIR = "checkpoints/mask2former"


def load_images(max_views: int) -> list[np.ndarray]:
    """room1 jpg 를 RGB uint8 로 로드 (서버 계약 = RGB)."""
    paths = sorted(ROOM1.glob("*.jpg"))[:max_views]
    if not paths:
        sys.exit(f"[FAIL] 테스트 이미지 없음: {ROOM1}")
    imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths]
    print(f"로드 {len(imgs)}장 ({imgs[0].shape[1]}×{imgs[0].shape[0]}): "
          f"{[p.name for p in paths]}")
    return imgs


def gpu_peak_mb() -> float:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def reset_gpu_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def assert_contract(out: dict, label: str) -> tuple[int, int, int]:
    """계약 키 + views[].vertex_id → vertex 참조 무결성 검증. (nV, nE, nViews) 반환."""
    for key in ("vertices", "edges", "views", "meta"):
        if key not in out:
            sys.exit(f"[FAIL {label}] 계약 키 누락: {key!r}")
    vids = {v["id"] for v in out["vertices"]}
    for vw in out["views"]:
        if vw["vertex_id"] not in vids:
            sys.exit(f"[FAIL {label}] views[].vertex_id 가 vertex 로 안 풀림: "
                     f"{vw['vertex_id']!r}")
    return len(out["vertices"]), len(out["edges"]), len(out["views"])


def print_result(label: str, out: dict, peak: float, dt: float) -> tuple[int, int, int]:
    nV, nE, nViews = assert_contract(out, label)
    print(f"  [{label}] vertices={nV} edges={nE} views={nViews}  "
          f"GPU peak={peak:.0f}MB  wall={dt:.1f}s")
    return nV, nE, nViews


def run_hybrid_prune(images: list[np.ndarray]) -> None:
    from models.hybrid_consensus.model import HybridConsensusModel

    print("\n=== hybrid_prune (전략 B: match_prune=True) ===")
    reset_gpu_peak()
    m = HybridConsensusModel(match_prune=True)
    m.load(HAWP_CKPT, SEG_DIR)
    t0 = time.time()
    out_on = m.reconstruct(images)
    dt_on = time.time() - t0
    peak_on = gpu_peak_mb()
    nV_on, _, nViews_on = print_result("prune=ON", out_on, peak_on, dt_on)

    # match_prune=False 로 1회 — 검출 카운트 차 (실사진 prune-harmless 기대).
    print("  (대조: match_prune=False)")
    reset_gpu_peak()
    m2 = HybridConsensusModel(match_prune=False)
    m2.load(HAWP_CKPT, SEG_DIR)
    t0 = time.time()
    out_off = m2.reconstruct(images)
    dt_off = time.time() - t0
    nV_off, _, nViews_off = print_result("prune=OFF", out_off, gpu_peak_mb(), dt_off)

    print(f"  → prune diff: vertices {nV_off}→{nV_on} (Δ{nV_on - nV_off}), "
          f"views {nViews_off}→{nViews_on} (Δ{nViews_on - nViews_off})")
    print("    (실사진은 prune-harmless — 동일하거나 근사 기대)")


def run_hybrid_mastr(images: list[np.ndarray]) -> None:
    from models.mastr_recon.model import MastrHybridModel

    print("\n=== hybrid_mastr (전략 A: MASt3R GA 백본) ===")
    reset_gpu_peak()
    m = MastrHybridModel()
    m.load(HAWP_CKPT, SEG_DIR)
    t0 = time.time()
    out = m.reconstruct(images)
    dt = time.time() - t0
    peak = gpu_peak_mb()
    print_result("mastr", out, peak, dt)

    meta = out["meta"]
    metric = (meta or {}).get("metric")
    if metric is None:
        sys.exit("[FAIL mastr] meta.metric 블록 누락 (GA 미터 스케일 계약)")
    if metric.get("scale_source") != "mastr_ga_metric":
        sys.exit(f"[FAIL mastr] scale_source != 'mastr_ga_metric': "
                 f"{metric.get('scale_source')!r}")
    print(f"  scale_source={metric['scale_source']} unit={metric.get('unit')}")

    ceil_h = metric.get("ceiling_height_m")
    if ceil_h is not None:
        ok = 2.0 <= ceil_h <= 2.4
        print(f"  ceiling_height_m={ceil_h} (기대 ~2.2m ±0.2 → "
              f"{'OK' if ok else 'OUT OF RANGE — 보고'})")
    else:
        print("  ceiling_height_m=None (천장 점/적합 부족 — 계약상 허용)")

    zs = [v["z"] for v in out["vertices"]]
    if zs:
        print(f"  vertex z-range: [{min(zs):.3f}, {max(zs):.3f}] (미터)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["hybrid_prune", "hybrid_mastr", "both"],
                    default="both")
    ap.add_argument("--max_views", type=int, default=4)
    args = ap.parse_args()

    images = load_images(args.max_views)

    if args.strategy in ("hybrid_prune", "both"):
        run_hybrid_prune(images)
    if args.strategy in ("hybrid_mastr", "both"):
        run_hybrid_mastr(images)

    print("\n[OK] 스모크 완주 — 계약 검증 통과.")


if __name__ == "__main__":
    main()
