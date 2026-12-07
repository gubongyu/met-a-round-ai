"""MASt3R 추론 — **독립 프로세스 전용** 스크립트 (match / ga 두 모드).

MASt3R 가 벤더링한 dust3r/croco 는 top-level `models` 패키지를 노출한다. 이 서버도
`models` 패키지를 쓰므로 **같은 프로세스에서 import 하면 패키지명이 충돌**한다 —
LINEA(models/single_view_final/linea_worker.py) 와 정확히 같은 전례다. 따라서
MASt3R 는 이 스크립트를 **subprocess 로 격리 실행**하고(client.py 가 spawn),
in-process 로는 절대 import 하지 않는다.

이 스크립트는 sys.path 맨 앞에 vendor 의 mast3r / dust3r / croco 경로를 넣어
croco 의 `models` 패키지가 서버 `models` 를 이기게 한다(croco/models/__init__.py
를 vendor 에 추가해 regular package 로 만들어 path[0] 에서 즉시 승리).

모드:
  --mode match --jobs jobs.json
      jobs.json = {"pairs": [{"images": [pathA, pathB], "out": <npz>}, ...],
                   "size": 512, "subsample": 8}
      쌍마다 npz 저장 {m0, m1 (float32 [N,2] 원본 픽셀), grid_px}.
  --mode ga --images p1 p2 ... --out out.npz --cache_dir <dir>
      sparse global alignment(complete + symmetrize) → npz 저장
      {pts3d, depths, confs, cam2w, intrinsics, true_shapes, focals}.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SERVER_ROOT = Path(__file__).resolve().parents[2]
_VENDOR = SERVER_ROOT / "models" / "vendor" / "mast3r"
# croco → dust3r → mast3r 순으로 앞에 넣어 croco `models` 가 서버 `models` 를 이김.
sys.path.insert(0, str(_VENDOR / "dust3r" / "croco"))
sys.path.insert(0, str(_VENDOR / "dust3r"))
sys.path.insert(0, str(_VENDOR))

from dust3r.inference import inference  # noqa: E402
from mast3r.fast_nn import fast_reciprocal_NNs  # noqa: E402
from mast3r.model import AsymmetricMASt3R  # noqa: E402

CKPT = SERVER_ROOT / "checkpoints" / "mast3r_catmlpdpt_metric"


def proc_size(w: int, h: int, size: int = 512) -> tuple[int, int]:
    """긴 변=size, 양 변 16의 배수 (crop 없는 선형 리사이즈)."""
    scale = size / max(w, h)
    pw = max(16, int(round(w * scale / 16)) * 16)
    ph = max(16, int(round(h * scale / 16)) * 16)
    if w >= h:
        pw = size
    else:
        ph = size
    return pw, ph


def load_view(path, idx, size=512):
    """이미지 → dust3r 정규화(mean=std=0.5) 텐서 뷰 dict + (orig, proc) 크기."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    h0, w0 = bgr.shape[:2]
    pw, ph = proc_size(w0, h0, size)
    rgb = cv2.cvtColor(
        cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    img = (img - 0.5) / 0.5  # dust3r ImgNorm
    return (
        {"img": img[None], "true_shape": np.int32([[ph, pw]]),
         "idx": idx, "instance": str(idx)},
        (w0, h0),
        (pw, ph),
    )


def match_pair(model, va, vb, device, subsample=8, border=3):
    """쌍별 dense matching → (m0, m1) 처리 해상도 픽셀 (border 필터 적용)."""
    out = inference([(va, vb)], model, device, batch_size=1, verbose=False)
    d1 = out["pred1"]["desc"].squeeze(0).detach()
    d2 = out["pred2"]["desc"].squeeze(0).detach()
    m0, m1 = fast_reciprocal_NNs(
        d1, d2, subsample_or_initxy1=subsample, device=device,
        dist="dot", block_size=2 ** 13,
    )
    h1, w1 = va["true_shape"][0]
    h2, w2 = vb["true_shape"][0]
    ok = (
        (m0[:, 0] >= border) & (m0[:, 0] < w1 - border)
        & (m0[:, 1] >= border) & (m0[:, 1] < h1 - border)
        & (m1[:, 0] >= border) & (m1[:, 0] < w2 - border)
        & (m1[:, 1] >= border) & (m1[:, 1] < h2 - border)
    )
    return m0[ok].astype(np.float32), m1[ok].astype(np.float32)


def run_match(args, device):
    """match 모드: jobs.json 의 각 쌍에 대해 매칭 → 원본 픽셀 좌표 npz 저장."""
    spec = json.loads(Path(args.jobs).read_text())
    size = int(spec.get("size", 512))
    subsample = int(spec.get("subsample", 8))
    pairs = spec["pairs"]

    model = AsymmetricMASt3R.from_pretrained(str(CKPT)).to(device).eval()
    for job in pairs:
        pa, pb = job["images"]
        va, (w0i, h0i), (pwi, phi) = load_view(pa, 0, size)
        vb, (w0j, h0j), (pwj, phj) = load_view(pb, 1, size)
        m0, m1 = match_pair(model, va, vb, device, subsample=subsample)
        # 처리 해상도 → 원본 픽셀 역변환 (proc_size 는 crop 없는 선형 리사이즈)
        m0 = m0 * np.float32([w0i / pwi, h0i / phi])
        m1 = m1 * np.float32([w0j / pwj, h0j / phj])
        np.savez_compressed(
            job["out"], m0=m0, m1=m1,
            grid_px=np.float32(subsample * w0i / pwi),
        )
        print(f"[mastr worker] match {Path(pa).name}-{Path(pb).name}: "
              f"{len(m0)} matches -> {job['out']}", flush=True)
    if device.type == "cuda":
        print(f"[mastr worker] vram MB: {round(torch.cuda.max_memory_allocated() / 1e6)}",
              flush=True)


def run_ga(args, device):
    """ga 모드: sparse global alignment(complete+symmetrize) → 기하 npz 저장."""
    from dust3r.utils.image import load_images
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.image_pairs import make_pairs

    img_paths = list(args.images)
    n = len(img_paths)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = AsymmetricMASt3R.from_pretrained(str(CKPT)).to(device).eval()
    ga_imgs = load_images(img_paths, size=args.size, verbose=False)
    # asymmetric 쌍은 GA kinematic chain 에서 KeyError → symmetrize 필수.
    pairs = make_pairs(ga_imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    scene = sparse_global_alignment(
        img_paths, pairs, str(cache_dir), model,
        lr1=0.07, niter1=300, lr2=0.01, niter2=300,
        device=device, opt_depth=True,
    )

    focals = scene.get_focals().detach().cpu().numpy().astype(np.float32)  # [N] GA-space
    cam2w = scene.get_im_poses().detach().cpu().numpy().astype(np.float32)  # [N,4,4] C2W
    intr = np.stack([K.detach().cpu().numpy() for K in scene.intrinsics]).astype(np.float32)
    pts3d, depths, confs = scene.get_dense_pts3d(clean_depth=True)
    # true grid (H,W) per view — dense pts 는 flat, grid 로 reshape.
    grids = [(int(im["true_shape"][0][0]), int(im["true_shape"][0][1])) for im in ga_imgs]
    pts3d = [p.detach().cpu().numpy().reshape(gh, gw, 3)
             for p, (gh, gw) in zip(pts3d, grids)]
    depths = [d.detach().cpu().numpy().reshape(gh, gw)
              for d, (gh, gw) in zip(depths, grids)]
    confs = [c.detach().cpu().numpy().reshape(gh, gw)
             for c, (gh, gw) in zip(confs, grids)]
    true_shapes = np.asarray(grids, np.int32)  # [N,2] (H,W)

    dump = {
        "cam2w": cam2w,
        "intrinsics": intr,
        "focals": focals,
        "true_shapes": true_shapes,
    }
    uniform = len(set(grids)) == 1
    if uniform:
        dump["pts3d"] = np.stack(pts3d).astype(np.float32)      # [N,H,W,3]
        dump["depths"] = np.stack(depths).astype(np.float32)    # [N,H,W]
        dump["confs"] = np.stack(confs).astype(np.float32)      # [N,H,W]
    else:
        # 뷰별 grid 가 다르면 object array 로 저장 (adapter 가 개별 reshape).
        dump["pts3d"] = np.array([p.astype(np.float32) for p in pts3d], dtype=object)
        dump["depths"] = np.array([d.astype(np.float32) for d in depths], dtype=object)
        dump["confs"] = np.array([c.astype(np.float32) for c in confs], dtype=object)
    np.savez_compressed(args.out, **dump)
    print(f"[mastr worker] ga n={n} uniform_grid={uniform} grids={grids} -> {args.out}",
          flush=True)
    if device.type == "cuda":
        print(f"[mastr worker] vram MB: {round(torch.cuda.max_memory_allocated() / 1e6)}",
              flush=True)


def main():
    ap = argparse.ArgumentParser(description="MASt3R subprocess worker (match / ga)")
    ap.add_argument("--mode", choices=["match", "ga"], required=True)
    ap.add_argument("--jobs", help="match 모드: pairs+size+subsample JSON")
    ap.add_argument("--images", nargs="+", help="ga 모드: 입력 이미지 경로")
    ap.add_argument("--out", help="ga 모드: 출력 npz 경로")
    ap.add_argument("--cache_dir", help="ga 모드: sparse GA 캐시 디렉토리")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--cpu", action="store_true", help="CPU 강제")
    args = ap.parse_args()

    device = torch.device(
        "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.mode == "match":
        if not args.jobs:
            ap.error("--mode match 는 --jobs 필요")
        run_match(args, device)
    else:
        if not (args.images and args.out and args.cache_dir):
            ap.error("--mode ga 는 --images/--out/--cache_dir 필요")
        run_ga(args, device)


if __name__ == "__main__":
    main()
