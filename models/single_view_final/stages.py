"""단일뷰 최종 전략의 무거운 추론 스테이지 — 로드→추론→해제 (8GB VRAM 예산).

각 함수는 자체적으로 모델을 로드하고 결과만 남기고 해제한다. 요청당 비용은 크지만
상주 메모리가 0 — 서버의 '미상주' 운영 방침(CLAUDE.md Known Issues)과 일치한다.

출처: cv-to-3d-reconstruction experiment/09_room_structure/{room_structure,tc_boost}.py 의
stage_* 함수들 (캐시 제거, 요청 단위 실행으로 재구성).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

_VENDOR = Path(__file__).resolve().parents[1] / "vendor"


def run_depth(rgb: np.ndarray, checkpoint: str, device) -> np.ndarray:
    """DAV2 vitl disparity + bilateral smoothing (room_structure.stage_base 와 동일)."""
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from depth_anything_v2.dpt import DepthAnythingV2

    cfg = {"encoder": "vitl", "features": 256,
           "out_channels": [256, 512, 1024, 1024]}
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(device).eval()
    try:
        with torch.no_grad():
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # infer_image 는 BGR 가정
            depth = model.infer_image(bgr)
    finally:
        del model
        torch.cuda.empty_cache()
    return cv2.bilateralFilter(depth.astype(np.float32), d=9,
                               sigmaColor=0.05, sigmaSpace=20)


def run_normal(rgb: np.ndarray, device) -> np.ndarray:
    """NormalBae 법선 맵 → 단위벡터 float32 (H,W,3). 입력 해상도로 리사이즈."""
    from controlnet_aux import NormalBaeDetector
    from PIL import Image

    model = NormalBaeDetector.from_pretrained("lllyasviel/Annotators").to(device)
    try:
        h, w = rgb.shape[:2]
        arr = np.array(model(Image.fromarray(rgb)))
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    finally:
        del model
        torch.cuda.empty_cache()
    nrm = arr.astype(np.float32) / 127.5 - 1.0
    return nrm / (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-9)


def run_geocalib(rgb: np.ndarray, device) -> dict:
    """GeoCalib → {"f","K","gravity","roll_deg","pitch_deg"} (room_structure.stage_geocalib)."""
    from geocalib import GeoCalib

    gc = GeoCalib().to(device)
    try:
        ten = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
        res = gc.calibrate(ten)
        cam, grav = res["camera"], res["gravity"]
        return {"f": float(cam.f[0, 0]), "K": cam.K[0].tolist(),
                "gravity": grav.vec3d[0].tolist(),
                "roll_deg": float(torch.rad2deg(grav.roll)),
                "pitch_deg": float(torch.rad2deg(grav.pitch))}
    finally:
        del gc
        torch.cuda.empty_cache()


def run_linea(rgbs: list[np.ndarray], weights: str,
              thresh: float = 0.40) -> list[tuple[np.ndarray, np.ndarray]]:
    """LINEA subprocess 배치 추론 → [(lines Nx4, scores N)] (thresh 필터 적용)."""
    worker = Path(__file__).with_name("linea_worker.py")
    out = []
    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for i, rgb in enumerate(rgbs):
            img_p = Path(td) / f"{i}.png"
            cv2.imwrite(str(img_p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            jobs.append({"image": str(img_p), "out": str(Path(td) / f"{i}.npz")})
        jobs_p = Path(td) / "jobs.json"
        jobs_p.write_text(json.dumps(jobs))
        proc = subprocess.run(
            [sys.executable, str(worker), "--jobs", str(jobs_p),
             "--weights", weights],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"LINEA worker 실패 (rc={proc.returncode})\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )
        for job in jobs:
            d = np.load(job["out"])
            keep = d["scores"] >= thresh
            out.append((d["lines"][keep], d["scores"][keep]))
    return out
