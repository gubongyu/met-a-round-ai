"""MASt3R subprocess 호출 헬퍼 — 서버 인프로세스에서 import 가능 (mast3r import 없음).

worker.py 를 별도 프로세스로 spawn 해 match / ga 결과를 npz 로 받아온다.
서버 `models` 패키지와 croco `models` 충돌을 프로세스 격리로 우회한다
(stages.run_linea 패턴 — 실패 시 rc/stderr 로 RuntimeError).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

_WORKER = Path(__file__).with_name("worker.py")


def _run_worker(cmd: list[str]) -> None:
    """worker subprocess 실행, 실패 시 rc/stderr 로 RuntimeError."""
    # UTF-8 강제 디코드: worker stderr 는 한글/비ASCII 를 포함할 수 있는데
    # text=True 는 로케일 기본 코덱(WSL2 는 ASCII)으로 디코드해 UnicodeDecodeError
    # 로 실제 worker 오류를 가린다. errors="replace" 로 진단 메시지를 보존한다.
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"MASt3R worker 실패 (rc={proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )


def _write_pngs(images: list[np.ndarray], td: Path) -> list[Path]:
    """RGB uint8 ndarray 목록을 임시 PNG(BGR 저장)로 기록."""
    paths = []
    for i, rgb in enumerate(images):
        p = td / f"{i}.png"
        cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        paths.append(p)
    return paths


def run_match_pairs(
    images: list[np.ndarray],
    pairs: list[tuple[int, int]],
    size: int = 512,
    subsample: int = 8,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]]:
    """뷰 쌍별 MASt3R 매칭 → {(i,j): (m0, m1 원본픽셀 float32 [N,2], grid_px)}.

    images: RGB uint8 ndarray 목록. pairs: (i,j) 인덱스 쌍.
    """
    if not pairs:
        return {}
    result: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        img_paths = _write_pngs(images, td)
        jobs = []
        out_paths = {}
        for (i, j) in pairs:
            out = td / f"pair_{i}_{j}.npz"
            out_paths[(i, j)] = out
            jobs.append({"images": [str(img_paths[i]), str(img_paths[j])], "out": str(out)})
        jobs_p = td / "jobs.json"
        jobs_p.write_text(json.dumps(
            {"pairs": jobs, "size": size, "subsample": subsample}
        ))
        _run_worker([sys.executable, str(_WORKER), "--mode", "match",
                     "--jobs", str(jobs_p)])
        for (i, j), out in out_paths.items():
            z = np.load(out)
            result[(i, j)] = (z["m0"], z["m1"], float(z["grid_px"]))
    return result


def run_ga(images: list[np.ndarray], size: int = 512) -> dict[str, np.ndarray]:
    """MASt3R sparse global alignment → 기하 dict.

    반환 키: pts3d, depths, confs (uniform grid 면 stacked, 아니면 object array),
    cam2w [N,4,4], intrinsics [N,3,3] (GA grid space), true_shapes [N,2] (H,W),
    focals [N].
    """
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        img_paths = _write_pngs(images, td)
        out = td / "ga.npz"
        cache = td / "ga_cache"
        _run_worker([sys.executable, str(_WORKER), "--mode", "ga",
                     "--images", *[str(p) for p in img_paths],
                     "--out", str(out), "--cache_dir", str(cache),
                     "--size", str(size)])
        z = np.load(out, allow_pickle=True)
        return {k: z[k] for k in z.files}
