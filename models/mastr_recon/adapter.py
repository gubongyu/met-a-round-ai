"""MASt3R sparse-GA 기하 → VGGT-Z dict 어댑터 (전략 A: 백본 교체).

`hybrid_consensus` 의 3D 백본(VGGT)을 MASt3R GA 로 교체하기 위한 순수 numpy
포맷 변환기. `client.run_ga` 가 반환한 GA dict 를 hybrid 파이프라인이 소비하는
VGGT `Z` dict 로 변환한다:

    world_points [N,H,W,3] float32 — GA global(=world) 좌표계 dense pointmap
    conf         [N,H,W]   float32 — pointmap 신뢰도
    extr         [N,3,4]   float32 — cam-from-world w2c [R|t]
    intr         [N,3,3]   float32 — 통일 grid 로 스케일한 per-view K

근거 (REPORT_MASTR "백본 교체 실험 A"): hybrid 코너 출력이 VGGT 와 정확 동률
(real ALL 0.623, Δ0.000) — consensus 순수 기하가 이 Z 를 무수정으로 소비했다
(백본 무관성 실증). 부가로 GA world_points 는 이미 **미터**라 코너 좌표가 앵커
없이 미터로 나온다.

GA dict 특성:
  · 균일 grid: pts3d/depths/confs 가 stacked ndarray [N,Hg,Wg,...]
  · 혼합 grid: 뷰별 grid 상이 → object 배열 [N] of [...]. 이 경우 **최소 공통
    (H,W) 로 통일**한다. 업스케일은 데이터를 날조하므로 절대 하지 않고(min-common),
    3D 좌표 불연속 보존을 위해 INTER_NEAREST 로만 다운샘플한다.
GA pts3d 는 이미 world 좌표(GA global). cam2w(camera→world)를 역변환해 w2c 를,
GA intrinsics(각 뷰 GA-grid 공간)를 통일 grid 로 스케일(fx,cx ×W/Wg, fy,cy ×H/Hg).

이 모듈은 순수 numpy — torch/MASt3R import 없음. GA 추론은 client.run_ga(subprocess).
`~/cv-to-3d-reconstruction/experiment/06_multiview_3d/mastr_backbone.py` 포팅
(npz 로딩 대신 in-memory ga dict 를 입력받도록 적응).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def w2c_from_cam2w(cam2w: np.ndarray) -> np.ndarray:
    """cam2w(camera→world, [N,4,4] 또는 [4,4]) → extr w2c [N,3,4] (또는 [3,4]).

    강체변환 cam2w=[[Rc,tc],[0,1]] 의 역: R=Rc.T, t=-Rc.T@tc.
    """
    cam2w = np.asarray(cam2w, np.float32)
    single = cam2w.ndim == 2
    C = cam2w[None] if single else cam2w
    out = np.empty((C.shape[0], 3, 4), np.float32)
    for i in range(C.shape[0]):
        Rc, tc = C[i][:3, :3], C[i][:3, 3]
        R = Rc.T
        out[i, :, :3] = R
        out[i, :, 3] = -R @ tc
    return out[0] if single else out


def _as_view_list(arr: Any, n: int) -> list[np.ndarray]:
    """균일 배열([N,...]) 또는 object 배열([N] of [...]) → 뷰별 ndarray 리스트."""
    arr = np.asarray(arr)
    if arr.dtype == np.dtype(object):
        return [np.asarray(arr[i]) for i in range(n)]
    return [np.asarray(arr[i]) for i in range(arr.shape[0])]


def _resize_to(a: np.ndarray, H: int, W: int,
               interp: int = cv2.INTER_NEAREST) -> np.ndarray:
    """[h,w] 또는 [h,w,C] → [H,W] / [H,W,C]. NEAREST 로 3D 좌표 불연속 보존."""
    a = np.asarray(a, np.float32)
    if a.shape[0] == H and a.shape[1] == W:
        return a
    return cv2.resize(a, (W, H), interpolation=interp)


def ga_to_z(ga: dict[str, Any]) -> dict[str, np.ndarray]:
    """GA dict → VGGT-shaped Z dict. 뷰별 grid 를 최소 공통 (H,W) 로 통일.

    반환: {world_points [N,H,W,3], conf [N,H,W], extr [N,3,4] w2c,
           intr [N,3,3] (통일 grid 로 스케일)}.
    """
    cam2w = np.asarray(ga["cam2w"], np.float32)
    intrinsics = np.asarray(ga["intrinsics"], np.float32)
    n = cam2w.shape[0]

    pts_l = _as_view_list(ga["pts3d"], n)
    cnf_l = _as_view_list(ga["confs"], n)
    grids = [(int(p.shape[0]), int(p.shape[1])) for p in pts_l]  # (Hg, Wg) per view

    # 최소 공통 grid — 업스케일로 데이터 날조하지 않음(min-common, NEAREST 다운샘플만).
    H = min(g[0] for g in grids)
    W = min(g[1] for g in grids)

    wp = np.stack([_resize_to(p, H, W) for p in pts_l], axis=0).astype(np.float32)
    conf = np.stack([_resize_to(c, H, W) for c in cnf_l], axis=0).astype(np.float32)

    intr = np.empty((n, 3, 3), np.float32)
    for i in range(n):
        Hg, Wg = grids[i]
        sx, sy = W / Wg, H / Hg
        K = intrinsics[i].astype(np.float32).copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        intr[i] = K

    extr = w2c_from_cam2w(cam2w)

    return {"world_points": wp, "conf": conf, "extr": extr, "intr": intr}
