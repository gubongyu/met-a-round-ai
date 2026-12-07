"""3D 코너 → 뷰별 픽셀 투영 (VGGT proc 해상도 → 원본 이미지 좌표 복원).

주의: VGGT 전처리(load_and_preprocess_images)가 crop/pad 를 쓰면 축별 선형 스케일은
근사다 — v1 은 단순 (orig/proc) 축별 스케일로 복원한다 (스펙의 알려진 제약).
"""
import numpy as np


def project_corners_to_views(
    verts: list[dict],
    extr: np.ndarray,        # (N,3,4) cam-from-world
    intr: np.ndarray,        # (N,3,3)
    proc_hw: tuple[int, int],
    orig_hws: list[tuple[int, int]],
) -> list[dict]:
    """[{"id","x","y","z"}] → [{"image_index","vertex_id","x","y"}] (원본 픽셀, 가시성 게이트)."""
    H, W = proc_hw
    views: list[dict] = []
    for i in range(len(extr)):
        oh, ow = orig_hws[i]
        sx, sy = ow / W, oh / H
        for vt in verts:
            X = np.array([vt["x"], vt["y"], vt["z"]])
            x_cam = extr[i, :, :3] @ X + extr[i, :, 3]
            if x_cam[2] <= 1e-9:
                continue
            uv = intr[i] @ (x_cam / x_cam[2])
            u, v = float(uv[0]), float(uv[1])
            if not (0.0 <= u < W and 0.0 <= v < H):
                continue
            views.append({"image_index": i, "vertex_id": vt["id"], "x": u * sx, "y": v * sy})
    return views
