"""코너 = 벽쌍 교선 ∩ {천장, 바닥} (검출-free 평면교점).

`~/cv-to-3d-reconstruction`의 vggt_plane_corners.plane_intersection_corners 이식.
벽_i ∩ 벽_j = 수직 모서리 → ∩천장 = TC, ∩바닥 = BC. 코너가 어떤 뷰에서도
보이지 않아도(가구 가림) 세 평면이 부분적으로만 보이면 교점은 해석적으로 결정된다.
"""
import numpy as np

from .planes import line_plane, nearest_dist, plane_line, sub_sample


def plane_intersection_corners(
    walls,
    floor,
    ceil,
    v_up,
    scene_diag,
    gate_frac=0.18,
    merge_frac=0.04,
    vert_align_deg=25,
    region_gate_frac=10.0,
):
    """벽쌍 교선(수직 모서리)을 천장/바닥 평면과 교차 → TC/BC 3D 코너.

    게이트:
      ① 두 벽 inlier 가 코너점 근처(gate)에 있어야 채택 (반대쪽 벽 가상교점 제거)
      ② region_gate_frac 작게 주면 코너가 실제 바닥/천장 점 근처일 때만 채택
         (기본 10.0 = 사실상 OFF — 가려진 BC 는 보이는 바닥서 멀어 region gate 가 BC 를 죽임)

    반환: {"tc": [{X, walls, score, ...}], "bc": [...]}  — X 는 world 3D 좌표.
    """
    gate = gate_frac * scene_diag
    region_gate = region_gate_frac * scene_diag
    merge = merge_frac * scene_diag
    cos_va = np.cos(np.radians(vert_align_deg))
    wsub = [sub_sample(w["pts"]) for w in walls]
    fsub = sub_sample(floor["pts"]) if floor is not None else np.zeros((0, 3))
    csub = sub_sample(ceil["pts"]) if ceil is not None else np.zeros((0, 3))
    raw = {"tc": [], "bc": []}
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            ln = plane_line(walls[i], walls[j])
            if ln is None:
                continue
            p0, direction = ln
            if abs(float(direction @ v_up)) < cos_va:  # 교선이 수직(∥v_up)이 아니면 스킵
                continue
            for typ, plane, region in (("tc", ceil, csub), ("bc", floor, fsub)):
                if plane is None:
                    continue
                X = line_plane(p0, direction, plane["n"], plane["d"])
                if X is None or not np.isfinite(X).all():
                    continue
                # 게이트: 두 벽 모두 코너 근처에 실제 점이 있어야 (인접 ↔ 반대 벽 구분)
                di = nearest_dist(X, wsub[i])
                dj = nearest_dist(X, wsub[j])
                if di > gate or dj > gate:
                    continue
                dr = nearest_dist(X, region) if len(region) else np.inf
                if dr > region_gate:  # 허공 교점(실제 구조면서 떨어짐) 제거
                    continue
                raw[typ].append(
                    {
                        "X": X,
                        "walls": (i, j),
                        "score": 1.0 / (1.0 + di + dj),
                        "region_d": dr,
                        "wall_d": float(di + dj),
                    }
                )
    # 3D merge (같은 코너 중복 제거)
    out = {"tc": [], "bc": []}
    for typ in ("tc", "bc"):
        cand = sorted(raw[typ], key=lambda c: c["score"], reverse=True)
        kept = []
        for c in cand:
            if all(np.linalg.norm(c["X"] - k["X"]) > merge for k in kept):
                kept.append(c)
        out[typ] = kept
    return out
