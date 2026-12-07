"""단일뷰 최종 전략 융합 — soft-vote 가중 투표 + ring 법선 3-way 검증.

TC 는 여러 소스(A=HAWP junction, C=천장 폴리라인, D/L=수직선∩천장, E=LINEA 끝점)
후보를 반경 내로 묶고, 클러스터 점수 = Σ_source w_source · conf 에 수직선 지지
(V_BONUS)·ring 법선 검증(K_BONUS) 가감을 더해 vote 이상만 채택한다.
BC 는 A/C/G(중력 floor-drop) 소스를 같은 투표 규칙으로 융합한다.
(cv-to-3d-reconstruction 실험 `09_room_structure/tc_boost.py`·`room_structure.py` 에서 이식)
"""

import numpy as np

from models.hawp_corner.geometry import cluster_corners, has_vertical_support

TC = "wall-ceiling"
BC = "wall-floor"

TC_SRC_WEIGHT = {"A": 1.0, "C": 0.7, "D": 0.6, "L": 0.6, "E": 0.8}
BC_SRC_WEIGHT = {"A": 1.0, "C": 0.7, "G": 0.55}
V_BONUS = 0.25          # 수직선 지지 soft vote 가산
K_BONUS = 0.25          # ring 법선 3-way 검증 soft 가산/감산
RING_RADII = (10, 16, 24)
RING_NSAMP = 48
RING_TOL_DEG = 45.0     # gradient_corners 교훈: 45=진짜 꼭짓점만, 35=우물천장 변까지
RING_MIN_FRAC = 0.5     # 링 위 구조(벽/천장) 픽셀 최소 비율 — 가구 상단 junction 차단
FUSE_RADIUS = 22


# ---------------------------------------------------------------------------
# ring 법선 3-way 검증
#   진짜 TC = 링 위 구조(벽/천장) 법선이 3면(벽2+천장) 이상.
#   우물천장/몰딩 꺾임 = 벽1+천장 = 2면 → 거름. 가구 상단 = 구조 비율 낮음 → 거름.
# ---------------------------------------------------------------------------

def _cluster_normals(normals, cos_tol):
    means = []
    for nv in normals:
        placed = False
        for i, cm in enumerate(means):
            if float(np.dot(nv, cm / (np.linalg.norm(cm) + 1e-9))) >= cos_tol:
                means[i] = cm + nv
                placed = True
                break
        if not placed:
            means.append(nv.astype(np.float64).copy())
    return len(means)


def ring_check(pt, nrm, struct_mask):
    """(최대 면 수, 최대 구조 비율, 최대 이미지내 커버리지).

    frac = (구조 픽셀)/(이미지 안 샘플) — 가림 정도.
    coverage = (이미지 안 샘플)/(전체 샘플) — 가장자리 절단 정도.
    부분 링(가장자리/가림)에서도 면 수는 관측된 샘플만으로 센다.
    """
    H, W = struct_mask.shape
    x0, y0 = float(pt[0]), float(pt[1])
    cos_tol = np.cos(np.radians(RING_TOL_DEG))
    ang = np.linspace(0, 2 * np.pi, RING_NSAMP, endpoint=False)
    best_planes, best_frac, best_cov = 0, 0.0, 0.0
    for r in RING_RADII:
        normals, n_in = [], 0
        for a in ang:
            xx = int(round(x0 + r * np.cos(a)))
            yy = int(round(y0 + r * np.sin(a)))
            if not (0 <= xx < W and 0 <= yy < H):
                continue
            n_in += 1
            if struct_mask[yy, xx]:
                normals.append(nrm[yy, xx])
        if n_in == 0:
            continue
        best_cov = max(best_cov, n_in / RING_NSAMP)
        frac = len(normals) / n_in
        best_frac = max(best_frac, frac)
        if len(normals) >= 3:
            best_planes = max(best_planes, _cluster_normals(normals, cos_tol))
    return best_planes, best_frac, best_cov


# ---------------------------------------------------------------------------
# 융합 (+게이트)
# ---------------------------------------------------------------------------

def fuse_tc(cands, ctx, sources, vote, v_bonus=False,
            ring_mode=None, snap=None, radius=22):
    pool = [c for c in cands if c["source"] in sources]
    if snap:                             # D/L 교점을 근처 폴리라인 꺾임 정점으로 재정위
        pool = [dict(c, pt=c["snap_pt"]) if c.get("snap_d", 1e9) <= snap else c
                for c in pool]

    used = [False] * len(pool)
    out = []
    all_lines, all_scores = ctx["lines"], ctx["lscore"]
    for i, ci in enumerate(pool):
        if used[i]:
            continue
        group, used[i] = [ci], True
        for j in range(i + 1, len(pool)):
            if not used[j] and np.hypot(ci["pt"][0] - pool[j]["pt"][0],
                                        ci["pt"][1] - pool[j]["pt"][1]) < radius:
                group.append(pool[j])
                used[j] = True
        by_src = {}
        for g in group:
            by_src[g["source"]] = max(by_src.get(g["source"], 0.0), g["conf"])
        score = sum(TC_SRC_WEIGHT[s] * cf for s, cf in by_src.items())
        wsum = sum(g["conf"] for g in group) or 1.0
        cx = sum(g["pt"][0] * g["conf"] for g in group) / wsum
        cy = sum(g["pt"][1] * g["conf"] for g in group) / wsum
        if v_bonus and has_vertical_support((cx, cy), all_lines, all_scores,
                                            0.25, 55.0, 24.0, 80.0):
            score += V_BONUS
        if ring_mode is not None:
            planes, frac, cov = ring_check((cx, cy), ctx["nrm"], ctx["struct_mask"])
            ok = planes >= 3 and frac >= RING_MIN_FRAC
            if ring_mode == "hard" and not ok:
                continue
            if ring_mode == "soft":
                score += K_BONUS if ok else -K_BONUS
            if ring_mode == "psoft":
                # 부분 링 완화: 확신 있는 부정(온전한 링인데 2면)만 감점,
                # 증거 결손(가장자리 절단/가림)은 중립, 부분 링이라도 3면이면 가점.
                if planes >= 3 and frac >= 0.35:
                    score += K_BONUS
                elif cov >= 0.75 and frac >= RING_MIN_FRAC:
                    score -= K_BONUS
        if score < vote:
            continue
        out.append({"pt": (int(round(cx)), int(round(cy))), "type": TC,
                    "score": float(min(1.0, score)), "fused_score": float(score),
                    "sources": "".join(sorted(by_src)), "depth_var": float(score)})
    return cluster_corners(out, radius=18)


def fuse_type(cands, sources, vote_thresh, weights=BC_SRC_WEIGHT, radius=FUSE_RADIUS):
    pool = [c for c in cands if c["source"] in sources]
    used = [False] * len(pool)
    out = []
    for i, ci in enumerate(pool):
        if used[i]:
            continue
        group, used[i] = [ci], True
        for j in range(i + 1, len(pool)):
            if not used[j] and np.hypot(ci["pt"][0] - pool[j]["pt"][0],
                                        ci["pt"][1] - pool[j]["pt"][1]) < radius:
                group.append(pool[j])
                used[j] = True
        by_src = {}
        for g in group:
            by_src[g["source"]] = max(by_src.get(g["source"], 0.0), g["conf"])
        score = sum(weights[s] * cf for s, cf in by_src.items())
        if score < vote_thresh:
            continue
        wsum = sum(g["conf"] for g in group) or 1.0
        cx = sum(g["pt"][0] * g["conf"] for g in group) / wsum
        cy = sum(g["pt"][1] * g["conf"] for g in group) / wsum
        direct = any(s in ("A", "C") for s in by_src)   # 시각 증거 기반 여부
        out.append({"pt": (int(round(cx)), int(round(cy))), "type": group[0]["type"],
                    "score": float(min(1.0, score)), "fused_score": float(score),
                    "sources": "".join(sorted(by_src)), "inferred": not direct,
                    "depth_var": float(score)})
    return cluster_corners(out, radius=18)
