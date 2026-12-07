"""TC 후보 소스 융합 — 가중 투표 클러스터링.

여러 소스(A=HAWP junction, C=천장 폴리라인 …)의 후보를 반경 내로 묶고,
클러스터 점수 = Σ_source w_source · conf 가 vote_thresh 이상인 것만 채택한다.
서로 다른 소스가 합의할수록 점수가 오르므로 FP 를 억제하고, 단일 강한 단서로
recall 을 회복한다. 대표점은 conf 가중 평균.
(cv-to-3d-reconstruction 실험 `best_work/tc_max.py` 에서 이식)
"""

import numpy as np

from models.hawp_corner.geometry import cluster_corners

TC = "wall-ceiling"

# 소스별 융합 가중치 (conf 는 이미 [0,1]).  A=HAWP junction, B=line∩boundary,
# C=천장 폴리라인, D=wall-edge∩천장선.
SRC_WEIGHT = {"A": 1.0, "B": 0.6, "C": 0.7, "D": 0.6}


def fuse(cands, sources, vote_thresh=0.30, radius=22):
    """가중 투표 클러스터링. Σ_source w·conf >= vote_thresh 인 클러스터만 유지.

    Parameters
    ----------
    cands : list[{"pt", "source", "conf"}]
    sources : set[str]   채택할 소스 집합 (예: {"A", "C"})
    Returns: list[{"pt", "type", "score", "fused_score", "sources", "depth_var"}]
    """
    pool = [c for c in cands if c["source"] in sources]
    if not pool:
        return []
    used = [False] * len(pool)
    out = []
    for i, ci in enumerate(pool):
        if used[i]:
            continue
        group = [ci]
        used[i] = True
        for j in range(i + 1, len(pool)):
            if used[j]:
                continue
            if np.hypot(ci["pt"][0] - pool[j]["pt"][0],
                        ci["pt"][1] - pool[j]["pt"][1]) < radius:
                group.append(pool[j])
                used[j] = True
        # 클러스터 내 소스별 best conf 의 가중합
        by_src = {}
        for g in group:
            by_src[g["source"]] = max(by_src.get(g["source"], 0.0), g["conf"])
        score = sum(SRC_WEIGHT[s] * cf for s, cf in by_src.items())
        if score < vote_thresh:
            continue
        wsum = sum(g["conf"] for g in group) or 1.0
        cx = sum(g["pt"][0] * g["conf"] for g in group) / wsum
        cy = sum(g["pt"][1] * g["conf"] for g in group) / wsum
        out.append({"pt": (int(round(cx)), int(round(cy))), "type": TC,
                    "score": float(min(1.0, score)), "fused_score": float(score),
                    "sources": "".join(sorted(by_src)), "depth_var": float(score)})
    return cluster_corners(out, radius=18)
