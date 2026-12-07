"""consensus.py — 단일뷰 검출 × VGGT 기하 합의·병합 (순수 numpy).

출처: ~/cv-to-3d-reconstruction/experiment/06_multiview_3d/hybrid_consensus.py
(L133-284 를 verbatim 이식, import 정리 + 아래 명시된 시그니처 조정만).

합의 원리:
  · view-disjoint 클러스터 — 같은 뷰의 서로 다른 코너는 한 클러스터로 병합하지
    않는다 (한 뷰의 이웃 검출이 하나로 뭉치는 것을 방지).
  · 확신 있는 부정만 제거 — 단일뷰 클러스터인데 다른 가시 뷰 ≥min_vis_miss 곳의
    **고recall 후보 풀(vote 전)에조차** 대응이 없으면 확신 있는 FP 로 제거한다.
    (최종 검출 부재는 recall 이 낮아 증거가 못 되지만, 후보 풀 부재는 확신 있는 부정.)
  · 후보 승격 transfer — 2뷰 이상 합의 클러스터를, 그 코너를 놓친 가시 뷰의
    후보 풀 위치로 스냅해 추가(회복). 후보가 없어도 강한 3D 합의면 재투영으로 추가.
  · 가려진 BC 는 depth lift 가 가리개 좌표로 오염되므로 ray∩바닥평면으로 lift 한다.

Z dict 계약: Z["world_points"], Z["extr"], Z["intr"], Z["conf"](None 허용).
"""

import numpy as np

TC, BC = "wall-ceiling", "wall-floor"


def _ray(cam_R, cam_t, K, u, v):
    """월드 광선 (origin, dir)."""
    C = -cam_R.T @ cam_t
    d = cam_R.T @ np.linalg.solve(K, np.array([u, v, 1.0]))
    return C, d / (np.linalg.norm(d) + 1e-12)


def _ray_plane(C, d, plane):
    n, off = plane[0], plane[1]
    denom = float(n @ d)
    if abs(denom) < 1e-8:
        return None
    t = -(float(n @ C) + off) / denom
    return C + t * d if t > 0 else None


def lift_detections(view_dets, Z, det_sizes, floor_plane):
    """뷰별 2D 검출 → 공통 3D. 반환 [{X, type, view, pt2d}].

    원본 대비 차이: 원본의 ``seg_maps`` 인자는 원본에서도 미사용이므로 제거했다.
    시그니처를 ``lift_detections(view_dets, Z, det_sizes, floor_plane)`` 로 조정.
    로직·수치(conf percentile 게이트 15%)는 전부 보존.
    """
    WP, extr, intr = Z["world_points"], Z["extr"], Z["intr"]
    conf = Z["conf"] if "conf" in Z and Z["conf"] is not None else None
    N, H, W = WP.shape[:3]
    out, passthrough = [], []
    for i, dets in enumerate(view_dets):
        dw, dh = det_sizes[i]
        R, t, K = extr[i][:, :3], extr[i][:, 3], intr[i]
        for det in dets:
            u = det["pt"][0] * W / dw
            v = det["pt"][1] * H / dh
            ui, vi = int(round(np.clip(u, 0, W - 1))), int(round(np.clip(v, 0, H - 1)))
            X = None
            if det["type"] == BC and det["inferred"] and floor_plane is not None:
                # 가려진 BC: depth lift 는 가리개 좌표 → ray∩바닥평면이 정공법
                C, d = _ray(R, t, K, u, v)
                X = _ray_plane(C, d, floor_plane)
            if X is None:
                if conf is not None and conf[i, vi, ui] < np.percentile(conf[i], 15):
                    # lift 불가(저신뢰) — 버리지 않고 passthrough 로 보존
                    passthrough.append((i, det))
                    continue
                X = WP[i, vi, ui]
            out.append({"X": np.asarray(X, np.float64), "type": det["type"],
                        "view": i, "pt2d": det["pt"], "inferred": det["inferred"]})
    return out, passthrough


def consensus_cluster(lifted, r3d):
    """타입별 3D 반경 클러스터. 반환 [{X(med), type, views(set), items, n}]."""
    clusters = []
    for typ in (TC, BC):
        items = [l for l in lifted if l["type"] == typ]  # noqa: E741 (원본 변수명 보존)
        used = [False] * len(items)
        for i, it in enumerate(items):
            if used[i]:
                continue
            group, used[i] = [it], True
            gviews = {it["view"]}
            for j in range(i + 1, len(items)):
                # 같은 뷰의 서로 다른 코너를 한 클러스터로 병합 금지 (view-disjoint)
                if used[j] or items[j]["view"] in gviews:
                    continue
                if np.linalg.norm(it["X"] - items[j]["X"]) < r3d:
                    group.append(items[j])
                    used[j] = True
                    gviews.add(items[j]["view"])
            clusters.append({
                "X": np.median(np.stack([g["X"] for g in group]), axis=0),
                "type": typ, "views": {g["view"] for g in group},
                "items": group, "n": len(group)})
    return clusters


def cluster_visibility(cluster, Z, depth_maps):
    """클러스터 3D 점이 '보이는' 뷰 집합 (frustum 안 + depth 가림 통과).
    BC 는 amodal(가려져도 위치 정의됨)이라 가림 검사 생략."""
    extr, intr = Z["extr"], Z["intr"]
    H, W = Z["world_points"].shape[1:3]
    vis = set()
    for i in range(extr.shape[0]):
        R, t, K = extr[i][:, :3], extr[i][:, 3], intr[i]
        Xc = R @ cluster["X"] + t
        if Xc[2] <= 1e-6:
            continue
        uv = K @ Xc
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        if not (12 <= u < W - 12 and 12 <= v < H - 12):
            continue
        if cluster["type"] == TC:
            zi = depth_maps[i][int(round(v)), int(round(u))]
            if np.isfinite(zi) and Xc[2] > zi * 1.10 + 1e-6:
                continue
        vis.add(i)
    return vis


def assemble_hybrid(clusters, Z, det_sizes, depth_maps, cand_pools,
                    min_vis_miss=2, cand_tol=32.0, keep_cluster=False):
    """증거 인지 합의 (Kp 원리의 3D 판) + 후보 풀 교차검증:
      · 검출된 뷰(S)에서는 **원 검출 위치** 유지 (재투영 국소화 손실 방지)
      · 확신 있는 FP 제거: 단일뷰 클러스터인데, 다른 가시 뷰 >=min_vis_miss 곳에서
        **후보 풀(A~E, vote 전)에조차** 대응이 없음 — 최종 검출 부재는 recall 이 낮아
        증거가 못 되지만, 고recall 후보 풀 부재는 확신 있는 부정.
      · transfer: 가시 뷰 중 놓친 곳에 후보가 있으면(=후보 승격, B1 cross-view 의 현대판)
        후보 위치로 스냅해 추가. 후보가 없어도 |S|>=2 강한 3D 합의면 재투영 추가.
    """
    extr, intr = Z["extr"], Z["intr"]
    H, W = Z["world_points"].shape[1:3]
    N = extr.shape[0]
    per_view = [[] for _ in range(N)]

    def _proj(c, i):
        Xc = extr[i][:, :3] @ c["X"] + extr[i][:, 3]
        uv = intr[i] @ Xc
        dw, dh = det_sizes[i]
        return (uv[0] / uv[2]) * dw / W, (uv[1] / uv[2]) * dh / H

    def _nearest_cand(c, i, u, v):
        best, bp = cand_tol + 1, None
        for (cx, cy) in cand_pools[i][c["type"]]:
            d = np.hypot(cx - u, cy - v)
            if d < best:
                best, bp = d, (cx, cy)
        return bp

    for c in clusters:
        vis = cluster_visibility(c, Z, depth_maps)
        s = c["views"]
        others = vis - s
        cand_hit = {}
        for i in others:
            u, v = _proj(c, i)
            cand_hit[i] = _nearest_cand(c, i, u, v)
        n_confident_miss = sum(1 for i in others if cand_hit[i] is None)
        if len(s) == 1 and n_confident_miss >= min_vis_miss:
            continue                        # 확신 있는 부정만 제거
        for it in c["items"]:               # 원 검출 유지 (뷰당 1개)
            if not any(d["cluster"] is c for d in per_view[it["view"]]):
                per_view[it["view"]].append({"pt": it["pt2d"], "type": c["type"],
                                             "support": len(s), "cluster": c})
        if len(s) >= 2:                     # transfer 는 2뷰 이상 합의 클러스터만
            for i in others:
                if cand_hit[i] is not None:  # 후보 승격 (위치=후보로 스냅)
                    px, py = cand_hit[i]
                    per_view[i].append({"pt": (int(round(px)), int(round(py))),
                                        "type": c["type"], "support": len(s), "cluster": c})
                else:                        # 강한 3D 합의는 재투영으로 추가
                    u, v = _proj(c, i)
                    per_view[i].append({"pt": (int(round(u)), int(round(v))),
                                        "type": c["type"], "support": len(s), "cluster": c})
    if not keep_cluster:
        for dets in per_view:
            for d in dets:
                # keep_cluster=True(서버 registration)면 vertex id 매핑을 위해 cluster
                # 참조를 유지한다. 기본(실험 2D 평가)은 원본대로 pop.
                d.pop("cluster", None)
    return per_view
