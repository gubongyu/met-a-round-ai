"""단일뷰 최종 구조 코너 후보 생성 — 소스 A/C/D/L/E(TC)·A/G(BC)·벽선 조립.

멀티큐 후보를 모아 (fusion.py 가) 가중 투표로 융합한다.
- TC 소스: A=HAWP junction, C=천장 폴리라인 꺾임, D=HAWP 수직선∩천장,
  L=LINEA 수직선∩천장, E=LINEA 선 끝점 junction.
- BC 소스: A=HAWP junction(vert-BC 게이트), G=중력 floor-drop(gravity.py).
(cv-to-3d-reconstruction 실험 `best_work/tc_max.py`·`09_room_structure/tc_boost.py`·
 `09_room_structure/room_structure.py` 에서 이식. NCR(소스 N)·horizon 은 미이식.)
"""

import numpy as np

from models.hawp_corner.corners import classify_junctions
from models.hawp_corner.geometry import (
    _seg_len,
    cluster_corners,  # noqa: F401  (재노출/후속 재사용)
    has_vertical_support,
    label_pair_boundary,
    line_intersection,
    seg_angle_deg,
)
from models.hawp_corner.labels import CEILING, FLOOR, WALL  # noqa: F401
from models.tcmax_corner.ceiling import (
    ceiling_boundary_runs,
    ceiling_polyline_corners,
)

from .fusion import BC, TC
from .gravity import (
    fit_floor_disparity_plane,
    gravity_dir2d,
    gravity_drop_bc,
)

# ---------------------------------------------------------------------------
# 소스 D/L — 수직 벽모서리 ∩ 천장 폴리라인
# ---------------------------------------------------------------------------

def walledge_ceiling_corners(lines, lscore, runs, w, h,
                             line_thresh=0.3, vert_deg=60.0, min_len=90.0,
                             edge_margin=12, seg_x_tol=10.0):
    """소스 D: 긴 near-vertical HAWP 선(벽-벽 모서리) ∩ 천장 경계 폴리라인 = TC.

    (실험 best_work/tc_max.py 그대로 이식; 각도/길이/교점 헬퍼는 서버
     hawp_corner.geometry 재사용 — seg_angle_deg / _seg_len / line_intersection.)
    """
    cands = []
    verts = [(tuple(float(v) for v in ln), float(s)) for ln, s in zip(lines, lscore)
             if s >= line_thresh and seg_angle_deg(ln) >= vert_deg and _seg_len(ln) >= min_len]
    for run in runs:
        for i in range(len(run) - 1):
            seg = (float(run[i][0]), float(run[i][1]),
                   float(run[i + 1][0]), float(run[i + 1][1]))
            sx0, sx1 = min(seg[0], seg[2]), max(seg[0], seg[2])
            for vln, s in verts:
                pt = line_intersection(vln, seg)
                if pt is None:
                    continue
                px, py = pt
                if not (sx0 - seg_x_tol <= px <= sx1 + seg_x_tol):
                    continue
                if not (edge_margin <= px < w - edge_margin and edge_margin <= py < h - edge_margin):
                    continue
                # 교점은 수직 선분 자체의 y 범위 근처여야 한다
                vy0, vy1 = min(vln[1], vln[3]), max(vln[1], vln[3])
                if py < vy0 - 60 or py > vy1 + 60:
                    continue
                cands.append({"pt": (int(round(px)), int(round(py))), "source": "D",
                              "conf": float(s)})
    return cands


# ---------------------------------------------------------------------------
# TC 후보 생성 (소스 A/C/D/L/E)
# ---------------------------------------------------------------------------

def build_tc_candidates(ctx, op, linea_lines, linea_scores):
    """소스 A/C/D/L/E TC 후보를 모아 반환. (실험 tc_boost.py L266-315 이식.)

    서버 어댑테이션:
      - classify_junctions 를 서버 시그니처로 호출(depth 위치 인자 제거 —
        실험에서 depth 는 메타데이터 전용이었다).
      - a_noy(y prior 해제본)는 horizon 미사용이므로 생성하지 않는다.
      - ctx.update(runs=...) 는 유지(후속 모델이 ceiling_polyline 재사용).
    """
    seg_map, depth = ctx["seg_map"], ctx["depth"]  # noqa: F841 (depth 는 ctx 계약 유지)
    h, w = seg_map.shape
    wc_bound = label_pair_boundary(seg_map, WALL, CEILING, dilate_k=7)
    wf_bound = label_pair_boundary(seg_map, WALL, FLOOR, dilate_k=7)
    runs = ceiling_boundary_runs(seg_map)

    def _tc_junctions(juncs, jscore, src, y_tc_hi=0.55):
        out = []
        for c in classify_junctions(juncs, jscore, seg_map, wc_bound, wf_bound,
                                    score_thresh=op["junc_score"], wc_dilate=op["wc_dilate"],
                                    wf_dilate=op["wf_dilate"],
                                    wall_proximity=op["wall_proximity"], y_tc_hi=y_tc_hi):
            if c["type"] == TC:
                out.append({"pt": tuple(map(int, c["pt"])), "source": src,
                            "conf": float(c.get("score", 0.5))})
        return out

    cands = []
    # A — HAWP junctions
    cands += _tc_junctions(ctx["juncs"], ctx["jscore"], "A")
    # C — 천장 폴리라인 꺾임
    cands += ceiling_polyline_corners(runs, w, h)
    # D — HAWP 수직선 ∩ 천장 폴리라인
    cands += walledge_ceiling_corners(ctx["lines"], ctx["lscore"], runs, w, h,
                                      line_thresh=op["line_thresh"])
    # L — LINEA 수직선 ∩ 천장 폴리라인 (D 와 동일 기하, 선 소스만 교체)
    for c in walledge_ceiling_corners(linea_lines, linea_scores, runs, w, h,
                                      line_thresh=0.40):
        cands.append({**c, "source": "L"})
    # D/L 교점 → 가장 가까운 천장 폴리라인 꺾임 정점(C 후보점) 스냅 정보 부착.
    # 수직선이 몇 px 틀어지면 교점이 폴리라인을 따라 진짜 코너에서 밀려나므로,
    # 근처에 꺾임 정점이 있으면 그 위치를 스냅 대상으로 기록(fuse 시 반경으로 채택).
    snap_targets = [c["pt"] for c in cands if c["source"] == "C"]
    for c in cands:
        if c["source"] not in ("D", "L") or not snap_targets:
            continue
        d = [np.hypot(c["pt"][0] - t[0], c["pt"][1] - t[1]) for t in snap_targets]
        i = int(np.argmin(d))
        c["snap_pt"], c["snap_d"] = snap_targets[i], float(d[i])
    # E — LINEA 선 끝점을 junction 후보로 분류
    if len(linea_lines):
        eps = np.concatenate([linea_lines[:, :2], linea_lines[:, 2:]], 0)
        escore = np.concatenate([linea_scores, linea_scores], 0)
        for c in _tc_junctions(eps, escore, "E"):
            cands.append(c)

    ctx.update(runs=runs)
    return cands


# ---------------------------------------------------------------------------
# BC 후보 생성 (소스 A — vert-BC 게이트)
# ---------------------------------------------------------------------------

def build_bc_candidates(ctx, op):
    """소스 A(HAWP junction) BC 후보. (실험 room_structure.py L437-464 BC 부분만 추출.)

    TC 는 build_tc_candidates 담당(중복 생성 금지), C 는 TC 전용, N 은 NCR 미이식으로 제외.
    classify_junctions 를 vert-BC 게이트로 호출(서버 시그니처: depth 위치 인자 없음)해
    type=="wall-floor" 만 소스 A 후보로 반환.
    """
    seg_map, depth = ctx["seg_map"], ctx["depth"]  # noqa: F841 (ctx 계약 유지)
    wc_bound = label_pair_boundary(seg_map, WALL, CEILING, dilate_k=7)
    wf_bound = label_pair_boundary(seg_map, WALL, FLOOR, dilate_k=7)

    cands = []
    junc_corners = classify_junctions(
        ctx["juncs"], ctx["jscore"], seg_map, wc_bound, wf_bound,
        score_thresh=op["junc_score"], wc_dilate=op["wc_dilate"],
        wf_dilate=op["wf_dilate"], wall_proximity=op["wall_proximity"],
        lines=ctx["lines"], lscore=ctx["lscore"],
        require_vert_for_bc=op["vert_bc"])
    for c in junc_corners:
        if c["type"] != BC:
            continue
        cands.append({"pt": tuple(map(int, c["pt"])), "type": BC,
                      "source": "A", "conf": float(c.get("score", 0.5))})
    return cands


# ---------------------------------------------------------------------------
# 소스 G — 중력 floor-drop BC (융합 TC 기반)
# ---------------------------------------------------------------------------

def add_gravity_bc(tcs, ctx):
    """융합 TC 마다 (수직 벽모서리 증거가 있을 때) 중력 floor-drop BC 후보 생성.

    (실험 room_structure.py L467-489 이식.)
    서버 어댑테이션:
      - 실험은 G 생성용 TC 를 A+C vote 0.30 으로 별도 융합했으나 서버는 모델이
        넘겨준 최종 융합 TC 를 그대로 재사용한다(첫 인자 = 이미 융합된 TC 목록).
      - near_wall(ncr_walls) 폴백 게이트 삭제 — has_vertical_support 게이트만.
    """
    seg_map, depth, gc = ctx["seg_map"], ctx["depth"], ctx["gc"]
    K = np.array(gc["K"], np.float32)
    g = np.array(gc["gravity"], np.float32)
    floor_plane = fit_floor_disparity_plane(depth, seg_map)
    ctx["floor_plane"] = None if floor_plane is None else [float(v) for v in floor_plane]
    out = []
    for tc in tcs:
        # 수직 벽모서리 증거가 있는 TC(벽-벽 junction)에서만 — 전면 예측은 P 붕괴(기존 교훈)
        if not has_vertical_support(tc["pt"], ctx["lines"], ctx["lscore"],
                                    0.25, 55.0, 24.0, 80.0):
            continue
        r = gravity_drop_bc(tc["pt"], K, g, depth, seg_map, floor_plane)
        if r is None:
            continue
        (bx, by), _ = r
        out.append({"pt": (bx, by), "type": BC, "source": "G", "conf": 0.6})
    return out


# ---------------------------------------------------------------------------
# 벽선 조립 (TC↔BC 매칭)
# ---------------------------------------------------------------------------

def build_walls(tcs, bcs, K, g_vec, img_h, x_tol=28.0):
    """벽-벽 경계선: TC 마다 중력방향 수직선을 내리고 BC 와 매칭.

    (실험 room_structure.py L313-343 이식; NCR 벽선(ncr_walls) 인자·루프 삭제.)
    """
    walls, used_bc = [], set()
    for tci, tc in enumerate(tcs):
        d2 = gravity_dir2d(tc["pt"], K, g_vec)
        best_bc, best_d = None, 1e9
        for bi, bc in enumerate(bcs):
            if bi in used_bc:
                continue
            # BC 가 TC 의 수직선에서 얼마나 벗어나는지 (수선 거리)
            v = np.array(bc["pt"], float) - np.array(tc["pt"], float)
            if v[1] <= 10:
                continue
            perp = abs(v[0] * d2[1] - v[1] * d2[0])
            if perp < x_tol + 0.04 * v[1] and perp < best_d:
                best_bc, best_d = bi, perp
        if best_bc is not None:
            used_bc.add(best_bc)
            walls.append({"top": tc["pt"], "bot": bcs[best_bc]["pt"],
                          "tc_idx": tci, "bc_idx": best_bc, "src": "fused"})
        else:
            t_end = (img_h - 1 - tc["pt"][1]) / max(d2[1], 1e-6)
            bot = (tc["pt"][0] + t_end * d2[0], img_h - 1.0)
            walls.append({"top": tc["pt"], "bot": bot, "tc_idx": tci,
                          "bc_idx": None, "src": "grav"})
    return walls
