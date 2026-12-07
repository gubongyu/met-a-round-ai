"""junction / line → TC(wall-ceiling) / BC(wall-floor) 코너 분류·복원.

semantic boundary(wc/wf) dilate + WALL 근접 + Y-prior 로 게이팅한다.
  - classify_junctions : HAWP junction 점을 직접 분류
  - corners_from_lines : near-vertical × near-horizontal line 교차로 코너 복원
                         (junction 이 안 찍힌 코너를 line 증거로 회복 — recall↑)
"""

import cv2
import numpy as np

from .geometry import (
    cluster_corners,
    has_vertical_support,
    line_intersection,
    near_segment,
    seg_angle_deg,
)
from .labels import WALL


def classify_junctions(juncs, jscore, seg_map, wc_bound, wf_bound,
                       score_thresh=0.5, wc_dilate=25, wf_dilate=25,
                       wall_proximity=3, y_tc_hi=0.55, y_bc_lo=0.35,
                       lines=None, lscore=None,
                       require_vert_for_bc=False) -> list[dict]:
    """고-score junction 을 TC/BC 로 분류 (semantic boundary + Y-prior 게이팅)."""
    h, w = seg_map.shape
    wc_d = cv2.dilate(wc_bound, np.ones((wc_dilate, wc_dilate), np.uint8))
    wf_d = cv2.dilate(wf_bound, np.ones((wf_dilate, wf_dilate), np.uint8))
    wall_d = cv2.dilate((seg_map == WALL).astype(np.uint8),
                        np.ones((wall_proximity * 2 + 1,) * 2, np.uint8))
    y_hi_tc = int(h * y_tc_hi)
    y_lo_bc = int(h * y_bc_lo)

    corners: list[dict] = []
    for (jx, jy), js in zip(juncs, jscore):
        if js < score_thresh:
            continue
        px, py = int(round(jx)), int(round(jy))
        if not (5 <= px < w - 5 and 5 <= py < h - 5):
            continue
        if wall_d[py, px] == 0:
            continue
        ctype = None
        if wc_d[py, px] > 0 and 0 <= py < y_hi_tc:
            ctype = "wall-ceiling"
        elif wf_d[py, px] > 0 and y_lo_bc <= py < h:
            ctype = "wall-floor"
        if ctype is None:
            continue
        # BC(wall-floor) 수직지지 게이트: 긴 near-vertical 선 증거가 없으면 거른다
        # (실험 room_structure build_all_candidates 는 기본 임계값을 오버라이드하지
        #  않으므로 vert_line_thresh/vert_deg/vert_dist/vert_min_len = 0.3/55/18/120)
        if ctype == "wall-floor" and require_vert_for_bc:
            if not has_vertical_support((px, py), lines, lscore,
                                        line_thresh=0.3, vert_deg=55.0,
                                        dist=18.0, min_len=120.0):
                continue
        corners.append({
            "pt": (px, py), "type": ctype, "score": float(js),
            "depth_var": float(js), "valid": True,
        })
    return cluster_corners(corners, radius=25)


def corners_from_lines(lines, lscore, seg_map, wc_bound, wf_bound,
                       line_thresh=0.3, wc_dilate=25, wf_dilate=25,
                       wall_proximity=3, vert_deg=50.0, horiz_deg=40.0,
                       ext_tol=80.0, y_tc_hi=0.55, y_bc_lo=0.35) -> list[dict]:
    """near-vertical × near-horizontal HAWP line 교차점을 semantic gate 로 코너 복원."""
    h, w = seg_map.shape
    wc_d = cv2.dilate(wc_bound, np.ones((wc_dilate, wc_dilate), np.uint8))
    wf_d = cv2.dilate(wf_bound, np.ones((wf_dilate, wf_dilate), np.uint8))
    wall_d = cv2.dilate((seg_map == WALL).astype(np.uint8),
                        np.ones((wall_proximity * 2 + 1,) * 2, np.uint8))
    y_hi_tc = int(h * y_tc_hi)
    y_lo_bc = int(h * y_bc_lo)

    vert, horiz = [], []
    for ln, s in zip(lines, lscore):
        if s < line_thresh:
            continue
        ang = seg_angle_deg(ln)
        if ang >= vert_deg:
            vert.append((tuple(float(v) for v in ln), float(s)))
        elif ang <= horiz_deg:
            horiz.append((tuple(float(v) for v in ln), float(s)))

    corners: list[dict] = []
    for v, sv in vert:
        for hl, sh in horiz:
            pt = line_intersection(v, hl)
            if pt is None:
                continue
            px, py = int(round(pt[0])), int(round(pt[1]))
            if not (5 <= px < w - 5 and 5 <= py < h - 5):
                continue
            if not (near_segment(pt, v, ext_tol) and near_segment(pt, hl, ext_tol)):
                continue
            if wall_d[py, px] == 0:
                continue
            ctype = None
            if wc_d[py, px] > 0 and 0 <= py < y_hi_tc:
                ctype = "wall-ceiling"
            elif wf_d[py, px] > 0 and y_lo_bc <= py < h:
                ctype = "wall-floor"
            if ctype is None:
                continue
            sc = float(min(sv, sh))
            corners.append({
                "pt": (px, py), "type": ctype, "score": sc,
                "depth_var": sc, "valid": True,
            })
    return cluster_corners(corners, radius=25)
