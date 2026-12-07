"""순수 기하 헬퍼 — 경계 추출 / 직선 교차 / 코너 클러스터링 / 각도 술어.

GPU·가중치가 필요 없는 결정적(deterministic) 함수들. 단위 테스트 대상.
(cv-to-3d-reconstruction 실험의 room_corner_detector 에서 이식)
"""

import cv2
import numpy as np


def label_pair_boundary(seg_map: np.ndarray, label_a: int, label_b: int,
                        dilate_k: int = 7) -> np.ndarray:
    """두 라벨 영역의 경계 픽셀 — 각 mask 를 dilate 후 교집합."""
    k = np.ones((dilate_k, dilate_k), np.uint8)
    da = cv2.dilate((seg_map == label_a).astype(np.uint8), k)
    db = cv2.dilate((seg_map == label_b).astype(np.uint8), k)
    return (da & db).astype(np.uint8) * 255


def line_intersection(l1: tuple, l2: tuple):
    """두 무한 직선의 교점. 평행이면 None."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-5:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return x1 + t * (x2 - x1), y1 + t * (y2 - y1)


def cluster_corners(corners: list, radius: int = 25) -> list[dict]:
    """근접 코너 병합 — depth_var 최대 후보를 대표로 유지."""
    if not corners:
        return []
    merged, used = [], [False] * len(corners)
    for i, c in enumerate(corners):
        if used[i]:
            continue
        group = [c]
        used[i] = True
        for j in range(i + 1, len(corners)):
            if used[j]:
                continue
            if np.hypot(c["pt"][0] - corners[j]["pt"][0],
                        c["pt"][1] - corners[j]["pt"][1]) < radius:
                group.append(corners[j])
                used[j] = True
        merged.append(max(group, key=lambda x: x["depth_var"]))
    return merged


def seg_angle_deg(line) -> float:
    """선분의 수평 대비 기울기(0°=수평, 90°=수직)."""
    x1, y1, x2, y2 = line
    return np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))


def near_segment(pt, line, tol: float) -> bool:
    """점이 선분의 bounding box(+tol) 안에 있는지 — 무한직선 교점의 외삽 억제용."""
    x1, y1, x2, y2 = line
    return (min(x1, x2) - tol <= pt[0] <= max(x1, x2) + tol and
            min(y1, y2) - tol <= pt[1] <= max(y1, y2) + tol)


def _seg_len(line) -> float:
    """선분의 길이."""
    x1, y1, x2, y2 = line
    return float(np.hypot(x2 - x1, y2 - y1))


def _point_seg_dist(pt, line) -> float:
    """점과 선분(무한직선 아님) 사이의 최단(수선) 거리."""
    x1, y1, x2, y2 = line
    px, py = pt
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return float(np.hypot(px - x1, py - y1))
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    cx, cy = x1 + t * dx, y1 + t * dy
    return float(np.hypot(px - cx, py - cy))


def has_vertical_support(pt, lines, lscore, line_thresh=0.3, vert_deg=55.0,
                         dist=18.0, min_len=120.0) -> bool:
    """`pt` 근처(dist 이내)를 지나는 *긴* near-vertical HAWP 선이 있으면 True.

    실제 벽-벽 모서리가 경계에 닿는다는 증거 — 가구 수직선은 짧아 `min_len` 에서
    탈락하므로, 구조 모서리 없이 (추론된) 경계 근처에만 앉은 바닥선 junction 을 거른다.
    (cv-to-3d-reconstruction best_work eval_junction_detector.has_vertical_support 이식)
    """
    if lines is None or len(lines) == 0:
        return False
    for ln, s in zip(lines, lscore):
        if s < line_thresh or seg_angle_deg(ln) < vert_deg or _seg_len(ln) < min_len:
            continue
        if _point_seg_dist(pt, ln) <= dist:
            return True
    return False
