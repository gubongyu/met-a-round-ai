"""검출된 코너를 HAWP 구조선으로 연결해 와이어프레임 edge 를 구성한다."""


def build_edges(corners, lines, lscore, line_thresh=0.3, dist=14.0):
    """같은 HAWP 구조선 위에 놓인 인접 코너들을 연결해 edge index 쌍 집합 반환.

    각 line 에 코너를 정사영해 거리 ``dist`` 이내인 것만 그 선 위로 보고,
    선 위 파라미터 t 순으로 정렬해 인접한 쌍만 edge 로 연결한다.
    """
    pts = [c["pt"] for c in corners]
    edges: set[tuple[int, int]] = set()
    for ln, s in zip(lines, lscore):
        if s < line_thresh:
            continue
        x1, y1, x2, y2 = ln
        vx, vy = x2 - x1, y2 - y1
        l2 = vx * vx + vy * vy
        if l2 < 1e-6:
            continue
        on = []
        for idx, (px, py) in enumerate(pts):
            t = ((px - x1) * vx + (py - y1) * vy) / l2
            if t < -0.05 or t > 1.05:
                continue
            projx, projy = x1 + t * vx, y1 + t * vy
            if (px - projx) ** 2 + (py - projy) ** 2 <= dist * dist:
                on.append((t, idx))
        on.sort()
        for a in range(len(on) - 1):
            i, j = on[a][1], on[a + 1][1]
            if i != j:
                edges.add((min(i, j), max(i, j)))
    return edges
