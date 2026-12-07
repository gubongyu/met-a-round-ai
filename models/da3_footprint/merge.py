"""벽 선분 병합 — span-aware.

`~/cv-to-3d-reconstruction`의 nh_*.py `merge_span` 이식. 뷰 간 중복 벽 선분을
방향(mod π <ang_tol) AND 수직 오프셋(<off) AND along-line 구간 gap(<gap) 조건으로
그룹핑해 하나로 합친다. gap 조건 덕에 같은 방향·오프셋이라도 서로 떨어진 (다른) 벽은
분리되어 유지된다.
"""
from __future__ import annotations

import numpy as np


def merge_span(
    segs: list,
    diag: float,
    ang_tol_deg: float = 15.0,
    off_tol_frac: float = 0.035,
    gap_tol_frac: float = 0.05,
) -> list:
    """벽 선분 목록 → span-aware 병합 선분 목록.

    Parameters
    ----------
    segs : [(a,b), ...] a,b 는 top-down 2D 끝점 (np.ndarray shape (2,)).
    diag : 장면 대각 (off/gap 임계 스케일).

    반환 병합선분: vote-무가중(동일 취급) 오프셋 평균 + span union.
    (연구 스크립트는 세그먼트당 동일 1표라 원형-평균 방향 대신 seed 방향을 유지한다.)
    """
    segs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
    off_tol = diag * off_tol_frac
    gap_tol = diag * gap_tol_frac
    used = [False] * len(segs)
    out: list = []
    for i0, (a, b) in enumerate(segs):
        if used[i0]:
            continue
        t1 = np.arctan2(*(b - a)[::-1])
        ld = np.array([np.cos(t1), np.sin(t1)])
        nd = np.array([-ld[1], ld[0]])
        g_lo, g_hi = sorted([a @ ld, b @ ld])
        grp = [(a, b)]
        used[i0] = True
        c = 0.5 * (a + b) @ nd
        changed = True
        while changed:
            changed = False
            for j in range(len(segs)):
                if used[j]:
                    continue
                a2, b2 = segs[j]
                t2 = np.arctan2(*(b2 - a2)[::-1])
                if abs(np.angle(np.exp(2j * (t1 - t2)))) / 2 > np.deg2rad(ang_tol_deg):
                    continue
                if abs(0.5 * (a2 + b2) @ nd - c) > off_tol:
                    continue
                lo2, hi2 = sorted([a2 @ ld, b2 @ ld])
                gap = max(0.0, max(lo2 - g_hi, g_lo - hi2))
                if gap > gap_tol:
                    continue  # span-겹침(근접) 조건 — 떨어진 동일방향 벽 분리 유지
                used[j] = True
                grp.append((a2, b2))
                g_lo = min(g_lo, lo2)
                g_hi = max(g_hi, hi2)
                c = np.mean([0.5 * (x + y) @ nd for x, y in grp])
                changed = True
        out.append((c * nd + g_lo * ld, c * nd + g_hi * ld))
    return out
