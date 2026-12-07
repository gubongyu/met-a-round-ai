"""MASt3R 매칭 순수 함수 — GPU/torch 불필요, 단위테스트 대상.

`~/cv-to-3d-reconstruction/experiment/06_multiview_3d/mastr_transfer.py` 의
순수 함수(proc_size/transfer_point/dedup_points/get_matches/run_verify)를
서버로 이식한 것. 검증된 운영점 상수(MIN_MATCHES/R_MULT/AGREE_TOL)를 함께 노출한다.

이 모듈은 numpy 만 의존한다 — MASt3R/dust3r 는 subprocess worker(worker.py)에서
로드되고, 여기서는 그 결과(매칭점 배열)만 다룬다.
"""

from __future__ import annotations

import numpy as np

# 검증된 운영점 (REPORT_MASTR "융합 전략 B" prune 규칙):
#   min_matches=8, r_mult=2.0, agree_tol=32.0, prune = keep verified | n_refute < 2
MIN_MATCHES = 8
R_MULT = 2.0
AGREE_TOL = 32.0


def proc_size(w: int, h: int, size: int = 512) -> tuple[int, int]:
    """MASt3R 입력 크기: 긴 변=size, 양 변 16의 배수 (crop 없이 직접 리사이즈).

    미세한 종횡비 왜곡(<3%)은 매칭 품질에 무해하고 좌표 역변환이 선형이 된다.
    """
    scale = size / max(w, h)
    pw = max(16, int(round(w * scale / 16)) * 16)
    ph = max(16, int(round(h * scale / 16)) * 16)
    if w >= h:
        pw = size
    else:
        ph = size
    return pw, ph


def transfer_point(
    pt: tuple[float, float],
    m_src: np.ndarray,
    m_dst: np.ndarray,
    r: float = 12.0,
    min_matches: int = 4,
) -> tuple[tuple[float, float] | None, int]:
    """pt(소스 뷰 원본 픽셀) 반경 r 내 매칭점들의 목적지 median 으로 전이.

    매칭 수 < min_matches 면 (None, n) — 비가시/가림/텍스처 부재 판정.
    """
    if len(m_src) == 0:
        return None, 0
    d = np.hypot(m_src[:, 0] - pt[0], m_src[:, 1] - pt[1])
    sel = d < r
    n = int(sel.sum())
    if n < min_matches:
        return None, n
    dst = np.median(m_dst[sel], axis=0)
    return (float(dst[0]), float(dst[1])), n


def dedup_points(
    pts: list[tuple[float, float]], r: float = 16.0
) -> list[tuple[float, float]]:
    """반경 r 그리디 클러스터 → 클러스터 median 대표점."""
    out: list[tuple[float, float]] = []
    used = [False] * len(pts)
    for i, p in enumerate(pts):
        if used[i]:
            continue
        grp = [p]
        used[i] = True
        for j in range(i + 1, len(pts)):
            if not used[j] and np.hypot(pts[j][0] - p[0], pts[j][1] - p[1]) < r:
                grp.append(pts[j])
                used[j] = True
        g = np.median(np.asarray(grp), axis=0)
        out.append((float(g[0]), float(g[1])))
    return out


def get_matches(
    matches: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]],
    i: int,
    j: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """방향 정규화: i→j 매칭 (m_src, m_dst, grid)."""
    if (i, j) in matches:
        m0, m1, g = matches[(i, j)]
        return m0, m1, g
    m0, m1, g = matches[(j, i)]
    return m1, m0, g


def run_verify(
    view_dets: list[list[dict]],
    matches: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]],
    det_sizes: list[tuple[int, int]] | None = None,
    r_mult: float = R_MULT,
    min_matches: int = MIN_MATCHES,
    agree_tol: float = AGREE_TOL,
) -> list[list[dict]]:
    """match-verified 2뷰 합의(k2): A 의 검출을 B 로 전이했을 때 B 의 동타입
    검출과 agree_tol 내 일치하는 쌍만 verified. 전이 불가(매칭 부족)는 중립 —
    제거하지 않음 (Kp 교훈: 증거 결손은 부정이 아니다).

    반환: 뷰별 검출 dict 에 verified/n_refute 플래그를 붙인 복사본.
    det_sizes 는 서명 호환용(서버는 원본 해상도 검출이라 스케일 변환 불요).
    """
    n = len(view_dets)
    verified = [[False] * len(view_dets[b]) for b in range(n)]
    refuted = [[0] * len(view_dets[b]) for b in range(n)]
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            m_src, m_dst, grid = get_matches(matches, a, b)
            r = max(12.0, r_mult * grid)
            for ia, det in enumerate(view_dets[a]):
                pt_b, _nm = transfer_point(det["pt"], m_src, m_dst, r, min_matches)
                if pt_b is None:
                    continue  # 증거 결손 = 중립
                hit = False
                for ib, d2 in enumerate(view_dets[b]):
                    if d2["type"] != det["type"]:
                        continue
                    if np.hypot(d2["pt"][0] - pt_b[0], d2["pt"][1] - pt_b[1]) < agree_tol:
                        verified[a][ia] = True
                        verified[b][ib] = True
                        hit = True
                if not hit:
                    refuted[a][ia] += 1  # 전이 가능한데 상대 검출 부재
    out = []
    for b in range(n):
        out.append(
            [
                {**d, "verified": verified[b][i], "n_refute": refuted[b][i]}
                for i, d in enumerate(view_dets[b])
            ]
        )
    return out


def prune_dets(view_dets_with_flags: list[list[dict]]) -> list[list[dict]]:
    """prune 규칙: 검출을 유지(keep)하는 조건 = ``verified or n_refute < 2``.

    유지된 검출에서 verified/n_refute 플래그를 제거해 원래 dict 형태로 돌려준다
    (하류 파이프라인은 플래그를 모른다). n_refute >= 2 이고 미검증(unverified)인
    검출만 제거된다 — 여러 뷰가 일관되게 대응 부재를 확인한 '확신 있는 부정'.
    """
    out = []
    for dets in view_dets_with_flags:
        kept = []
        for d in dets:
            if d.get("verified") or d.get("n_refute", 0) < 2:
                stripped = {k: v for k, v in d.items() if k not in ("verified", "n_refute")}
                kept.append(stripped)
        out.append(kept)
    return out
