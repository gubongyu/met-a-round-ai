"""벽선 추출 — 법선-투표 Hough 하이브리드 (NHH).

`~/cv-to-3d-reconstruction`의 nh_*.py `normal_hough` + `ransac_manh` 이식.
top-down 평면(수평 기저 e1,e2 로 투영한 2D)에서 벽 점(+법선)으로부터 벽 선분을 뽑는다.

핵심: 각 벽 점이 (θ_i=법선 방위, ρ_i=P·n̂_i) 에 한 표씩 던진다 → 투표 피크 = 벽.
피크마다 inlier 로 θ,ρ 정제 → along-line 좌표로 gap 분할 → 선분(3/97 퍼센타일 끝점).
남은(어느 선에도 안 쓰인) 점은 Manhattan-RANSAC 로 잔차 벽을 추가한다.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import rot2

# 세그먼트 표현: (a, b) 각 np.ndarray shape (2,), top-down 좌표 (e1,e2).
Segment = tuple


def horizontal_normal_field(
    normals: np.ndarray, wall_mask: np.ndarray, up: np.ndarray, sigma: float = 6.0
) -> np.ndarray:
    """법선 grid[h,w,3] → up 성분 제거한 수평 법선을 벽 마스크 내에서 σ 가우시안 평활.

    joint blur: blur(n*mask)/blur(mask) — 마스크 밖 오염 방위를 흡수하지 않게 한다.
    """
    nhg = normals - np.sum(normals * up[None, None, :], axis=2, keepdims=True) * up[None, None, :]
    wm = wall_mask.astype(np.float64)
    num = cv2.GaussianBlur(nhg * wm[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(wm, (0, 0), sigma)[..., None] + 1e-9
    return num / den


def normal_hough(
    p2: np.ndarray,
    th: np.ndarray,
    diag: float,
    th_bin_deg: float = 4.0,
    ang_win_deg: float = 12.0,
    min_votes_frac: float = 0.005,
    max_lines: int = 12,
) -> tuple[list, np.ndarray]:
    """점당 1표 (θ_i, ρ_i=P·n̂_i) 누적 → 피크 → 선분 (along-line gap 분할).

    Parameters
    ----------
    p2 : (M,2) top-down 좌표
    th : (M,) 각 점 수평 법선의 방위각 = atan2(n·e2, n·e1)
    diag : 장면 대각 길이 (모든 임계의 스케일)

    Returns
    -------
    (segments, used) — segments=[(a,b)...], used=(M,) bool (선에 쓰인 점).
    """
    if len(p2) == 0:
        return [], np.zeros(0, bool)
    rho = np.sum(p2 * np.stack([np.cos(th), np.sin(th)], 1), 1)
    tb = np.deg2rad(th_bin_deg)
    rb = diag * 0.008
    ti = ((th + np.pi) / tb).astype(int) % int(2 * np.pi / tb)
    ri = ((rho - rho.min()) / rb).astype(int)
    NT = int(2 * np.pi / tb)
    NR = int(ri.max()) + 1
    Hh = np.zeros((NT, NR), np.float32)
    np.add.at(Hh, (ti, ri), 1)
    # 원형 θ 스무딩 (3-bin wrap pad)
    Hs = cv2.GaussianBlur(np.vstack([Hh[-3:], Hh, Hh[:3]]), (0, 0), 1.2)[3:-3]
    used = np.zeros(len(p2), bool)
    segs: list = []
    minv = max(120, int(len(p2) * min_votes_frac))
    for _ in range(max_lines):
        k = int(np.argmax(Hs))
        ti0, ri0 = np.unravel_index(k, Hs.shape)
        if Hs[ti0, ri0] < minv * 0.25:
            break
        th0 = -np.pi + (ti0 + 0.5) * tb
        # inlier: 각도 창 + ρ 창 (자기 법선 기준)
        dang = np.abs(np.angle(np.exp(1j * (th - th0))))
        nd = np.array([np.cos(th0), np.sin(th0)])
        rr_ = p2 @ nd
        r0 = rho.min() + (ri0 + 0.5) * rb
        inl = (~used) & (dang < np.deg2rad(ang_win_deg)) & (np.abs(rr_ - r0) < diag * 0.02)
        if inl.sum() < minv:
            Hs[max(0, ti0 - 1):ti0 + 2, max(0, ri0 - 1):ri0 + 2] = 0
            continue
        # 정제: inlier 로 θ(원형 평균), ρ(중앙값) 재추정
        th1 = np.angle(np.mean(np.exp(1j * th[inl])))
        nd = np.array([np.cos(th1), np.sin(th1)])
        ld = np.array([-nd[1], nd[0]])
        c0 = np.median(p2[inl] @ nd)
        inl2 = inl & (np.abs(p2 @ nd - c0) < diag * 0.015)
        if inl2.sum() < minv:
            inl2 = inl
        t_ = np.sort(p2[inl2] @ ld)
        cuts = np.where(np.diff(t_) > diag * 0.05)[0]
        bnd = np.concatenate([[0], cuts + 1, [len(t_)]])
        for bj in range(len(bnd) - 1):
            tt = t_[bnd[bj]:bnd[bj + 1]]
            if len(tt) < minv * 0.6 or tt[-1] - tt[0] < diag * 0.04:
                continue
            a = np.percentile(tt, 3)
            b = np.percentile(tt, 97)
            segs.append((c0 * nd + a * ld, c0 * nd + b * ld))
        used |= inl2
        # 사용점 제거 후 투표맵 재구성
        Hh2 = np.zeros_like(Hh)
        np.add.at(Hh2, (ti[~used], ri[~used]), 1)
        Hs = cv2.GaussianBlur(np.vstack([Hh2[-3:], Hh2, Hh2[:3]]), (0, 0), 1.2)[3:-3]
    return segs, used


def ransac_manhattan(
    P: np.ndarray,
    yaw: float,
    dist: float,
    min_inl: int,
    max_lines: int = 14,
    center: np.ndarray | None = None,
) -> list:
    """yaw 프레임에서 축정렬 가설 RANSAC → 벽 선분 (footprint_infinite `manh_ransac` 이식).

    P : (M,2) top-down 좌표.
    yaw : cv2.minAreaRect 로 얻은 주방향 (rad).
    center : 실내 중심(yaw 프레임). 주면(offset)을 중심 반대쪽(outer face)으로 뽑는 데 쓴다.
             None 이면 각 선의 inlier 중앙값을 그대로 쓴다.

    footprint_infinite 와 동일하게 maxL=14, 각 벽은 outer-face(중심 반대쪽 퍼센타일)로
    offset 을 잡아 가구/내부 점 오염에 강건한 벽면 위치를 얻는다.
    """
    if len(P) < min_inl:
        return []
    Q = (P @ rot2(-yaw).T).copy()
    Qc = Q.mean(0) if center is None else np.asarray(center, float)
    segs: list = []
    rng = np.random.RandomState(0)
    for _ in range(max_lines):
        if len(Q) < min_inl:
            break
        best, bi, bax, bc = 0, None, None, None
        for _ in range(250):
            k = rng.randint(len(Q))
            for ax in (0, 1):
                c = Q[k, ax]
                inl = np.abs(Q[:, ax] - c) < dist
                if inl.sum() > best:
                    best = int(inl.sum())
                    bi, bax, bc = inl, ax, float(c)
        if best < min_inl:
            break
        ip = Q[bi]
        o = ip[:, 1 - bax]
        # outer face: 중심 반대쪽 퍼센타일 (bc≥중심이면 92, 아니면 8)
        cface = float(np.percentile(ip[:, bax], 92 if bc >= Qc[bax] else 8))
        lo_, hi_ = np.percentile(o, 4), np.percentile(o, 96)
        p0, p1 = ([cface, lo_], [cface, hi_]) if bax == 0 else ([lo_, cface], [hi_, cface])
        segs.append((np.array(p0) @ rot2(yaw).T, np.array(p1) @ rot2(yaw).T))
        Q = Q[~bi]
    return segs


def extract_wall_segments(
    p2: np.ndarray,
    th: np.ndarray,
    diag: float,
    yaw: float,
    center: np.ndarray | None = None,
    sample_cap: int = 15000,
    use_normal_hough: bool = False,
) -> list:
    """벽 선분 추출 — **Manhattan-RANSAC 가 primary** (footprint_infinite 최종 결정).

    p2/th 는 한 뷰의 벽 점(+법선 방위); yaw 는 집합 벽점 minAreaRect 주방향;
    center 는 실내 중심(yaw 프레임) 으로 outer-face offset 선택에 쓴다.

    기본 경로 = footprint_infinite `manh_ransac`(뷰당, maxL=14, dist 0.8%diag,
    min_inl=max(6, 0.8%·sample), center). NHH(normal_hough)는 `use_normal_hough=True`
    로만 켜는 보완 옵션(잔차 벽 추가)이다.

    th 는 primary 경로에서 사용하지 않으나(축정렬 RANSAC), 시그니처 호환·NHH 옵션을
    위해 유지한다.
    """
    if len(p2) == 0:
        return []
    sub = p2
    if len(p2) > sample_cap:
        sub = p2[np.random.RandomState(0).permutation(len(p2))[:sample_cap]]
    min_inl = max(6, int(len(sub) * 0.008))
    segs = ransac_manhattan(sub, yaw, diag * 0.008, min_inl, max_lines=14, center=center)
    if use_normal_hough:
        nh_segs, _ = normal_hough(p2, th, diag)
        segs = segs + nh_segs
    return segs
