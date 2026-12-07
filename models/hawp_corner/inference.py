"""HAWP wireframe 추론 — 멀티스케일 + 좌우반전(hflip) TTA.

벤더링된 HAWPv3 parser 를 호출해 junction / line 을 원본 좌표계로 복원한다.
recall 강화의 핵심 레버가 여기(추론 해상도)에 있다.
"""

import cv2
import numpy as np
import torch


def _hawp_single_pass(gray_full, model, device, inp_size, w, h, line_thresh, flip):
    """주어진 스케일(선택적 hflip)에서 HAWP 1회 실행. 출력은 원본 좌표계."""
    gray = cv2.flip(gray_full, 1) if flip else gray_full
    gray_r = cv2.resize(gray, (inp_size, inp_size))
    t = torch.from_numpy(gray_r).float()[None, None].to(device) / 255.0
    meta = {"width": w, "height": h, "filename": ""}
    with torch.no_grad():
        ret = model(t, [meta])
    # HAWP forward_test 는 junction 0개면 (output, extra) tuple 대신
    # {'lines_pred': None, 'lines_score': None} 단일 dict 를 반환한다.
    out = ret[0] if isinstance(ret, tuple) else ret
    if out.get("juncs_pred") is None or out.get("lines_pred") is None:
        return (np.zeros((0, 2), np.float32), np.zeros((0,), np.float32),
                np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
    juncs = out["juncs_pred"].cpu().numpy().astype(np.float32)
    lines = out["lines_pred"].cpu().numpy().astype(np.float32)
    lscore = out["lines_score"].cpu().numpy()
    edges = out["juncs_score"].cpu().numpy().astype(np.int64)

    junc_score = np.zeros(len(juncs), dtype=np.float32)
    for (i1, i2), s in zip(edges, lscore):
        if s < line_thresh:
            continue
        if 0 <= i1 < len(juncs):
            junc_score[i1] = max(junc_score[i1], s)
        if 0 <= i2 < len(juncs):
            junc_score[i2] = max(junc_score[i2], s)

    if flip and len(juncs):
        juncs[:, 0] = w - juncs[:, 0]
    if flip and len(lines):
        lines[:, 0] = w - lines[:, 0]
        lines[:, 2] = w - lines[:, 2]
    return juncs, junc_score, lines, lscore


def _dedup_juncs(juncs, jscore, radius=6.0):
    """junction greedy NMS — 최고 score 유지, 반경 내 이웃 제거."""
    if len(juncs) == 0:
        return juncs, jscore
    order = np.argsort(-jscore)
    kept_pts, kept_sc = [], []
    r2 = radius * radius
    for i in order:
        p = juncs[i]
        if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < r2 for q in kept_pts):
            continue
        kept_pts.append(p)
        kept_sc.append(jscore[i])
    return np.asarray(kept_pts, dtype=np.float32), np.asarray(kept_sc, dtype=np.float32)


def infer_hawp(gray, model, device, inp_size=512, line_thresh=0.5,
               scales=None, hflip=False):
    """HAWP 추론. scales/hflip 미지정 시 단일 512 패스(기존 동작 유지).

    Returns
    -------
    (juncs, jscore, lines, lscore) : 모두 원본 이미지 좌표계의 np.ndarray
    """
    h, w = gray.shape[:2]
    if scales is None:
        scales = (inp_size,)
    passes = [(s, False) for s in scales]
    if hflip:
        passes += [(s, True) for s in scales]

    if len(passes) == 1:
        s, fl = passes[0]
        return _hawp_single_pass(gray, model, device, s, w, h, line_thresh, fl)

    all_j, all_js, all_l, all_ls = [], [], [], []
    for s, fl in passes:
        j, js, ln, ls = _hawp_single_pass(gray, model, device, s, w, h, line_thresh, fl)
        all_j.append(j)
        all_js.append(js)
        all_l.append(ln)
        all_ls.append(ls)

    juncs = np.concatenate(all_j) if all_j else np.zeros((0, 2), np.float32)
    jscore = np.concatenate(all_js) if all_js else np.zeros((0,), np.float32)
    lines = np.concatenate(all_l) if all_l else np.zeros((0, 4), np.float32)
    lscore = np.concatenate(all_ls) if all_ls else np.zeros((0,), np.float32)
    juncs, jscore = _dedup_juncs(juncs, jscore, radius=6.0)
    return juncs, jscore, lines, lscore
