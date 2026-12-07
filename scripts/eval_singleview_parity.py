"""단일뷰 최종 전략 이식 parity 검증 — 실험 real 평가 재현.

실행: poetry run python scripts/eval_singleview_parity.py
기준: 실험 운영점 real 4장, tol=40, max_side=1280
     TC F1 0.636 / BC F1 0.588 / 전체 0.623 (근접 일치 기대 — 동일 코드 경로)
"""
import json
from pathlib import Path

import cv2
import numpy as np

EXP = Path.home() / "cv-to-3d-reconstruction"
TOL, MAX_SIDE = 40.0, 1280
TC, BC = "wall-ceiling", "wall-floor"


def downscale(raw):
    if max(raw.shape[:2]) > MAX_SIDE:
        s = MAX_SIDE / max(raw.shape[:2])
        img = cv2.resize(raw, (round(raw.shape[1] * s), round(raw.shape[0] * s)))
        return img, img.shape[1] / raw.shape[1]
    return raw, 1.0


def match(dets, gts, tol):
    """실험 eval_s3d_perspective.match_corners 와 동일한 greedy NN 매칭."""
    used, tp = set(), 0
    for d in dets:
        best_d, best_i = 1e9, -1
        for i, g in enumerate(gts):
            if i in used:
                continue
            dist = float(np.hypot(d[0] - g[0], d[1] - g[1]))
            if dist < best_d:
                best_d, best_i = dist, i
        if best_i >= 0 and best_d <= tol:
            used.add(best_i)
            tp += 1
    return tp, len(dets) - tp, len(gts) - tp


def main():
    from models.single_view_final import SingleViewFinalModel

    m = SingleViewFinalModel()
    m.load("checkpoints/hawpv3-imagenet-03a84.pth", "checkpoints/mask2former")

    agg = {TC: [0, 0, 0], BC: [0, 0, 0]}
    for img_p in sorted((EXP / "data/real_rooms/room1").iterdir()):
        lbl = EXP / "data/labels/real_rooms" / f"real__{img_p.name}.json"
        if not lbl.exists():
            continue
        raw = cv2.imread(str(img_p))
        img, scale = downscale(raw)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt = json.loads(lbl.read_text())["corners"]
        out = m.predict_batch([rgb])[0]
        corners = out["structure"]["corners"]
        for typ in (TC, BC):
            dets = [c["pt"] for c in corners if c["type"] == typ]
            gts = [(g["px"] * scale, g["py"] * scale) for g in gt if g["type"] == typ]
            tp, fp, fn = match(dets, gts, TOL)
            for k, v in enumerate((tp, fp, fn)):
                agg[typ][k] += v
        print(f"{img_p.name}: TC={sum(1 for c in corners if c['type']==TC)} "
              f"BC={sum(1 for c in corners if c['type']==BC)}")

    tot = [0, 0, 0]
    for typ in (TC, BC):
        tp, fp, fn = agg[typ]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        print(f"{typ}: P={p:.3f} R={r:.3f} F1={f1:.3f} ({tp}/{fp}/{fn})")
        for k in range(3):
            tot[k] += agg[typ][k]
    tp, fp, fn = tot
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    print(f"ALL: F1={2*p*r/max(p+r,1e-9):.3f}  (실험 기준 0.623)")


if __name__ == "__main__":
    main()
