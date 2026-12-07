"""Da3FootprintModel — DA3 멀티뷰 top-down footprint → 닫힌 3D 방 layout dict.

`~/cv-to-3d-reconstruction`의 nh_*.py (normal-vote Hough 하이브리드 top-down footprint,
GT 검증: walls F1 room1 0.706 / room4 1.0) 운영점을 서버 Phase 2(정합)로 이식.
연구 스크립트의 argparse/GT평가/시각화/Depth-Pro metric 스케일은 제거했다 —
서버는 VGGT 전략처럼 상대 좌표(DA3 world scale)를 그대로 쓴다(metric 앵커 없음).

파이프라인:
  ① DA3 멀티뷰 joint 추론(전 뷰 1콜) → depth/conf/extr/intr → world_points 언프로젝션
  ② 뷰별 Mask2Former 분할 → DA3 grid 로 리사이즈 → floor/ceil/wall 분류(가구 VOID drop)
  ③ GeoCalib 중력 → world up (뷰 평균), 천장>바닥 되게 부호 flip; 수평 기저 e1,e2
  ④ 뷰별 벽선 = NHH(법선-투표 Hough + 잔차 Manhattan-RANSAC), top-down(e1,e2)
  ⑤ span-aware 뷰 간 병합
  ⑥ 내부벽 필터 + 원형순서 코너/gap 폐합 → 폴리곤
  ⑦ 높이 hf/hc(뷰별 바닥/천장 median) → 폴리곤 정점 × 2 (BC@hf, TC@hc) = 3D 코너
  ⑧ contract dict (vertices/edges/views/meta) — VGGT 전략과 동일 계약.
"""
from __future__ import annotations

from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import torch
from PIL import Image

from models.vggt_recon.seg import (
    L_CEIL,
    L_FLOOR,
    L_WALL,
    segment,
    setup_seg_model,
    to_local_labels,
)

from . import corner_mix as CM
from . import metric_anchor as MA
from .closure import close_footprint
from .da3_runner import run_da3
from .geometry import (
    camera_center,
    grid_normals,
    horizontal_basis,
    rot2,
    unproject_to_world,
    world_up_from_gravity,
)
from .gravity import estimate_gravity
from .merge import merge_span
from .walls import extract_wall_segments, horizontal_normal_field

_EMPTY = {"vertices": [], "edges": [], "views": [], "meta": None}


class Da3FootprintModel:
    """DA3 멀티뷰 top-down footprint 정합. load(seg_dir) 후 reconstruct(images)."""

    def __init__(
        self,
        da3_model: str = "DA3-BASE",
        min_class_pts: int = 200,
        normal_norm_thresh: float = 0.35,
        smooth_sigma: float = 6.0,
        corner_mix: str = "off",
        metric: bool = False,
    ) -> None:
        self.da3_model = da3_model
        self.min_class_pts = min_class_pts
        self.normal_norm_thresh = normal_norm_thresh
        self.smooth_sigma = smooth_sigma
        # TC 코너 보강 소스: "kink"(depth-only·기본) | "hawp"(최고정확도 0.595) | "off"(footprint 만)
        self.corner_mix = corner_mix
        # metric=True 면 Depth Pro 로 상대→미터 스칼라 앵커(opt-in, 절대값 미검증 ±20%)
        self.metric = metric
        self.device: torch.device | None = None
        self._seg_proc = None
        self._seg_model = None
        self._hawp = None  # corner_mix="hawp" 일 때만 로드

    def load(self, seg_dir: str, hawp_ckpt: str | None = None, device: str | None = None) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._seg_proc, self._seg_model = setup_seg_model(seg_dir, self.device)
        # HAWP MIX 는 wireframe 검출기 가중치 필요. kink/off 는 depth-only → 로드 안 함.
        if self.corner_mix == "hawp" and hawp_ckpt:
            from models.hawp_corner.model import HawpCornerModel

            self._hawp = HawpCornerModel._setup_hawp(hawp_ckpt, self.device)

    # ── 추론 ────────────────────────────────────────────────────────────────

    def reconstruct(self, images: list[np.ndarray]) -> dict[str, Any]:
        """RGB uint8 ndarray N개 → layout dict (world 3D, 상대 스케일)."""
        if self._seg_model is None:
            raise RuntimeError("load() 를 먼저 호출하세요.")
        if len(images) == 0:
            return dict(_EMPTY)

        _cuda = self.device is not None and self.device.type == "cuda"

        # ① DA3 (seg/HAWP 를 CPU 로 내려 VRAM 양보 — VGGT 전략과 동일 패턴)
        if _cuda:
            self._seg_model.to("cpu")
            if self._hawp is not None:
                self._hawp.to("cpu")
            torch.cuda.empty_cache()
        D = run_da3(images, self.da3_model)
        # ③(중력) GeoCalib — DA3 해제 후, seg GPU 복귀 전에 수행
        gravity_cam = estimate_gravity(images)
        if _cuda:
            self._seg_model.to(self.device)
            if self._hawp is not None:
                self._hawp.to(self.device)

        depth, extr, intr = D["depth"], D["extr"], D["intr"]
        H, W = D["HW"]
        N = depth.shape[0]
        WP = unproject_to_world(depth, intr, extr)  # (N,h,w,3)

        # ② 분할 → DA3 grid 로 리사이즈
        seg = []
        for i in range(N):
            sm = segment(Image.fromarray(images[i]), self._seg_proc, self._seg_model, self.device)
            loc = to_local_labels(sm.astype(np.int32))
            seg.append(cv2.resize(loc, (W, H), interpolation=cv2.INTER_NEAREST))

        # ③ world up
        up = world_up_from_gravity(gravity_cam, extr)
        allp = WP.reshape(-1, 3)
        cl = np.concatenate([s.ravel() for s in seg])
        fin = np.isfinite(allp).all(1)
        fpts = allp[fin][cl[fin] == L_FLOOR]
        cpts = allp[fin][cl[fin] == L_CEIL]
        if len(fpts) and len(cpts) and np.median(fpts @ up) > np.median(cpts @ up):
            up = -up  # 천장이 바닥보다 위에 오도록
        e1, e2 = horizontal_basis(up)

        # 집합 벽 점 (top-down) → diag, yaw
        aw = []
        for i in range(N):
            ok = np.isfinite(WP[i]).all(2)
            wm = (seg[i] == L_WALL) & ok
            if wm.any():
                q = WP[i][wm]
                aw.append(np.stack([q @ e1, q @ e2], 1))
        if not aw:
            return dict(_EMPTY)
        A = np.vstack(aw)
        if len(A) < 50:
            return dict(_EMPTY)
        diag = float(np.linalg.norm(np.percentile(A, 99, 0) - np.percentile(A, 1, 0)))
        if diag < 1e-6:
            return dict(_EMPTY)
        yaw = float(np.deg2rad(cv2.minAreaRect(A.astype(np.float32))[2]))
        cen = (A @ rot2(-yaw).T).mean(0)  # 실내 중심(yaw 프레임) — outer-face offset 선택용

        # ④ 뷰별 벽선 (Manhattan-RANSAC primary)
        all_segs: list = []
        for i in range(N):
            Wg = WP[i].astype(np.float64)
            C = camera_center(extr[i])
            n = grid_normals(Wg, C)
            okm = (seg[i] == L_WALL) & np.isfinite(Wg).all(2) & np.isfinite(n).all(2)
            if okm.sum() < 50:
                continue
            nhs = horizontal_normal_field(n, okm, up, self.smooth_sigma)
            P3 = Wg[okm]
            NH2 = nhs[okm]
            nrm = np.linalg.norm(NH2, axis=1)
            kp = nrm > self.normal_norm_thresh
            if kp.sum() < 50:
                continue
            P3 = P3[kp]
            nh = NH2[kp] / nrm[kp][:, None]
            th = np.arctan2(nh @ e2, nh @ e1)
            p2 = np.stack([P3 @ e1, P3 @ e2], 1)
            segs = extract_wall_segments(p2, th, diag, yaw, center=cen)
            all_segs += [(np.asarray(a), np.asarray(b)) for a, b in segs]

        if not all_segs:
            return dict(_EMPTY)

        # ⑤ span-aware 병합 → ⑥ occupancy 폐합
        # occupancy 재료: 천장+바닥 top-down 2D 점 (concave notch 처리·대각 제거)
        cf = allp[fin][((cl == L_CEIL) | (cl == L_FLOOR))[fin]]
        occ_pts = np.stack([cf @ e1, cf @ e2], 1) if len(cf) else None
        merged = merge_span(all_segs, diag)
        closed = close_footprint(merged, A, diag, yaw, occ_pts=occ_pts)
        poly = closed["polygon"]
        if len(poly) < 3:
            return dict(_EMPTY)

        # ⑦ 높이
        hfv, hcv = [], []
        for i in range(N):
            ok = np.isfinite(WP[i]).all(2)
            Fp = WP[i][(seg[i] == L_FLOOR) & ok]
            Cl = WP[i][(seg[i] == L_CEIL) & ok]
            if len(Fp) > self.min_class_pts:
                hfv.append(float(np.median(Fp @ up)))
            if len(Cl) > self.min_class_pts:
                hcv.append(float(np.median(Cl @ up)))
        hf = float(np.median(hfv)) if hfv else float(np.min(A))  # 폴백
        hc = float(np.median(hcv)) if hcv else hf + diag * 0.5

        # ⑧ TC 코너 MIX — footprint 천장 링에 검출 코너 추가 (BC 는 footprint 단독 유지)
        extra_tc = self._mix_tc_corners(poly, hc, e1, e2, up, diag, seg, WP, images)

        # ⑨ metric 앵커 (opt-in) — Depth Pro 로 상대→미터 스칼라. F1/shape 불변.
        scale = self._metric_scale(images, depth, seg) if self.metric else 1.0

        # ⑩ contract dict
        return self._build_output(
            poly, hf, hc, up, e1, e2, extr, intr, (H, W), images, extra_tc, scale
        )

    def _metric_scale(self, images, da3_depth, seg) -> float:
        """Depth Pro metric depth / DA3 depth 비율 median → 상대→미터 스칼라 (1.0=미적용).

        Depth Pro(~1.9GB) 는 seg/HAWP 를 CPU 로 내리고 로드 후 즉시 해제(8GB 예산)."""
        _cuda = self.device is not None and self.device.type == "cuda"
        if _cuda:
            self._seg_model.to("cpu")
            if self._hawp is not None:
                self._hawp.to("cpu")
            torch.cuda.empty_cache()
        try:
            proc, model, dtype = MA.load_depthpro(self.device)
        except Exception:
            return 1.0  # Depth Pro 로드 실패 시 상대좌표 유지(무해)
        H, W = seg[0].shape
        ratios = []
        for i in range(len(images)):
            md = MA.infer_metric_depth(proc, model, dtype, images[i], self.device)
            md = cv2.resize(md, (W, H))
            ratios.append(MA.view_scale_ratio(da3_depth[i], md, seg[i]))
        del model, proc
        if _cuda:
            torch.cuda.empty_cache()
        return MA.median_scale(ratios)

    def _mix_tc_corners(self, poly, hc, e1, e2, up, diag, seg, WP, images) -> np.ndarray:
        """corner_mix 방식별 검출 코너 → footprint 에 없던 새 TC 코너(world 3D, N×3).

        · "hawp" = HAWP junc ∩ wall-ceiling 경계 (확정본) · "kink" = 천장꺾임 ∩ 3-way 링(depth-only)
        · "off"/미로드 = 빈 배열(footprint 단독). BC 는 어느 방식도 MIX 안 함(가림 비대칭)."""
        if self.corner_mix not in ("hawp", "kink"):
            return np.zeros((0, 3))
        if self.corner_mix == "hawp" and self._hawp is None:
            return np.zeros((0, 3))  # 가중치 없으면 조용히 footprint 단독
        TC3 = np.array([p[0] * e1 + p[1] * e2 + hc * up for p in poly])
        cand: list[np.ndarray] = []
        for i in range(len(images)):
            if self.corner_mix == "kink":
                c3 = CM.kink_ceiling_candidates(seg[i], WP[i])
            else:
                from models.hawp_corner.inference import infer_hawp

                gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
                juncs, jscore, _, _ = infer_hawp(
                    gray, self._hawp, self.device, scales=(512, 768), hflip=True
                )
                c3 = CM.hawp_ceiling_candidates(
                    juncs, jscore, seg[i], WP[i], (images[i].shape[0], images[i].shape[1])
                )
            if len(c3):
                cand.append(c3)
        if not cand:
            return np.zeros((0, 3))
        return CM.new_tc_corners(TC3, np.vstack(cand), diag)

    # ── footprint → contract dict ─────────────────────────────────────────────

    def _build_output(
        self,
        poly: list,
        hf: float,
        hc: float,
        up: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
        extr: np.ndarray,
        intr: np.ndarray,
        proc_hw: tuple[int, int],
        images: list[np.ndarray],
        extra_tc: np.ndarray | None = None,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        """폴리곤 정점 × {BC@hf, TC@hc} + MIX 추가 TC → vertices/edges/views/meta.

        extra_tc: footprint 에 없던 검출 TC 코너(world 3D, N×3). 링 폐곡 구조를 깨지
        않도록 edge 없는 독립 정점(source="corner_mix")으로 추가한다. 없으면 footprint 만.
        scale: metric 앵커 배율(상대→미터). 좌표·평면 offset 에 곱함, 방향(n)은 불변."""
        H, W = proc_hw
        N = len(extr)
        M = len(poly)

        def world3d(pt2: np.ndarray, h: float) -> np.ndarray:
            return pt2[0] * e1 + pt2[1] * e2 + h * up  # 상대 프레임(투영은 이 좌표로)

        verts: list[dict] = []
        bc_ids: list[str] = []
        tc_ids: list[str] = []
        for m in range(M):
            Xb = world3d(np.asarray(poly[m], float), hf)  # BC (바닥)
            vid = str(uuid4())
            verts.append({"id": vid, "x": float(Xb[0]), "y": float(Xb[1]), "z": float(Xb[2]),
                          "kind": "bc", "source": "footprint"})
            bc_ids.append(vid)
        for m in range(M):
            Xt = world3d(np.asarray(poly[m], float), hc)  # TC (천장)
            vid = str(uuid4())
            verts.append({"id": vid, "x": float(Xt[0]), "y": float(Xt[1]), "z": float(Xt[2]),
                          "kind": "tc", "source": "footprint"})
            tc_ids.append(vid)
        # MIX 추가 TC (footprint 링 밖의 검출 코너) — edge 없는 독립 정점
        for X in (extra_tc if extra_tc is not None else []):
            verts.append({"id": str(uuid4()), "x": float(X[0]), "y": float(X[1]), "z": float(X[2]),
                          "kind": "tc", "source": "corner_mix"})

        edges: list[dict] = []
        for m in range(M):
            nx = (m + 1) % M
            edges.append({"start": bc_ids[m], "end": bc_ids[nx]})  # 바닥 ring
            edges.append({"start": tc_ids[m], "end": tc_ids[nx]})  # 천장 ring
            edges.append({"start": bc_ids[m], "end": tc_ids[m]})   # 수직 모서리

        # views: 모든 정점을 모든 뷰로 투영 (DA3 grid → 원본 픽셀 스케일)
        orig_hws = [(int(im.shape[0]), int(im.shape[1])) for im in images]
        views: list[dict] = []
        for i in range(N):
            oh, ow = orig_hws[i]
            sx, sy = ow / W, oh / H
            R = extr[i][:, :3]
            t = extr[i][:, 3]
            K = intr[i]
            for vt in verts:
                X = np.array([vt["x"], vt["y"], vt["z"]])
                x_cam = R @ X + t
                if x_cam[2] <= 1e-9:
                    continue
                uv = K @ (x_cam / x_cam[2])
                u, v = float(uv[0]), float(uv[1])
                if not (0.0 <= u < W and 0.0 <= v < H):
                    continue
                views.append(
                    {"image_index": i, "vertex_id": vt["id"], "x": u * sx, "y": v * sy}
                )

        # ── 출력 프레임 정준화 (Three.js 기본: 위=+Y) ──────────────────────
        # DA3 world 는 첫 카메라 기준이라 up 이 −Y 근처로 기울고 벽이 임의 yaw 로 돌아가 있다.
        # 정준 프레임: X=벽 방향(가장 긴 footprint 변), Y=up, Z=X×Y, 바닥 y=0, 바닥 중심 원점.
        # 정점 X' = s·R·X + c. metric 배율 s 는 투영(상대 프레임) 이후 적용 — views(픽셀)는 불변.
        # 카메라도 같은 변환: s·(Rc·X + t) = Rc·Rᵀ·X' + (s·t − Rc·Rᵀ·c) 이므로 extrinsic
        # = [Rc·Rᵀ | s·t − Rc·Rᵀ·c] 로 두면 투영 픽셀이 불변이고, Phase 2 lift(깊이 보존
        # 역투영)가 정점과 같은 단위·프레임의 카메라를 쓴다 (t 를 상대 단위로 두면 lift 가
        # 정점을 ray 따라 밀어 직육면체가 사다리꼴이 됨).
        P2 = np.asarray(poly, float)
        sides = np.roll(P2, -1, axis=0) - P2
        ls = sides[np.argmax(np.linalg.norm(sides, axis=1))]
        ax_x = ls[0] * e1 + ls[1] * e2
        ax_x = ax_x - (ax_x @ up) * up
        ax_x /= np.linalg.norm(ax_x)
        Rw = np.stack([ax_x, up, np.cross(ax_x, up)])  # 행 = 새 X/Y/Z 축 (det=+1)
        bc_rel = np.array([world3d(p, hf) for p in P2])
        ctr = (Rw @ bc_rel.mean(0)) * scale
        c = -np.array([ctr[0], hf * scale, ctr[2]])  # 바닥 y=0, 바닥 중심 (x,z)=0
        for vt in verts:
            Xn = scale * (Rw @ np.array([vt["x"], vt["y"], vt["z"]])) + c
            vt["x"], vt["y"], vt["z"] = float(Xn[0]), float(Xn[1]), float(Xn[2])

        extr_out = np.empty((N, 3, 4), np.float64)
        for i in range(N):
            Rn = extr[i][:, :3].astype(np.float64) @ Rw.T
            extr_out[i, :, :3] = Rn
            extr_out[i, :, 3] = scale * extr[i][:, 3].astype(np.float64) - Rn @ c

        # meta: 평면 n·X + d = 0. 정준 프레임에서 바닥 y=0, 천장 y=(hc−hf)·s.
        y_up = [0.0, 1.0, 0.0]
        meta = {
            "views": [
                {
                    "image_index": i,
                    "extrinsic": extr_out[i].tolist(),
                    "intrinsic": intr[i].tolist(),
                    "proc_hw": [H, W],
                    "orig_hw": [orig_hws[i][0], orig_hws[i][1]],
                }
                for i in range(N)
            ],
            "floor_plane": {"n": y_up, "d": 0.0},
            "ceil_plane": {"n": y_up, "d": float(-(hc - hf) * scale)},
            "v_up": y_up,
            "metric_scale": float(scale),
            "metric": scale != 1.0,
        }
        if scale != 1.0:
            meta["metric_note"] = MA.METRIC_NOTE
        return {"vertices": verts, "edges": edges, "views": views, "meta": meta}
