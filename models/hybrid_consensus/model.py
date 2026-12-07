"""HybridConsensusModel — 뷰별 단일뷰 최종 검출 × VGGT 3D 합의 → registration dict.

`~/cv-to-3d-reconstruction/experiment/06_multiview_3d/hybrid_consensus.py` 의 main
루프(L410-471: VGGT→detect_view→floor plane→depth_maps→r3d→lift→cluster→assemble)를
서버 registration 계약(vertices/edges/views/meta)에 맞춘 `reconstruct(images)` 로
재구성한다. VGGT forward 골격은 `models/vggt_recon/model.py` 를 참고했다.

파이프라인:
  1) 뷰마다 SingleViewFinalModel._detect 로 TC/BC 2D 검출 + 후보 풀 (VGGT 전 —
     단일뷰 스테이지는 비상주, VGGT 단독 GPU 점유).
  2) VGGT 1 forward → world_points + 카메라 (즉시 해제).
  3) 바닥 RANSAC 평면 (seg 리사이즈 → FLOOR 점군, fit_plane_ransac).
  4) lift(가려진 BC 는 ray∩바닥평면) → view-disjoint 3D 클러스터.
  5) assemble_hybrid — 원 검출 유지·확신 FP 제거·후보 승격 transfer.
  6) 클러스터 median = 3D vertices, per-view 2D = views, 카메라/평면 = meta.

좌표계: VGGT world 좌표(metric). Phase 1 의 z=0 2D 와 달리 실제 3D (x,y,z).
"""
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import torch
from PIL import Image

from models.hawp_corner.labels import FLOOR
from models.vggt_recon.planes import fit_plane_ransac
from models.vggt_recon.runner import run_vggt

from .consensus import (
    BC,
    TC,
    assemble_hybrid,
    consensus_cluster,
    lift_detections,
)


class HybridConsensusModel:
    """뷰별 단일뷰 최종 검출 × VGGT 3D 합의 병합 → registration 계약 dict."""

    # r3d_frac 0.12 = 실험 리포트 운영점 (REPORT_HYBRID: 검출 ±40px 오차의 3D 산포 ~0.13×diag).
    # 초기 이식은 스크립트 argparse 기본값 0.035 를 가져와 뷰 간 동일 코너가 안 합쳐졌다 —
    # sweep 재검증(TASK_R3D_FRAC_EVAL, 2026-07-20)으로 F1 비열화 없음·병합 실재 확인 후 0.12 채택.
    # match_prune (기본 OFF): VGGT 합의 전에 MASt3R 매칭으로 뷰 간 대응 없는 검출을
    # prune 하는 opt-in 스테이지. 요청당 MASt3R subprocess(~2.6GB) 비용이 있어 기본 false.
    def __init__(self, r3d_frac: float = 0.12, single_view_kwargs: dict | None = None,
                 match_prune: bool = False) -> None:
        self.r3d_frac = r3d_frac
        self._single_view_kwargs = single_view_kwargs or {}
        self.match_prune = match_prune
        self._single: Any = None

    # ── 로드 (단일뷰 최종 모델 위임) ────────────────────────────────────
    def load(self, hawp_ckpt: str, seg_dir: str, device: str | None = None) -> None:
        from models.single_view_final import SingleViewFinalModel

        self._single = SingleViewFinalModel(**self._single_view_kwargs)
        self._single.load(hawp_ckpt, seg_dir, device=device)

    # ── 뷰별 단일뷰 검출 어댑터 (원본 detect_view L107-126 형식) ─────────
    def _detect_view(self, rgb: np.ndarray) -> tuple[list[dict], np.ndarray, dict]:
        """SingleViewFinalModel._detect → (dets, seg_map, cand_pool).

        dets = TC(inferred=False) + BC(inferred=검출 플래그).
        cand_pool = {TC: [pt...], BC: [pt...]} (vote 전 고recall 후보, 교차검증용).
        """
        d = self._single._detect(rgb)
        dets = [{"pt": c["pt"], "type": TC, "inferred": False} for c in d["tcs"]]
        dets += [{"pt": c["pt"], "type": BC, "inferred": bool(c.get("inferred"))}
                 for c in d["bcs"]]
        cand_pool = {
            TC: [tuple(map(float, c["pt"])) for c in d["tc_cands"]],
            BC: [tuple(map(float, c["pt"])) for c in d["bc_cands"] if c["type"] == BC],
        }
        return dets, d["seg_map"], cand_pool

    # ── VGGT forward 동안 단일뷰 상주 모델 오프로드 (8GB VRAM 예산) ──────
    def _offload_single_view(self) -> None:
        """seg(Mask2Former)+HAWP 를 CPU 로 내려 VGGT forward 에 VRAM 을 양보한다."""
        dev = getattr(self._single, "device", None)
        if dev is None or getattr(dev, "type", None) != "cuda":
            return
        for attr in ("_seg_model", "_hawp"):
            m = getattr(self._single, attr, None)
            if m is not None and hasattr(m, "to"):
                m.to("cpu")
        torch.cuda.empty_cache()

    def _restore_single_view(self) -> None:
        """오프로드한 seg+HAWP 를 원 device 로 복원한다 (다음 요청용)."""
        dev = getattr(self._single, "device", None)
        if dev is None or getattr(dev, "type", None) != "cuda":
            return
        for attr in ("_seg_model", "_hawp"):
            m = getattr(self._single, attr, None)
            if m is not None and hasattr(m, "to"):
                m.to(dev)

    # ── 3D 백본 (VGGT forward) — 서브클래스가 오버라이드하는 확장점 ──────
    def _run_backbone(self, images: list[np.ndarray]) -> tuple[dict[str, Any], int, int]:
        """N개 RGB → VGGT-Z dict (world_points/conf/extr/intr) + (H, W).

        VGGT world_points DPT head 는 peak 가 8GB 에 근접한다(CLAUDE.md VGGT OOM).
        이 시점 seg(Mask2Former)+HAWP 는 이미 뷰별 검출을 끝냈고 이후 단계는 이들을
        쓰지 않으므로, forward 동안 CPU 로 내려 VRAM 을 VGGT 에 전부 양보한다 —
        순수 vggt 경로(vggt_recon/model.py)의 seg 오프로드 완화책 이식. forward 후
        다음 요청을 위해 원 device 로 복원한다.

        서브클래스(MastrHybridModel)는 이 메서드만 교체해 3D 백본을 바꾼다 — 백본
        무관성은 실험(REPORT_MASTR "백본 교체 실험 A")으로 증명됐다: consensus 순수
        기하는 Z 계약만 맞추면 무수정으로 소비한다.
        """
        self._offload_single_view()
        try:
            with tempfile.TemporaryDirectory() as td:
                paths = []
                for i, rgb in enumerate(images):
                    fp = Path(td) / f"view_{i:03d}.png"
                    Image.fromarray(rgb).save(fp)
                    paths.append(str(fp))
                V = run_vggt(paths)
        finally:
            self._restore_single_view()
        H, W = V["HW"]
        Z = {"world_points": V["world_points"], "conf": V["conf"],
             "extr": V["extr"], "intr": V["intr"]}
        return Z, int(H), int(W)

    # ── 추론 ────────────────────────────────────────────────────────────
    def reconstruct(self, images: list[np.ndarray]) -> dict[str, Any]:
        if self._single is None:
            raise RuntimeError("load() 를 먼저 호출하세요.")
        if len(images) == 0:
            return {"vertices": [], "edges": [], "views": [], "meta": None}

        # ① 뷰별 단일뷰 검출 (VGGT 전 — 단일뷰 스테이지 비상주)
        view_dets, seg_maps, cand_pools = [], [], []
        for rgb in images:
            dets, seg, pool = self._detect_view(rgb)
            view_dets.append(dets)
            seg_maps.append(seg)
            cand_pools.append(pool)
        det_sizes = [(int(im.shape[1]), int(im.shape[0])) for im in images]
        orig_hws = [(int(im.shape[0]), int(im.shape[1])) for im in images]

        # ①.5 MASt3R match-prune (opt-in, 기본 OFF) — VGGT 3D 합의 전에 실행.
        #   VGGT 합의(assemble_hybrid)가 놓치는 FP 를 MASt3R 매칭(독립 신호)으로 제거한다:
        #   뷰 A 의 검출을 매칭으로 뷰 B 로 전이했을 때 어느 뷰에도 대응이 없는(n_refute≥2)
        #   미검증 검출만 확신 FP 로 자른다(REPORT_MASTR "융합 전략 B": S3D ALL F1
        #   0.405→0.413, FP 78→62, BC F1 .354→.400, real 무해). 합의 전 실행이 순서상 결과
        #   동일하며 더 단순하다(prune→hybrid ≡ hybrid→prune). 서버 검출은 원본 해상도라
        #   좌표 스케일 변환이 필요 없다. cand_pools 는 증거 풀이므로 prune 하지 않는다.
        if self.match_prune and len(images) >= 2:
            from models.mastr_recon import client, matching

            pairs = [(i, j) for i in range(len(images)) for j in range(i + 1, len(images))]
            matches = client.run_match_pairs(images, pairs)
            flagged = matching.run_verify(
                view_dets, matches, det_sizes,
                r_mult=matching.R_MULT, min_matches=matching.MIN_MATCHES,
                agree_tol=matching.AGREE_TOL)
            view_dets = matching.prune_dets(flagged)

        # ② 3D 백본 (VGGT forward — 서브클래스가 _run_backbone 을 오버라이드해 교체).
        Z, H, W = self._run_backbone(images)
        WP = Z["world_points"]
        conf = Z["conf"]
        N = WP.shape[0]

        # ③ 바닥 RANSAC 평면 (seg 를 VGGT 해상도로 리사이즈 → FLOOR 점 수집) — 원본 L425-440
        conf_ok = (conf > np.percentile(conf, 20)) if conf is not None \
            else np.ones(WP.shape[:3], bool)
        floor_pts = []
        for i in range(N):
            seg_r = cv2.resize(seg_maps[i].astype(np.int32), (W, H),
                               interpolation=cv2.INTER_NEAREST)
            m = (seg_r == FLOOR) & conf_ok[i]
            if m.sum() > 100:
                floor_pts.append(WP[i][m])
        floor_plane = None
        n_f = d_f = None
        if floor_pts:
            fp = fit_plane_ransac(np.concatenate(floor_pts)[::7])
            if fp is not None:
                # fit_plane_ransac → (n, d, n_in, thresh); lift_detections 는 (n, off) 기대
                n_f, d_f = fp[0], fp[1]
                floor_plane = (n_f, d_f)

        # ④ 뷰별 depth map (가림 검사용) — 원본 L443-446
        depth_maps = []
        for i in range(N):
            R, t = Z["extr"][i][:, :3], Z["extr"][i][:, 3]
            depth_maps.append((WP[i].reshape(-1, 3) @ R.T + t)[:, 2].reshape(H, W))

        # r3d = conf_ok 점군의 5-95 percentile 대각 × frac — 원본 L448-450
        pts_all = WP[conf_ok].reshape(-1, 3)
        lo, hi = np.percentile(pts_all, 5, axis=0), np.percentile(pts_all, 95, axis=0)
        r3d = self.r3d_frac * float(np.linalg.norm(hi - lo))

        # ⑤ lift → cluster → assemble (keep_cluster=True 로 클러스터 참조 보존)
        lifted, passthrough = lift_detections(view_dets, Z, det_sizes, floor_plane)
        clusters = consensus_cluster(lifted, r3d)
        per_view = assemble_hybrid(clusters, Z, det_sizes, depth_maps, cand_pools,
                                   keep_cluster=True)

        # ⑥ 채택된 클러스터 → 3D vertices (median X), id(cluster)→uuid 매핑.
        #    per_view 에 남은 det 들의 cluster 만 채택된 것 (assemble_hybrid 가 확신 FP 제거).
        cluster_id: dict[int, str] = {}
        vertices: list[dict] = []
        cluster_by_key: dict[int, dict] = {}
        for dets in per_view:
            for det in dets:
                c = det["cluster"]
                key = id(c)
                if key not in cluster_id:
                    vid = str(uuid4())
                    cluster_id[key] = vid
                    cluster_by_key[key] = c
                    X = c["X"]
                    vertices.append({"id": vid, "x": float(X[0]),
                                     "y": float(X[1]), "z": float(X[2])})

        # views: per_view det → {image_index, vertex_id, x, y}
        views: list[dict] = []
        for i, dets in enumerate(per_view):
            for det in dets:
                vid = cluster_id[id(det["cluster"])]
                pt = det["pt"]
                views.append({"image_index": i, "vertex_id": vid,
                              "x": float(pt[0]), "y": float(pt[1])})

        # passthrough(lift 불가 저신뢰 검출)는 클러스터가 없어 3D vertex 를 만들 수 없다.
        # 원본은 2D 평가용으로만 유지했으나, 서버 계약(views 는 vertex_id 필수)에선 제외한다.

        # v_up: 바닥 법선의 '위쪽' 부호 보정. ceil 점군이 없으므로 카메라 중심 평균이
        # 바닥보다 위라는 가정 — v_up = n_f * sign(n_f @ (cam_mean - floor_pt)).
        if n_f is not None:
            cam_centers = np.stack([-Z["extr"][i][:, :3].T @ Z["extr"][i][:, 3]
                                    for i in range(N)])
            floor_pt = np.concatenate(floor_pts).mean(0)
            v_up = n_f * float(np.sign(n_f @ (cam_centers.mean(0) - floor_pt) + 1e-9))
        else:
            v_up = np.array([0.0, -1.0, 0.0])

        edges = self._build_edges(cluster_by_key, cluster_id, v_up, r3d)

        meta = {
            "views": [
                {"image_index": i,
                 "extrinsic": Z["extr"][i].tolist(),
                 "intrinsic": Z["intr"][i].tolist(),
                 "proc_hw": [H, W],
                 "orig_hw": [orig_hws[i][0], orig_hws[i][1]]}
                for i in range(N)
            ],
            "floor_plane": ({"n": n_f.tolist(), "d": float(d_f)}
                            if n_f is not None else None),
            "ceil_plane": None,
            "v_up": v_up.tolist() if isinstance(v_up, np.ndarray) else list(v_up),
        }
        # 백본별 메타 확장점 (기본 no-op). MastrHybridModel 은 GA 미터 스케일 블록을 넣는다.
        self._augment_meta(meta, Z, seg_maps, floor_plane, v_up, H, W)
        return {"vertices": vertices, "edges": edges, "views": views, "meta": meta}

    # ── 메타 확장점 (서브클래스 오버라이드; 기본 no-op) ──────────────────
    def _augment_meta(self, meta: dict[str, Any], Z: dict[str, Any],
                      seg_maps: list[np.ndarray],
                      floor_plane: tuple[np.ndarray, float] | None,
                      v_up: np.ndarray, H: int, W: int) -> None:
        """reconstruct 말미에 meta 를 in-place 로 보강한다. VGGT 경로는 아무것도 안 한다."""
        return None

    # ── edges 조립 ──────────────────────────────────────────────────────
    @staticmethod
    def _build_edges(cluster_by_key: dict[int, dict], cluster_id: dict[int, str],
                     v_up: np.ndarray, r3d: float) -> list[dict]:
        """클러스터 → edges.

        (a) 수직 모서리: TC↔BC 를 v_up 직교평면 투영 거리 최소·(r3d*2) 이내로 greedy
            매칭 (각 TC 는 최대 1 BC). 클러스터에 벽 소속 정보가 없어 3D 근접으로 대체.
        (b) TC 끼리·BC 끼리 v_up 직교평면 주성분 1D 정렬 인접 연결 (천장/바닥 아웃라인).
            벽 소속 정보가 없으므로 vggt_recon outline 을 전역 1D 정렬로 단순화했다.
        """
        v = np.asarray(v_up, np.float64)
        v = v / (np.linalg.norm(v) + 1e-12)

        def horiz(X: np.ndarray) -> np.ndarray:
            X = np.asarray(X, np.float64)
            return X - (X @ v) * v  # v_up 직교 성분

        tcs = [(k, c) for k, c in cluster_by_key.items() if c["type"] == TC]
        bcs = [(k, c) for k, c in cluster_by_key.items() if c["type"] == BC]
        edges: list[dict] = []

        # (a) 수직 모서리 greedy 매칭
        used_bc: set[int] = set()
        thresh = r3d * 2.0
        for tk, tc in tcs:
            best_d, best_bk = thresh, None
            for bk, bc in bcs:
                if bk in used_bc:
                    continue
                dist = float(np.linalg.norm(horiz(tc["X"]) - horiz(bc["X"])))
                if dist < best_d:
                    best_d, best_bk = dist, bk
            if best_bk is not None:
                used_bc.add(best_bk)
                edges.append({"start": cluster_id[tk], "end": cluster_id[best_bk]})

        # (b) 타입별 수평 1D 정렬 인접 연결
        def outline(items: list[tuple[int, dict]]) -> None:
            if len(items) < 2:
                return
            pts_h = np.stack([horiz(c["X"]) for _, c in items])
            centered = pts_h - pts_h.mean(0)
            _, _, Vt = np.linalg.svd(centered, full_matrices=False)
            axis = Vt[0]
            order = sorted(range(len(items)), key=lambda m: float(pts_h[m] @ axis))
            for a, b in zip(order, order[1:]):
                ka, kb = items[a][0], items[b][0]
                edges.append({"start": cluster_id[ka], "end": cluster_id[kb]})

        outline(tcs)
        outline(bcs)
        return edges
