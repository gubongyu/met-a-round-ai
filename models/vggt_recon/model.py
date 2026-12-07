"""VggtReconModel — VGGT 멀티뷰 metric 3D → 구조 평면교점 코너 → 3D layout dict.

`~/cv-to-3d-reconstruction`의 best_work(vggt_corners + vggt_plane_corners) 운영점을
서버 Phase 2(정합)로 이식. argparse/GT평가/시각화는 제거하고 순수 추론만 남겼다.

파이프라인:
  ① RGB ndarray 들을 임시 PNG 로 저장 → VGGT 전처리(load_and_preprocess_images) 재사용
  ② VGGT(N뷰) → world_points(공통 metric 좌표) + 카메라 (VGGT 즉시 해제)
  ③ 각 뷰 Mask2Former 분할(VGGT 처리해상도 위) → floor/ceil/wall
  ④ floor·ceil 전역 RANSAC 평면 → 수직축 v_up
  ⑤ 벽 점군 순차 RANSAC → 개별 벽면 평면
  ⑥ 벽쌍 교선 ∩ {천장,바닥} = TC/BC 3D 코너 (검출-free, 가림 우회)

좌표계: VGGT world 좌표(metric, translation scale 정규화). Phase 1 의 z=0 2D 와 달리
실제 3D (x,y,z) 를 돌려준다.
"""
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .corners import plane_intersection_corners
from .planes import extract_wall_planes, fit_plane_ransac
from .projection import project_corners_to_views
from .runner import run_vggt
from .seg import L_CEIL, L_FLOOR, L_WALL, segment, setup_seg_model, to_local_labels


class VggtReconModel:
    """VGGT 멀티뷰 3D 정합 + 평면교점 코너. load(seg_dir) 후 reconstruct(images)."""

    def __init__(
        self,
        conf_pct: float = 30.0,
        max_walls: int = 6,
        vert_tol_deg: float = 25.0,
        plane_thresh_frac: float = 0.012,
        min_wall_frac: float = 0.03,
        gate_frac: float = 0.18,
        region_gate_frac: float = 10.0,  # 기본 OFF (가려진 BC 보존)
        merge_frac: float = 0.04,
    ) -> None:
        self.conf_pct = conf_pct
        self.max_walls = max_walls
        self.vert_tol_deg = vert_tol_deg
        self.plane_thresh_frac = plane_thresh_frac
        self.min_wall_frac = min_wall_frac
        self.gate_frac = gate_frac
        self.region_gate_frac = region_gate_frac
        self.merge_frac = merge_frac
        self.device: torch.device | None = None
        self._seg_proc = None
        self._seg_model = None

    def load(self, seg_dir: str, device: str | None = None) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._seg_proc, self._seg_model = setup_seg_model(seg_dir, self.device)

    # ── 추론 ────────────────────────────────────────────────────────────────

    def reconstruct(self, images: list[np.ndarray]) -> dict[str, Any]:
        """RGB uint8 ndarray N개 → {"vertices": [...], "edges": [...]} (world 3D)."""
        if self._seg_model is None:
            raise RuntimeError("load() 를 먼저 호출하세요.")
        if len(images) == 0:
            return {"vertices": [], "edges": [], "views": [], "meta": None}

        # ① RGB ndarray → 임시 PNG (VGGT 전처리는 파일경로 입력)
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i, rgb in enumerate(images):
                fp = Path(td) / f"view_{i:03d}.png"
                Image.fromarray(rgb).save(fp)
                paths.append(str(fp))
            # seg(Mask2Former) 는 VGGT 와 순차 실행이므로 forward 동안 GPU 에 있을 필요가
            # 없다. 8GB 카드에서 seg(~550MB) 상주가 VGGT peak(DPT head) 와 겹쳐 OOM 을
            # 유발하므로, forward 동안 seg 를 CPU 로 내려 예산 전부를 VGGT 에 양보한다.
            _cuda = self.device is not None and self.device.type == "cuda"
            if _cuda:
                self._seg_model.to("cpu")
                torch.cuda.empty_cache()
            V = run_vggt(paths)  # VGGT forward + 즉시 해제
        # VGGT 해제 후 seg 를 GPU 로 복귀시켜 분할을 수행한다.
        if _cuda:
            self._seg_model.to(self.device)

        imgs, WP = V["images"], V["world_points"]
        conf = V["conf"]
        H, W = V["HW"]
        N = imgs.shape[0]

        # ③ 분할 (VGGT 처리해상도 위에서 → world_points 와 픽셀 정합)
        locals_ = np.stack(
            [
                to_local_labels(
                    segment(Image.fromarray(imgs[i]), self._seg_proc, self._seg_model, self.device)
                )
                for i in range(N)
            ]
        )

        # conf 게이트 + 라벨별 3D 점
        if conf is not None:
            confmask = conf >= np.percentile(conf, self.conf_pct)
        else:
            confmask = np.ones((N, H, W), bool)
        finite = np.isfinite(WP).all(-1)

        def gather(label):
            return WP[(locals_ == label) & confmask & finite]

        floor_pts, ceil_pts, wall_pts = gather(L_FLOOR), gather(L_CEIL), gather(L_WALL)
        if len(floor_pts) < 50 or len(wall_pts) < 50:
            return {"vertices": [], "edges": [], "views": [], "meta": None}

        # ④ 평면 + 수직축
        scene_diag = float(
            np.linalg.norm(np.percentile(floor_pts, 95, 0) - np.percentile(floor_pts, 5, 0))
        )
        pth = self.plane_thresh_frac * scene_diag
        fr = fit_plane_ransac(floor_pts, thresh=pth)
        if fr is None:
            return {"vertices": [], "edges": [], "views": [], "meta": None}
        cr = fit_plane_ransac(ceil_pts, thresh=pth) if len(ceil_pts) > 50 else None
        n_f, d_f = fr[0], fr[1]
        up_ref = (ceil_pts.mean(0) - floor_pts.mean(0)) if len(ceil_pts) else np.array([0, -1, 0.0])
        v_up = n_f * np.sign(n_f @ up_ref + 1e-9)
        floor = {"n": n_f, "d": d_f, "pts": floor_pts}
        ceil = {"n": cr[0], "d": cr[1], "pts": ceil_pts} if cr else None

        # ⑤ 벽면 평면
        walls = extract_wall_planes(
            wall_pts, v_up, pth, max_planes=self.max_walls,
            min_frac=self.min_wall_frac, vert_tol_deg=self.vert_tol_deg,
        )

        # ⑥ 벽쌍 교선 ∩ {천장,바닥} = TC/BC 3D
        corners3d = plane_intersection_corners(
            walls, floor, ceil, v_up, scene_diag,
            gate_frac=self.gate_frac, merge_frac=self.merge_frac,
            vert_align_deg=self.vert_tol_deg, region_gate_frac=self.region_gate_frac,
        )
        layout = self._to_layout(corners3d, v_up)
        orig_hws = [(int(im.shape[0]), int(im.shape[1])) for im in images]
        layout["views"] = project_corners_to_views(
            layout["vertices"], V["extr"], V["intr"], (H, W), orig_hws
        )
        layout["meta"] = {
            "views": [
                {
                    "image_index": i,
                    "extrinsic": V["extr"][i].tolist(),
                    "intrinsic": V["intr"][i].tolist(),
                    "proc_hw": [H, W],
                    "orig_hw": [orig_hws[i][0], orig_hws[i][1]],
                }
                for i in range(N)
            ],
            "floor_plane": {"n": n_f.tolist(), "d": float(d_f)},
            "ceil_plane": ({"n": cr[0].tolist(), "d": float(cr[1])} if cr else None),
            "v_up": v_up.tolist(),
        }
        return layout

    # ── 코너 3D → layout dict (vertices/edges) ────────────────────────────────

    @staticmethod
    def _to_layout(corners3d: dict, v_up: np.ndarray) -> dict[str, Any]:
        """TC/BC 3D 코너 → vertices(world x,y,z) + edges(수직모서리 + 천장/바닥 아웃라인)."""
        from uuid import uuid4

        verts: list[dict] = []
        edges: list[dict] = []
        # 코너별 vertex id 부여
        tc_ids: dict[int, str] = {}  # idx in corners3d['tc'] -> vertex id
        bc_ids: dict[int, str] = {}

        def add_vertex(X: np.ndarray) -> str:
            vid = str(uuid4())
            verts.append({"id": vid, "x": float(X[0]), "y": float(X[1]), "z": float(X[2])})
            return vid

        for k, c in enumerate(corners3d["tc"]):
            tc_ids[k] = add_vertex(c["X"])
        for k, c in enumerate(corners3d["bc"]):
            bc_ids[k] = add_vertex(c["X"])

        def add_edge(a: str, b: str) -> None:
            if a != b:
                edges.append({"start": a, "end": b})

        # 수직 모서리: 같은 벽쌍의 TC ↔ BC
        for ti, ct in enumerate(corners3d["tc"]):
            for bi, cb in enumerate(corners3d["bc"]):
                if ct["walls"] == cb["walls"]:
                    add_edge(tc_ids[ti], bc_ids[bi])

        # 천장/바닥 아웃라인: 같은 벽 평면을 공유하는 코너를, 벽면 수평방향으로 정렬해 인접 연결
        def outline(corners: list[dict], ids: dict[int, str]) -> None:
            # 벽 index → 그 벽을 공유하는 코너 [(scalar, vid)]
            by_wall: dict[int, list] = {}
            for k, c in enumerate(corners):
                for w in c["walls"]:
                    by_wall.setdefault(w, []).append((k, c["X"]))
            for w, items in by_wall.items():
                if len(items) < 2:
                    continue
                # 벽면 수평방향 = v_up 직교 성분 기준 정렬 (단순: 좌표를 v_up 직교평면으로 투영해 1D 정렬)
                ref = items[0][1]
                # 수평 방향축: 코너 분산이 가장 큰 축을 v_up 직교평면에서 취함
                pts = np.array([x for _, x in items]) - ref
                pts_h = pts - np.outer(pts @ v_up, v_up)  # v_up 직교 성분
                if len(pts_h) >= 2:
                    _, _, Vt = np.linalg.svd(pts_h, full_matrices=False)
                    axis = Vt[0]
                else:
                    axis = np.array([1.0, 0.0, 0.0])
                order = sorted(range(len(items)), key=lambda m: float(pts_h[m] @ axis))
                for a, b in zip(order, order[1:]):
                    add_edge(ids[items[a][0]], ids[items[b][0]])

        outline(corners3d["tc"], tc_ids)
        outline(corners3d["bc"], bc_ids)
        return {"vertices": verts, "edges": edges}
