"""MastrHybridModel — hybrid_consensus 의 3D 백본을 MASt3R sparse-GA 로 교체 (전략 A).

`HybridConsensusModel` 을 상속해 기하 스테이지(_run_backbone)만 오버라이드한다.
뷰별 단일뷰 검출·바닥 RANSAC·lift·합의·edges·계약 조립은 부모 것을 100% 재사용한다.

근거 (REPORT_MASTR "백본 교체 실험 A"): hybrid 코너 출력이 VGGT 와 정확 동률
(real ALL 0.623/TC 0.636/BC 0.588, Δ0.000) — consensus 순수 기하는 백본 무관.
부가로 GA world_points 는 이미 **미터**라 코너 좌표가 앵커 없이 미터로 나온다
(천장고 backbone-lift: room1 2.198m, room4 2.428m — 연구 Task7 대비 ≤6%).

offload 결정: MASt3R 추론은 client.run_ga 가 **subprocess** 로 GPU 를 독점 소유한다
(worker 종료 시 해제). 서브프로세스 실행 중 인프로세스 단일뷰 모델은 상주 ~0.9GB,
MASt3R GA peak ~2.9GB → 합 <8GB 예산 안이라 오프로드가 필수는 아니다. 그럼에도
부모의 offload/restore 헬퍼를 그대로 호출한다 — (1) VGGT 경로와 안전 마진 일관성,
(2) 다중 요청/동시성에서 VRAM 여유 확보. subprocess GPU 는 부모 헬퍼가 건드리지 않는다.

`match_prune` kwarg 는 부모에서 그대로 상속된다(A×B 결합 가능): GA 백본 위에서도
VGGT 합의 전 MASt3R match-prune 스테이지가 동작한다.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from models.hawp_corner.labels import CEILING
from models.hybrid_consensus.model import HybridConsensusModel
from models.vggt_recon.planes import fit_plane_ransac

from . import adapter, client


class MastrHybridModel(HybridConsensusModel):
    """MASt3R sparse-GA 백본 hybrid — 코너 좌표가 앵커 없이 GA 미터."""

    # ── 3D 백본 교체 (VGGT → MASt3R GA) ─────────────────────────────────
    def _run_backbone(self, images: list[np.ndarray]) -> tuple[dict[str, Any], int, int]:
        """N개 RGB → MASt3R GA → VGGT-Z dict + (H, W).

        client.run_ga(subprocess, GPU 독점) → adapter.ga_to_z(순수 numpy 변환).
        subprocess 는 자체 GPU 를 소유하므로 부모의 offload/restore 는 안전 마진용.
        """
        self._offload_single_view()
        try:
            ga = client.run_ga(images)
        finally:
            self._restore_single_view()
        Z = adapter.ga_to_z(ga)
        H, W = int(Z["world_points"].shape[1]), int(Z["world_points"].shape[2])
        return Z, H, W

    # ── meta 확장: GA 미터 스케일 + 천장고 ──────────────────────────────
    def _augment_meta(self, meta: dict[str, Any], Z: dict[str, Any],
                      seg_maps: list[np.ndarray],
                      floor_plane: tuple[np.ndarray, float] | None,
                      v_up: np.ndarray, H: int, W: int) -> None:
        """GA metric 프레임임을 meta.metric 에 명시하고, 가능하면 천장고를 계산한다."""
        metric: dict[str, Any] = {
            "scale_source": "mastr_ga_metric",
            "unit": "meters",
            "note": "GA metric frame; focal ~1.2x bias → ±20% until tape-measure GT",
        }
        ceil_h = self._ceiling_height_m(Z, seg_maps, floor_plane, H, W)
        if ceil_h is not None:
            metric["ceiling_height_m"] = ceil_h
        meta["metric"] = metric

    @staticmethod
    def _ceiling_height_m(Z: dict[str, Any], seg_maps: list[np.ndarray],
                          floor_plane: tuple[np.ndarray, float] | None,
                          H: int, W: int) -> float | None:
        """CEILING seg 점군을 평면 적합 → 바닥 법선 방향으로 두 평면 간 거리(미터).

        바닥 평면이 없거나 천장 점/적합 실패 시 None (키 생략).
        """
        if floor_plane is None:
            return None
        WP = Z["world_points"]
        conf = Z["conf"]
        conf_ok = (conf > np.percentile(conf, 20)) if conf is not None \
            else np.ones(WP.shape[:3], bool)
        ceil_pts = []
        for i in range(WP.shape[0]):
            seg_r = cv2.resize(seg_maps[i].astype(np.int32), (W, H),
                               interpolation=cv2.INTER_NEAREST)
            m = (seg_r == CEILING) & conf_ok[i]
            if m.sum() > 100:
                ceil_pts.append(WP[i][m])
        if not ceil_pts:
            return None
        ceil_all = np.concatenate(ceil_pts)
        # 평면 적합은 천장이 실제 평면인지 검증하는 게이트로만 쓴다(적합 실패 → None).
        if fit_plane_ransac(ceil_all[::7]) is None:
            return None
        n_f, d_f = floor_plane
        # 천장 점군 중앙점을 바닥 평면에 대입한 부호거리 = 방 높이(두 평면 근사 평행).
        ceil_c = ceil_all.mean(0)
        n_f = np.asarray(n_f, np.float64)
        h = abs(float(n_f @ ceil_c + d_f)) / (float(np.linalg.norm(n_f)) + 1e-12)
        # 방 높이가 비물리적이면(GA 스케일 이상) 버린다.
        if not (0.5 < h < 20.0):
            return None
        return round(h, 3)
