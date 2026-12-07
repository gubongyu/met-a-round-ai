import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.registration_base import AbstractRegistrationStrategy


class MastrHybridStrategy(AbstractRegistrationStrategy):
    """MASt3R sparse-GA 백본 하이브리드 정합 전략 (전략 A).

    hybrid_consensus 와 동일한 단일뷰 검출 × 3D 합의 파이프라인이되, 3D 백본만
    VGGT → MASt3R sparse-GA 로 교체한다(_run_backbone). GA world_points 는 이미
    미터라 코너 좌표가 앵커 없이 미터로 나오고(meta.metric), 실험에서 real 코너
    출력이 VGGT 와 정확 동률(ALL 0.623)이었다(백본 무관성 실증). HAWP 가중치는
    settings.layout_checkpoint 재사용, seg 는 settings.seg_checkpoint. match_prune
    는 hybrid_consensus 와 공유(HYBRID_MATCH_PRUNE) — A×B 결합 가능.
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.mastr_recon.model import MastrHybridModel

            settings = get_settings()
            m = MastrHybridModel(match_prune=settings.hybrid_match_prune)
            # HAWP ckpt = layout_checkpoint 재사용, seg = seg_checkpoint.
            await asyncio.to_thread(
                m.load, settings.layout_checkpoint, settings.seg_checkpoint
            )
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"MASt3R 하이브리드 모델 로드 실패: {checkpoint_path}") from e

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("MastrHybrid", image_count=len(images)):
                return await asyncio.to_thread(self._model.reconstruct, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("MASt3R 하이브리드 정합 추론 실패") from e
