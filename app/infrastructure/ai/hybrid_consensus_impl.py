import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.registration_base import AbstractRegistrationStrategy


class HybridConsensusStrategy(AbstractRegistrationStrategy):
    """단일뷰 최종 검출 × VGGT 3D 합의 Phase 2 정합 전략.

    뷰마다 단일뷰 최종 운영점(SingleViewFinalModel)으로 TC/BC 를 검출하고, VGGT
    공통 3D 좌표계 위에서 뷰 간 합의로 병합한다(뷰-의존 FP 제거·후보 승격 transfer,
    가려진 BC 는 ray∩바닥평면). depth_maps/layouts 는 사용하지 않는다(images 만 사용).
    HAWP 가중치는 settings.layout_checkpoint 재사용, seg 는 settings.seg_checkpoint.
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.hybrid_consensus import HybridConsensusModel

            settings = get_settings()
            m = HybridConsensusModel(match_prune=settings.hybrid_match_prune)
            # HAWP ckpt = layout_checkpoint 재사용, seg = seg_checkpoint.
            await asyncio.to_thread(
                m.load, settings.layout_checkpoint, settings.seg_checkpoint
            )
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"하이브리드 합의 모델 로드 실패: {checkpoint_path}") from e

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("HybridConsensus", image_count=len(images)):
                return await asyncio.to_thread(self._model.reconstruct, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("하이브리드 합의 정합 추론 실패") from e
