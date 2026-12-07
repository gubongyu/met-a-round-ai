import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.registration_base import AbstractRegistrationStrategy


class VggtRegistrationStrategy(AbstractRegistrationStrategy):
    """VGGT 멀티뷰 metric 3D 평면교점 기반 Phase 2 정합 전략.

    입력 이미지(RGB) 들을 VGGT 에 넣어 공통 좌표계 pointmap + 카메라를 회귀하고,
    Mask2Former 분할로 바닥/천장/벽 평면을 적합해 벽쌍 교선 ∩ {천장,바닥} = TC/BC
    3D 코너를 해석적으로 복원한다. depth_maps/layouts 는 사용하지 않는다(VGGT 가 자체
    geometry 를 생성). VGGT 가중치는 HuggingFace(`facebook/VGGT-1B`)에서 로드,
    seg 가중치는 settings.seg_checkpoint.
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.vggt_recon import VggtReconModel

            settings = get_settings()
            m = VggtReconModel()
            # seg(Mask2Former) 만 상주 로드. VGGT 가중치는 register() 시 지연 로드 후 즉시 해제
            # (8GB GPU 에서 layout/depth 모델과 영구 동시상주 회피).
            await asyncio.to_thread(m.load, settings.seg_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"VGGT 정합 모델 로드 실패: {checkpoint_path}") from e

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("VggtRegistration", image_count=len(images)):
                return await asyncio.to_thread(self._model.reconstruct, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("VGGT 정합 추론 실패") from e
