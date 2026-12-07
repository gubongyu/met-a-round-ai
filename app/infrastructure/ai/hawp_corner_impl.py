import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.layout_base import AbstractLayoutStrategy


class HawpCornerStrategy(AbstractLayoutStrategy):
    """HAWP + Mask2Former 기반 단일이미지 구조 코너 검출 layout 전략.

    layout_checkpoint = HAWP 가중치(.pth), seg_checkpoint = Mask2Former 로컬 디렉터리.
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.hawp_corner import HawpCornerModel

            settings = get_settings()
            m = HawpCornerModel()
            # 무거운 가중치 로드는 스레드 풀로 오프로드
            await asyncio.to_thread(m.load, checkpoint_path, settings.seg_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"HAWP 코너 모델 로드 실패: {checkpoint_path}") from e

    async def predict(self, image: np.ndarray) -> dict:
        results = await self.predict_batch([image])
        return results[0]

    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("HawpCorner", image_count=len(images)):
                return await asyncio.to_thread(self._model.predict_batch, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("HAWP 코너 추론 실패") from e
