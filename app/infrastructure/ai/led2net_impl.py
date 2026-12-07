import asyncio

import numpy as np

from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.layout_base import AbstractLayoutStrategy


class Led2NetStrategy(AbstractLayoutStrategy):
    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.mock_layout import MockLayoutModel

            m = MockLayoutModel()
            m.load(checkpoint_path)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"LED2Net 모델 로드 실패: {checkpoint_path}") from e

    async def predict(self, image: np.ndarray) -> dict:
        results = await self.predict_batch([image])
        return results[0]

    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("LED2Net", image_count=len(images)):
                return await asyncio.to_thread(self._model.predict_batch, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("LED2Net 추론 실패") from e
