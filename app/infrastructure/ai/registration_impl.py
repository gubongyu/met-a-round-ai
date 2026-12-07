import asyncio

import numpy as np

from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.registration_base import AbstractRegistrationStrategy


class RegistrationStrategy(AbstractRegistrationStrategy):
    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.mock_registration import MockRegistrationModel

            m = MockRegistrationModel()
            m.load(checkpoint_path)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"Registration 모델 로드 실패: {checkpoint_path}") from e

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("Registration", image_count=len(images)):
                return await asyncio.to_thread(self._model.register, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("Registration 추론 실패") from e
