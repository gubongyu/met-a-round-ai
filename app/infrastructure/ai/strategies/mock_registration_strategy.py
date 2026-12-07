"""
MockRegistrationStrategy
  GPU 없이 MockRegistrationModel 의 결정적 박스+투영 결과를 즉시 반환한다.
"""

import numpy as np

from app.domain.strategies.registration_base import AbstractRegistrationStrategy
from models.mock_registration import MockRegistrationModel


class MockRegistrationStrategy(AbstractRegistrationStrategy):
    def __init__(self) -> None:
        self._model = MockRegistrationModel()

    async def load_model(self, checkpoint_path: str) -> None:
        pass

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        return self._model.register(images)
