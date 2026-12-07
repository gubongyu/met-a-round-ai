from abc import ABC, abstractmethod

import numpy as np


class AbstractLayoutStrategy(ABC):
    @abstractmethod
    async def predict(self, image: np.ndarray) -> dict:
        """단일 이미지의 layout(vertices, edges)을 예측한다."""
        ...

    @abstractmethod
    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        """여러 이미지를 배치로 처리한다."""
        ...

    @abstractmethod
    async def load_model(self, checkpoint_path: str) -> None:
        """체크포인트 파일로부터 모델 가중치를 로드한다."""
        ...
