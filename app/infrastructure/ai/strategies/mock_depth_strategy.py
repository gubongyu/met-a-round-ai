"""
MockDepthStrategy
  GPU 없이 고정된 depth map을 즉시 반환한다.
  실제 DepthAnythingStrategy와 동일한 인터페이스를 구현하므로
  DI 교체만으로 파이프라인 전체 테스트가 가능하다.
"""

import numpy as np

from app.domain.strategies.depth_base import AbstractDepthStrategy


# 반환할 고정 depth 값 (미터 단위)
_FIXED_DEPTH_VALUE = 3.0


class MockDepthStrategy(AbstractDepthStrategy):
    async def load_model(self, checkpoint_path: str) -> None:
        pass  # 로드 불필요

    async def predict(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        return np.full((h, w), _FIXED_DEPTH_VALUE, dtype=np.float32)

    async def predict_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        return [
            np.full(img.shape[:2], _FIXED_DEPTH_VALUE, dtype=np.float32)
            for img in images
        ]
