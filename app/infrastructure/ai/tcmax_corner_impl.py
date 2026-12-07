import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.layout_base import AbstractLayoutStrategy


class TcMaxCornerStrategy(AbstractLayoutStrategy):
    """tc_max(HAWP junction + 천장 폴리라인 융합) 기반 단일이미지 TC 코너 검출 전략.

    layout_checkpoint = HAWP 가중치(.pth), seg_checkpoint = Mask2Former 로컬 디렉터리.
    HawpCornerStrategy 와 동일한 가중치/로딩 계약 — 검출 경로만 tc_max 운영점(A+C).
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.tcmax_corner import TcMaxCornerModel

            settings = get_settings()
            m = TcMaxCornerModel()
            # 무거운 가중치 로드는 스레드 풀로 오프로드
            await asyncio.to_thread(m.load, checkpoint_path, settings.seg_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"tc_max 코너 모델 로드 실패: {checkpoint_path}") from e

    async def predict(self, image: np.ndarray) -> dict:
        results = await self.predict_batch([image])
        return results[0]

    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("TcMaxCorner", image_count=len(images)):
                return await asyncio.to_thread(self._model.predict_batch, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("tc_max 코너 추론 실패") from e
