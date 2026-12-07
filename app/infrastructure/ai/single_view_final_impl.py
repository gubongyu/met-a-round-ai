import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.layout_base import AbstractLayoutStrategy


class FinalSingleViewStrategy(AbstractLayoutStrategy):
    """단일뷰 최종 전략 (tc_boost TC + room_structure BC) layout 구현.

    layout_checkpoint = HAWP .pth, seg_checkpoint = Mask2Former 디렉터리.
    DAV2/LINEA 가중치는 settings.depth_checkpoint / settings.linea_checkpoint.
    GeoCalib·NormalBae 는 자동 로드(torch hub / HF 캐시).
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.single_view_final import SingleViewFinalModel

            settings = get_settings()
            m = SingleViewFinalModel(
                depth_checkpoint=settings.depth_checkpoint,
                linea_checkpoint=settings.linea_checkpoint,
            )
            await asyncio.to_thread(m.load, checkpoint_path, settings.seg_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"단일뷰 최종 모델 로드 실패: {checkpoint_path}") from e

    async def predict(self, image: np.ndarray) -> dict:
        results = await self.predict_batch([image])
        return results[0]

    async def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("FinalSingleView", image_count=len(images)):
                return await asyncio.to_thread(self._model.predict_batch, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("단일뷰 최종 추론 실패") from e
