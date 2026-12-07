import asyncio

import numpy as np

from app.core.config import get_settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logger import measure
from app.domain.strategies.registration_base import AbstractRegistrationStrategy


class Da3FootprintRegistrationStrategy(AbstractRegistrationStrategy):
    """DA3 멀티뷰 top-down footprint 기반 Phase 2 정합 전략.

    입력 이미지(RGB)들을 Depth-Anything-3 에 한 번에 넣어 공통 좌표계 depth+카메라를
    회귀하고, Mask2Former 분할 + GeoCalib 중력으로 top-down 평면에서 벽선(NHH:
    법선-투표 Hough)을 뽑아 뷰 간 병합·폐합해 닫힌 방 footprint 를 만든다. 폴리곤
    정점 × {바닥 hf, 천장 hc} = 3D 코너. depth_maps/layouts 는 사용하지 않는다.

    좌표는 VGGT 전략처럼 상대 스케일(DA3 world scale) — metric 앵커(Depth Pro)는
    적용하지 않는다(서버 계약은 상대 좌표). seg 가중치만 상주 로드, DA3/GeoCalib
    가중치는 register() 시 지연 로드 후 즉시 해제(VRAM 예산 준수).
    """

    def __init__(self) -> None:
        self._model = None

    async def load_model(self, checkpoint_path: str) -> None:
        try:
            from models.da3_footprint import Da3FootprintModel

            settings = get_settings()
            m = Da3FootprintModel(
                corner_mix=settings.da3_corner_mix, metric=settings.da3_metric
            )
            # seg(Mask2Former) 상주 로드 + (corner_mix="hawp" 면) HAWP wireframe 가중치.
            #   layout_checkpoint 를 HAWP .pth 로 사용(HawpCornerStrategy 와 동일 관례).
            #   DA3/GeoCalib 가중치는 register() 시 지연 로드 후 즉시 해제(8GB 예산).
            await asyncio.to_thread(m.load, settings.seg_checkpoint, settings.layout_checkpoint)
            self._model = m
        except Exception as e:
            raise ModelLoadError(f"DA3 footprint 정합 모델 로드 실패: {checkpoint_path}") from e

    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        if self._model is None:
            raise ModelInferenceError("모델이 로드되지 않았습니다. load_model()을 먼저 호출하세요.")
        try:
            async with measure("Da3FootprintRegistration", image_count=len(images)):
                return await asyncio.to_thread(self._model.reconstruct, images)
        except ModelInferenceError:
            raise
        except Exception as e:
            raise ModelInferenceError("DA3 footprint 정합 추론 실패") from e
