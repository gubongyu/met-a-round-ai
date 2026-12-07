from abc import ABC, abstractmethod

import numpy as np


class AbstractRegistrationStrategy(ABC):
    @abstractmethod
    async def register(
        self,
        images: list[np.ndarray],
        depth_maps: list[np.ndarray],
        layouts: list[dict],
    ) -> dict:
        """
        복수 이미지(+depth+layout)를 받아 통합 3D 좌표를 반환한다.

        Parameters
        ----------
        images : list[np.ndarray]
            이미지별 RGB uint8 ndarray. VGGT 같은 멀티뷰 정합기는 이 원본 이미지에서
            카메라·depth·pointmap 을 자체 회귀한다.
        depth_maps : list[np.ndarray]
            이미지별 H×W float32 depth map (수동/mock 정합기용)
        layouts : list[dict]
            이미지별 layout dict (vertices / edges)

        Returns
        -------
        dict
            {
              "vertices": [{"id","x","y","z"}, ...],   # 공통 3D 좌표계 (world)
              "edges":    [{"start","end"}, ...],       # 3D vertex id 참조
              "views":    [{"image_index","vertex_id","x","y"}, ...],
                  # 3D vertex 의 뷰별 투영 — 원본 이미지 픽셀 좌표, 가시성 게이트 통과분만
              "meta":     {  # 수정본 3D lift 용 (없으면 None)
                "views": [{"image_index","extrinsic"(3x4),"intrinsic"(3x3),
                           "proc_hw":[H,W],"orig_hw":[H0,W0]}, ...],
                "floor_plane": {"n":[x,y,z],"d":float},   # n·X + d = 0
                "ceil_plane":  {"n":...,"d":...} | None,
                "v_up": [x,y,z],
              },
            }
            depth_maps/layouts 인자는 레거시 — 신규 구현은 images 만 사용한다.
        """
        ...

    @abstractmethod
    async def load_model(self, checkpoint_path: str) -> None:
        ...
