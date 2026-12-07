"""
MockDepthModel
  - 여러 장의 이미지를 받아 각각에 대한 depth map을 반환한다.
  - 실제 DepthAnything과 동일한 배치 인터페이스(list[np.ndarray] → list[np.ndarray])를 유지하므로
    실 모델로 교체 시 이 파일만 바꾸면 된다.

생성 전략:
  - 이미지 중앙을 가장 가까운 거리(depth 작음), 가장자리를 먼 거리(depth 큼)로 설정
  - 이미지 픽셀값의 밝기(grayscale)를 일부 반영해 표면 굴곡 표현
  - Gaussian 노이즈 추가
  - 반환 범위: [0.5, 10.0] meters (float32)
"""

import numpy as np


class MockDepthModel:
    DEPTH_MIN = 0.5
    DEPTH_MAX = 10.0

    def load(self, checkpoint_path: str) -> None:
        """실 모델 로드를 흉내낸다. Mock이므로 아무 작업도 하지 않는다."""
        pass

    def predict_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """
        Parameters
        ----------
        images : list[np.ndarray]
            H×W×3 uint8 RGB 이미지 목록

        Returns
        -------
        list[np.ndarray]
            이미지별 H×W float32 depth map (단위: meters)
        """
        return [self._predict_single(img) for img in images]

    # ── 내부 구현 ────────────────────────────────────────────────────────

    def _predict_single(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        rng = np.random.default_rng(seed=self._image_seed(image))

        # 1. 방사형 기저(중앙 가까움, 가장자리 멀리)
        cy, cx = h / 2.0, w / 2.0
        ys, xs = np.mgrid[0:h, 0:w]
        radial = np.sqrt(((ys - cy) / cy) ** 2 + ((xs - cx) / cx) ** 2)  # [0, √2]
        radial_norm = radial / radial.max()  # [0, 1]

        # 2. 밝기 기반 미세 변화 (밝은 픽셀 = 멀리 있다고 가정)
        gray = image.mean(axis=2).astype(np.float32) / 255.0  # [0, 1]
        brightness_bias = gray * 0.3

        # 3. Gaussian 노이즈
        noise = rng.normal(0, 0.05, size=(h, w)).astype(np.float32)

        # 4. 합산 후 [DEPTH_MIN, DEPTH_MAX] 로 선형 스케일
        raw = np.clip(radial_norm + brightness_bias + noise, 0.0, 1.0)
        depth = raw * (self.DEPTH_MAX - self.DEPTH_MIN) + self.DEPTH_MIN
        return depth.astype(np.float32)

    @staticmethod
    def _image_seed(image: np.ndarray) -> int:
        """같은 이미지는 항상 같은 결과를 내도록 간단한 seed를 계산한다."""
        return int(image[::max(1, image.shape[0] // 8), ::max(1, image.shape[1] // 8)].sum()) % (2 ** 31)
