"""
MockLayoutModel
  - 여러 장의 이미지를 받아 각각에 대한 방(Room) layout을 반환한다.
  - 실제 LED2Net과 동일한 배치 인터페이스(list[np.ndarray] → list[dict])를 유지하므로
    실 모델로 교체 시 이 파일만 바꾸면 된다.

반환 형식 (이미지 1장당):
  {
    "vertices": [{"id": str(UUID), "x": float, "y": float, "z": float}, ...],
    "edges":    [{"start": str(UUID), "end": str(UUID)}, ...]
  }

좌표계:
  - x: 가로 (픽셀), y: 세로 (픽셀), z: 깊이 (픽셀 환산)
  - 바닥 4꼭짓점(z=0) + 천장 4꼭짓점(z=room_height) = 총 8 vertices
  - 바닥 4변 + 천장 4변 + 기둥(vertical) 4개 = 총 12 edges

생성 전략:
  - 이미지 너비/높이로 방 크기를 추정 (너비 → 가로/깊이, 높이 → 방 높이)
  - 이미지 픽셀 평균값으로 seed를 고정해 재현성 보장
  - 방 비율에 소폭의 랜덤 변동을 주어 단조롭지 않게 생성
"""

import uuid
import numpy as np


class MockLayoutModel:
    def load(self, checkpoint_path: str) -> None:
        """실 모델 로드를 흉내낸다. Mock이므로 아무 작업도 하지 않는다."""
        pass

    def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        """
        Parameters
        ----------
        images : list[np.ndarray]
            H×W×3 uint8 RGB 이미지 목록

        Returns
        -------
        list[dict]
            이미지별 layout dict — vertices / edges 포함
        """
        return [self._predict_single(img) for img in images]

    # ── 내부 구현 ────────────────────────────────────────────────────────

    def _predict_single(self, image: np.ndarray) -> dict:
        h, w = image.shape[:2]
        rng = np.random.default_rng(seed=self._image_seed(image))

        # 방 치수 추정 (이미지 크기 기반, ±15% 랜덤 변동)
        jitter = lambda base: float(base * (1.0 + rng.uniform(-0.15, 0.15)))
        room_w = jitter(w)
        room_d = jitter(w * 0.8)       # 깊이 ≈ 너비의 80%
        room_h = jitter(h * 0.6)       # 방 높이 ≈ 이미지 높이의 60%

        # 8개 꼭짓점 생성
        # 바닥(z=0): 앞좌(FL), 앞우(FR), 뒤우(BR), 뒤좌(BL)
        # 천장(z=room_h): 동일 순서
        corners_2d = [
            (0.0,   0.0),    # FL
            (room_w, 0.0),   # FR
            (room_w, room_d),# BR
            (0.0,   room_d), # BL
        ]

        floor_verts   = [{"id": str(uuid.uuid4()), "x": x, "y": y, "z": 0.0}      for x, y in corners_2d]
        ceiling_verts = [{"id": str(uuid.uuid4()), "x": x, "y": y, "z": room_h}   for x, y in corners_2d]
        vertices = floor_verts + ceiling_verts  # index 0-3: floor, 4-7: ceiling

        # 12개 엣지 생성
        def edge(a: dict, b: dict) -> dict:
            return {"start": a["id"], "end": b["id"]}

        edges = (
            # 바닥 테두리 (4)
            [edge(floor_verts[i], floor_verts[(i + 1) % 4]) for i in range(4)]
            # 천장 테두리 (4)
            + [edge(ceiling_verts[i], ceiling_verts[(i + 1) % 4]) for i in range(4)]
            # 기둥 (바닥 ↔ 천장, 4)
            + [edge(floor_verts[i], ceiling_verts[i]) for i in range(4)]
        )

        return {"vertices": vertices, "edges": edges}

    @staticmethod
    def _image_seed(image: np.ndarray) -> int:
        return int(image[::max(1, image.shape[0] // 8), ::max(1, image.shape[1] // 8)].sum()) % (2 ** 31)
