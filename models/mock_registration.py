"""
MockRegistrationModel
  GPU 없이 기하-결정적 3D 박스(4m×3m×2.5m, z-up) + 뷰별 핀홀 투영 + 카메라/평면 메타를 반환한다.
  registration 포트 신계약 {"vertices","edges","views","meta"} 의 CI-안전 구현.
  카메라는 방 밖 (2, -5-0.5i, 1.25) 에서 +y 방향을 응시 — 8코너 전부 전방·프레임 내.
  코너 id 는 register() 호출마다 새 uuid4 — 좌표는 결정적이되 방마다 고유해 DB PK 충돌을 피한다.
"""

from uuid import uuid4

import numpy as np

# 바닥 4 + 천장 4 (좌표만 고정 — 결정성; id 는 register() 마다 생성)
_BOX: list[tuple[float, float, float]] = [
    (0.0, 0.0, 0.0),
    (4.0, 0.0, 0.0),
    (4.0, 3.0, 0.0),
    (0.0, 3.0, 0.0),
    (0.0, 0.0, 2.5),
    (4.0, 0.0, 2.5),
    (4.0, 3.0, 2.5),
    (0.0, 3.0, 2.5),
]
# 바닥 아웃라인 4 + 천장 아웃라인 4 + 수직 모서리 4
_EDGE_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0),
               (4, 5), (5, 6), (6, 7), (7, 4),
               (0, 4), (1, 5), (2, 6), (3, 7)]

_INTR = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
_PROC_HW = (480, 640)
# cam z축=world +y, cam x축=world +x, cam y축=world -z (이미지 y가 아래로)
_R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class MockRegistrationModel:
    def load(self, checkpoint_path: str) -> None:
        pass

    def register(self, images: list[np.ndarray]) -> dict:
        """RGB 이미지 N개 → {"vertices","edges","views","meta"} (기하 결정적, id 는 uuid4)."""
        ids = [str(uuid4()) for _ in _BOX]  # 코너별 고유 id — 방마다 새로 생성
        vertices = [{"id": ids[k], "x": x, "y": y, "z": z}
                    for k, (x, y, z) in enumerate(_BOX)]
        edges = [{"start": ids[a], "end": ids[b]} for a, b in _EDGE_PAIRS]

        views: list[dict] = []
        meta_views: list[dict] = []
        ph, pw = _PROC_HW
        for i, img in enumerate(images):
            cam_center = np.array([2.0, -5.0 - 0.5 * i, 1.25])
            extr = np.hstack([_R, (-_R @ cam_center).reshape(3, 1)])
            oh, ow = int(img.shape[0]), int(img.shape[1])
            sx, sy = ow / pw, oh / ph
            for k, (x, y, z) in enumerate(_BOX):
                vid = ids[k]
                x_cam = _R @ np.array([x, y, z]) + extr[:, 3]
                if x_cam[2] <= 1e-9:
                    continue
                uv = _INTR @ (x_cam / x_cam[2])
                u, v = float(uv[0]), float(uv[1])
                if not (0.0 <= u < pw and 0.0 <= v < ph):
                    continue
                views.append({"image_index": i, "vertex_id": vid, "x": u * sx, "y": v * sy})
            meta_views.append({
                "image_index": i,
                "extrinsic": extr.tolist(),
                "intrinsic": _INTR.tolist(),
                "proc_hw": [ph, pw],
                "orig_hw": [oh, ow],
            })

        meta = {
            "views": meta_views,
            "floor_plane": {"n": [0.0, 0.0, 1.0], "d": 0.0},
            "ceil_plane": {"n": [0.0, 0.0, 1.0], "d": -2.5},
            "v_up": [0.0, 0.0, 1.0],
        }
        return {"vertices": vertices, "edges": edges, "views": views, "meta": meta}
