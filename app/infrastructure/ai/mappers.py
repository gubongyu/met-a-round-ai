"""
Mapper Layer
  AI 모델의 Raw Output을 Domain DTO로 변환하는 로직을 격리한다.
  AI 내부 구현(numpy shape, dict key 이름 등)이 변경되어도
  domain / application 계층은 영향을 받지 않는다.
"""

from uuid import UUID

import numpy as np

from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO


class LayoutMapper:
    """LED2Net / MockLayoutModel Raw Output → VertexDTO, EdgeDTO 목록.

    registration 결과({vertices,edges,views,meta})의 3D vertices/edges 도 같은 dict 계약이라 재사용한다 (views/meta 는 무시).
    """

    @staticmethod
    def to_vertex_dtos(raw_vertices: list[dict]) -> list[VertexDTO]:
        result = []
        for v in raw_vertices:
            result.append(
                VertexDTO(
                    id=UUID(v["id"]),
                    x=float(v["x"]),
                    y=float(v["y"]),
                    z=float(v.get("z", 0.0)),
                )
            )
        return result

    @staticmethod
    def to_edge_dtos(raw_edges: list[dict]) -> list[EdgeDTO]:
        result = []
        for e in raw_edges:
            result.append(
                EdgeDTO(
                    id=UUID(e["id"]) if "id" in e else _new_uuid(),
                    start_vertex_id=UUID(e["start"]),
                    end_vertex_id=UUID(e["end"]),
                )
            )
        return result

    @classmethod
    def map(cls, raw: dict) -> tuple[list[VertexDTO], list[EdgeDTO]]:
        """전체 layout dict를 (vertices, edges) 튜플로 변환한다."""
        return (
            cls.to_vertex_dtos(raw.get("vertices", [])),
            cls.to_edge_dtos(raw.get("edges", [])),
        )

    @staticmethod
    def to_structure_meta(raw: dict) -> dict | None:
        """단일뷰 최종 전략의 구조 메타(폴리라인/벽선/카메라) — 있으면 그대로 전달.

        recon_meta 처럼 JSON 컬럼 저장을 상정한 opaque dict. 소비 계약이 생기기
        전까지 스키마 강제를 하지 않는다 (layout dict 계약의 하위호환 확장).
        """
        st = raw.get("structure")
        if not st:
            return None
        return {"ceiling_polyline": st.get("ceiling_polyline", []),
                "floor_polyline": st.get("floor_polyline", []),
                "wall_edges": st.get("wall_edges", []),
                "camera": st.get("camera")}


class DepthMapper:
    """DepthAnything / MockDepthModel Raw Output → 정규화된 depth 통계."""

    @staticmethod
    def to_stats(depth_map: np.ndarray) -> dict:
        """depth map을 요약 통계로 변환한다 (저장·로깅용)."""
        return {
            "min": float(depth_map.min()),
            "max": float(depth_map.max()),
            "mean": float(depth_map.mean()),
            "shape": list(depth_map.shape),
        }

    @staticmethod
    def normalize(depth_map: np.ndarray, d_min: float = 0.5, d_max: float = 10.0) -> np.ndarray:
        """depth map을 [0, 1] 범위로 정규화한다."""
        clipped = np.clip(depth_map, d_min, d_max)
        return ((clipped - d_min) / (d_max - d_min)).astype(np.float32)


def _new_uuid() -> UUID:
    from uuid import uuid4
    return uuid4()
