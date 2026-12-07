from ..models import Vertex


class CoordinateService:
    """좌표 변환 및 정밀도 계산 도메인 서비스."""

    def normalize(self, vertex: Vertex, width: float, height: float) -> Vertex:
        return Vertex(id=vertex.id, x=vertex.x / width, y=vertex.y / height, z=vertex.z)

    def scale(self, vertex: Vertex, scale_factor: float) -> Vertex:
        return Vertex(
            id=vertex.id,
            x=vertex.x * scale_factor,
            y=vertex.y * scale_factor,
            z=vertex.z * scale_factor,
        )
