from app.domain.schemas.base import CamelModel
from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO


class CorrectionRequestDTO(CamelModel):
    vertices: list[VertexDTO]
    edges: list[EdgeDTO]

    model_config = {
        "json_schema_extra": {
            "example": {
                "vertices": [
                    {"id": "aaaaaaaa-0000-0000-0000-000000000001", "x": 120.0, "y": 365.0, "z": 0.0,
                     "imageIndex": 0, "sourceVertexId": "10000000-0000-0000-0000-000000000001"},
                    {"id": "aaaaaaaa-0000-0000-0000-000000000002", "x": 640.0, "y": 900.0, "z": 0.0,
                     "imageIndex": 0, "sourceVertexId": None},
                ],
                "edges": [
                    {
                        "id": "bbbbbbbb-0000-0000-0000-000000000001",
                        "startVertexId": "aaaaaaaa-0000-0000-0000-000000000001",
                        "endVertexId": "aaaaaaaa-0000-0000-0000-000000000002",
                    },
                ],
            }
        }
    }


class TaskResponse(CamelModel):
    task_id: str
    status: str
