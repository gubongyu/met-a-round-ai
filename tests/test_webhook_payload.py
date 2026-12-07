import json
from uuid import uuid4

import pytest

from app.domain.schemas.edge_schemas import EdgeDTO
from app.domain.schemas.vertex_schemas import VertexDTO
from app.infrastructure.webhook.payload import (
    build_analysis_payload,
    build_failure_payload,
    build_reconstruction_payload,
)


def _dtos():
    v1, v2 = uuid4(), uuid4()
    vertices = [
        VertexDTO(id=v1, x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=None),
        VertexDTO(id=v2, x=3.0, y=4.0, z=0.0, image_index=0, source_vertex_id=v1),
    ]
    edges = [EdgeDTO(id=uuid4(), start_vertex_id=v1, end_vertex_id=v2)]
    return vertices, edges


def test_analysis_payload_contract():
    room_id = uuid4()
    vertices, edges = _dtos()
    p = build_analysis_payload(room_id, vertices, edges)
    assert set(p) == {
        "aiRoomId", "status", "phase", "roomDataJson", "modelUrl", "fileSizeMb", "format",
    }
    assert p["aiRoomId"] == str(room_id)
    assert p["status"] == "WAITING_FOR_CORRECTION"
    assert p["phase"] == "ANALYZE"
    assert p["modelUrl"] is None and p["fileSizeMb"] is None and p["format"] is None
    # roomDataJson 은 이중 인코딩된 camelCase JSON 문자열
    data = json.loads(p["roomDataJson"])
    assert set(data) == {"aiVertices", "aiEdges"}
    assert data["aiVertices"][0]["imageIndex"] == 0
    assert data["aiVertices"][1]["sourceVertexId"] == str(vertices[0].id)
    assert data["aiEdges"][0]["startVertexId"] == str(vertices[0].id)


def test_reconstruction_payload_contract():
    room_id = uuid4()
    vertices, edges = _dtos()
    p = build_reconstruction_payload(room_id, vertices, edges)
    assert p["status"] == "SUCCESS"
    assert p["phase"] == "RECONSTRUCT"
    data = json.loads(p["roomDataJson"])
    assert set(data) == {"finalVertices", "finalEdges"}


@pytest.mark.parametrize("phase", ["ANALYZE", "RECONSTRUCT"])
def test_failure_payload_contract(phase):
    room_id = uuid4()
    p = build_failure_payload(room_id, phase)
    assert p["status"] == "FAILED"
    assert p["phase"] == phase
    assert p["roomDataJson"] is None
    assert p["aiRoomId"] == str(room_id)
