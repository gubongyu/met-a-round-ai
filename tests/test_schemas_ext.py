from uuid import UUID, uuid4

from app.domain.models import Room, Vertex
from app.domain.schemas import RoomRequest
from app.domain.schemas.room_schemas import AckResponse
from app.domain.schemas.vertex_schemas import VertexDTO

SRC = UUID("10000000-0000-0000-0000-000000000001")


def test_vertex_dto_source_vertex_id_camel_roundtrip():
    dto = VertexDTO(id=SRC, x=1.0, y=2.0, z=0.0, image_index=0, source_vertex_id=SRC)
    dumped = dto.model_dump(by_alias=True)
    assert dumped["sourceVertexId"] == SRC
    parsed = VertexDTO.model_validate(
        {"id": str(SRC), "x": 1.0, "y": 2.0, "z": 0.0, "imageIndex": 0, "sourceVertexId": str(SRC)}
    )
    assert parsed.source_vertex_id == SRC


def test_vertex_dto_source_vertex_id_defaults_none():
    dto = VertexDTO(id=SRC, x=0.0, y=0.0, z=0.0)
    assert dto.source_vertex_id is None


def test_domain_vertex_and_room_new_fields():
    v = Vertex(x=1.0, y=2.0, z=3.0, source_vertex_id=SRC)
    assert v.source_vertex_id == SRC
    assert Vertex().source_vertex_id is None
    r = Room(recon_meta={"v_up": [0, 0, 1]})
    assert r.recon_meta["v_up"] == [0, 0, 1]
    assert Room().recon_meta is None


def test_room_request_accepts_webhook_url():
    req = RoomRequest.model_validate({
        "roomId": "550e8400-e29b-41d4-a716-446655440000",
        "roomName": "거실",
        "userId": "123e4567-e89b-12d3-a456-426614174000",
        "imagePaths": ["/img/a.jpg"],
        "webhookUrl": "https://be.example.com/api/webhook",
    })
    assert req.webhook_url == "https://be.example.com/api/webhook"


def test_room_request_webhook_url_optional():
    req = RoomRequest.model_validate({
        "roomId": "550e8400-e29b-41d4-a716-446655440000",
        "roomName": "거실",
        "userId": "123e4567-e89b-12d3-a456-426614174000",
        "imagePaths": ["/img/a.jpg"],
    })
    assert req.webhook_url is None


def test_ack_response_serializes_camel():
    ack = AckResponse(room_id=uuid4(), status="ANALYZING")
    data = ack.model_dump(by_alias=True)
    assert set(data) == {"roomId", "status"}


def test_settings_webhook_url_default_empty(monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("WEBHOOK_URL", raising=False)
    assert Settings(_env_file=None).webhook_url == ""
