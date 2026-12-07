from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """모든 API DTO의 공용 베이스.

    내부 Python은 snake_case를 유지하고, JSON 직렬화 경계에서만 camelCase로 노출한다
    (Spring Boot 백엔드 RoomDto.kt 계약과 키 정합).

    - alias_generator: room_id -> roomId (직렬화 / OpenAPI 스키마)
    - populate_by_name: 입력은 snake_case/camelCase 둘 다 허용 (점진 전환·하위호환)
    - from_attributes: ORM/도메인 객체 -> DTO 변환 허용

    FastAPI는 response_model_by_alias=True가 기본이라 응답이 자동으로 camelCase로 나간다.
    필드명 자체가 Spring과 다른 경우(name -> roomName)는 각 필드에 명시적 alias를 둔다.
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )
