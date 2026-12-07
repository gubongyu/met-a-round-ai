"""facade/use case 테스트용 인메모리 테스트 더블."""
from uuid import UUID

import numpy as np

from app.domain.models import Room
from app.domain.repository_interfaces import AbstractRoomRepository


class FakeRoomRepository(AbstractRoomRepository):
    def __init__(self) -> None:
        self.rooms: dict[UUID, Room] = {}

    async def save(self, room: Room) -> Room:
        self.rooms[room.id] = room
        return room

    async def find_by_id(self, room_id: UUID) -> Room | None:
        return self.rooms.get(room_id)

    async def update(self, room: Room) -> Room:
        self.rooms[room.id] = room
        return room

    async def delete(self, room_id: UUID) -> None:
        self.rooms.pop(room_id, None)


class FakeImageHandler:
    async def load(self, path: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)
