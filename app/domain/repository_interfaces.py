from abc import ABC, abstractmethod
from uuid import UUID
from .models import Room


class AbstractRoomRepository(ABC):
    @abstractmethod
    async def save(self, room: Room) -> Room:
        ...

    @abstractmethod
    async def find_by_id(self, room_id: UUID) -> Room | None:
        ...

    @abstractmethod
    async def update(self, room: Room) -> Room:
        ...

    @abstractmethod
    async def delete(self, room_id: UUID) -> None:
        ...
