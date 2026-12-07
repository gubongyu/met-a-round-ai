from uuid import UUID

from app.infrastructure.redis.task_queue import TaskQueue


class StartReconstruction:
    """Phase 2 정합 요청을 비동기 큐에 등록하고 task_id를 반환한다."""

    def __init__(self, task_queue: TaskQueue) -> None:
        self._queue = task_queue

    async def execute(self, room_id: UUID) -> str:
        return await self._queue.enqueue(
            task_name="reconstruction.reconstruct_3d",
            payload={"room_id": str(room_id)},
        )
