from app.domain.schemas import RoomRequest
from app.infrastructure.redis.task_queue import TaskQueue


class StartAnalysis:
    """Phase 1 분석 요청을 비동기 큐에 등록하고 task_id를 반환한다."""

    def __init__(self, task_queue: TaskQueue) -> None:
        self._queue = task_queue

    async def execute(self, request: RoomRequest) -> str:
        return await self._queue.enqueue(
            task_name="reconstruction.analyze",
            payload={
                "name": request.name,
                "user_id": str(request.user_id),
                "image_paths": request.image_paths,
            },
        )
