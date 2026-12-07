import json
import uuid
from datetime import datetime, timezone
from enum import StrEnum

import redis.asyncio as aioredis

from app.core.config import get_settings


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


_TASK_TTL = 60 * 60 * 24  # 24시간
_QUEUE_KEY = "metaround:task_queue"
_STATUS_PREFIX = "metaround:task:"


class TaskQueue:
    def __init__(self) -> None:
        self._redis = aioredis.from_url(
            get_settings().redis_url, decode_responses=True
        )

    async def enqueue(self, task_name: str, payload: dict) -> str:
        task_id = str(uuid.uuid4())
        task = {
            "id": task_id,
            "name": task_name,
            "payload": payload,
            "status": TaskStatus.PENDING,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        pipe = self._redis.pipeline()
        # 상태 저장
        pipe.setex(f"{_STATUS_PREFIX}{task_id}", _TASK_TTL, json.dumps(task))
        # 처리 큐에 push
        pipe.rpush(_QUEUE_KEY, json.dumps(task))
        await pipe.execute()
        return task_id

    async def get_status(self, task_id: str) -> dict:
        raw = await self._redis.get(f"{_STATUS_PREFIX}{task_id}")
        if raw is None:
            return {"id": task_id, "status": "not_found"}
        return json.loads(raw)

    async def set_status(self, task_id: str, status: TaskStatus, result: dict | None = None) -> None:
        raw = await self._redis.get(f"{_STATUS_PREFIX}{task_id}")
        if raw is None:
            return
        task = json.loads(raw)
        task["status"] = status
        task["updated_at"] = datetime.now(timezone.utc).isoformat()
        if result is not None:
            task["result"] = result
        await self._redis.setex(f"{_STATUS_PREFIX}{task_id}", _TASK_TTL, json.dumps(task))

    async def close(self) -> None:
        await self._redis.aclose()
