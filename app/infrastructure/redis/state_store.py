"""
State & Versioning Store
  사용자의 중간 수정 상태를 Redis에 임시 저장하고 이력을 관리한다.

  키 구조:
    metaround:state:{task_id}:latest   → 최신 스냅샷 (JSON)
    metaround:state:{task_id}:history  → 스냅샷 이력 목록 (Redis List, 최신순)
"""

import json
from datetime import datetime, timezone

import redis.asyncio as aioredis

from app.core.config import get_settings

_STATE_TTL = 60 * 60 * 48          # 48시간
_MAX_HISTORY = 20                   # 이력 최대 보관 건수
_LATEST_KEY = "metaround:state:{}:latest"
_HISTORY_KEY = "metaround:state:{}:history"


class StateStore:
    def __init__(self) -> None:
        self._redis = aioredis.from_url(
            get_settings().redis_url, decode_responses=True
        )

    async def save_snapshot(self, task_id: str, data: dict) -> None:
        """최신 스냅샷을 저장하고 이력에 추가한다."""
        snapshot = {
            "data": data,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        serialized = json.dumps(snapshot)

        pipe = self._redis.pipeline()
        pipe.setex(_LATEST_KEY.format(task_id), _STATE_TTL, serialized)
        pipe.lpush(_HISTORY_KEY.format(task_id), serialized)
        pipe.ltrim(_HISTORY_KEY.format(task_id), 0, _MAX_HISTORY - 1)
        pipe.expire(_HISTORY_KEY.format(task_id), _STATE_TTL)
        await pipe.execute()

    async def get_latest(self, task_id: str) -> dict | None:
        """최신 스냅샷을 반환한다. 없으면 None."""
        raw = await self._redis.get(_LATEST_KEY.format(task_id))
        if raw is None:
            return None
        return json.loads(raw)

    async def get_history(self, task_id: str) -> list[dict]:
        """스냅샷 이력을 최신순으로 반환한다."""
        items = await self._redis.lrange(_HISTORY_KEY.format(task_id), 0, -1)
        return [json.loads(item) for item in items]

    async def clear(self, task_id: str) -> None:
        """해당 task_id의 상태를 모두 삭제한다."""
        pipe = self._redis.pipeline()
        pipe.delete(_LATEST_KEY.format(task_id))
        pipe.delete(_HISTORY_KEY.format(task_id))
        await pipe.execute()

    async def close(self) -> None:
        await self._redis.aclose()
