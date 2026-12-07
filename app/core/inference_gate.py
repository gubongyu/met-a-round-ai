"""GPU 추론 직렬화 게이트 — 프로세스 전역에서 registration 추론을 한 번에 하나만 돌린다.

analyze 는 BackgroundTasks + asyncio.to_thread 로 돌아 요청마다 스레드가 따로 생긴다.
게이트가 없으면 서로 다른 roomId 의 추론이 같은 모델 인스턴스를 동시에 쓰면서
① 요청마다 지연 로드되는 DA3/GeoCalib/Depth Pro 가 VRAM 에 중복 상주(8GB 초과)하고
② 공유 seg 모델의 CPU↔GPU 오프로드가 서로 엇갈린다 (실측: 동시 2건 → 1건
`CUDA error: invalid argument` 실패, GPU peak 7849/8192 MiB).
대기 요청은 순서대로 처리된다 — 접수는 202 즉시 응답이라 BE 계약은 그대로다.
"""
import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

_logger = logging.getLogger("metaround.ai")


class InferenceGate:
    def __init__(self, limit: int = 1) -> None:
        self._limit = limit
        self._sem: asyncio.Semaphore | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = 0
        self._waiting = 0

    def _semaphore(self) -> asyncio.Semaphore:
        # Semaphore 는 처음 대기한 이벤트 루프에 묶인다 — 루프가 바뀌면(테스트별 루프) 새로 만든다.
        loop = asyncio.get_running_loop()
        if self._sem is None or self._loop is not loop:
            self._sem, self._loop = asyncio.Semaphore(self._limit), loop
        return self._sem

    @asynccontextmanager
    async def slot(self, label: str) -> AsyncIterator[None]:
        sem = self._semaphore()
        if sem.locked():
            _logger.info("inference_gate: %s 대기 (running=%d, waiting=%d)",
                         label, self._running, self._waiting + 1)
        self._waiting += 1
        try:
            await sem.acquire()
        finally:
            self._waiting -= 1
        self._running += 1
        try:
            yield
        finally:
            self._running -= 1
            sem.release()

    def stats(self) -> dict[str, int]:
        return {"running": self._running, "waiting": self._waiting}


inference_gate = InferenceGate()
