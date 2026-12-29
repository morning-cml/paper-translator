"""Async SSE event bus for real-time job progress, stages, and partial render notifications."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, Field

from app.db.database import utc_now_iso


class WorkbenchEvent(BaseModel):
    """Structured Server-Sent Event payload broadcast to workbench clients."""

    event: str
    job_id: str | None = None
    doc_id: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse_frame(self, event_id: int | None = None) -> str:
        """Format payload as an RFC-compliant SSE frame."""
        payload = self.model_dump(mode="json")
        lines: list[str] = []
        if event_id is not None:
            lines.append(f"id: {event_id}")
        lines.append(f"event: {self.event}")
        lines.append(f"data: {json.dumps(payload, ensure_ascii=False)}")
        return "\n".join(lines) + "\n\n"


class EventBus:
    """Bounded fan-out pub/sub bus safe across asyncio tasks and worker threads."""

    def __init__(self, *, max_queue_size: int = 256, max_history: int = 128) -> None:
        self._max_queue_size = max(16, int(max_queue_size))
        self._max_history = max(16, int(max_history))
        self._lock = threading.RLock()
        self._seq = 0
        self._subscribers: list[
            tuple[
                asyncio.AbstractEventLoop,
                asyncio.Queue[tuple[int, WorkbenchEvent]],
                str | None,
            ]
        ] = []
        self._history: list[tuple[int, WorkbenchEvent]] = []

    def publish(
        self,
        event: str,
        *,
        job_id: str | None = None,
        doc_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> WorkbenchEvent:
        """Publish an event immediately from either an event-loop task or a worker thread."""
        ev = WorkbenchEvent(
            event=event,
            job_id=job_id,
            doc_id=doc_id,
            data=dict(data or {}),
        )
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._history.append((seq, ev))
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]
            targets = list(self._subscribers)

        for loop, queue, filter_job_id in targets:
            if filter_job_id is not None and filter_job_id != job_id:
                continue
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._enqueue_nowait, queue, (seq, ev))
            except RuntimeError:
                continue
        return ev

    @staticmethod
    def _enqueue_nowait(
        queue: asyncio.Queue[tuple[int, WorkbenchEvent]],
        item: tuple[int, WorkbenchEvent],
    ) -> None:
        if queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(item)

    def recent_events(
        self,
        *,
        job_id: str | None = None,
        limit: int = 40,
    ) -> list[WorkbenchEvent]:
        """Return recent events (newest last), optionally filtered by `job_id`."""
        with self._lock:
            items = [
                ev
                for _, ev in self._history
                if job_id is None or ev.job_id == job_id
            ]
        return items[-max(1, limit) :]

    async def subscribe(
        self,
        *,
        job_id: str | None = None,
        heartbeat_seconds: float = 15.0,
        replay_recent: bool = False,
    ) -> AsyncIterator[str]:
        """Async generator yielding SSE frames with periodic keep-alive heartbeats."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[int, WorkbenchEvent]] = asyncio.Queue(
            maxsize=self._max_queue_size
        )
        sub = (loop, queue, job_id)
        with self._lock:
            self._subscribers.append(sub)
            replay = (
                [
                    (seq, ev)
                    for seq, ev in self._history
                    if job_id is None or ev.job_id == job_id
                ][-20:]
                if replay_recent
                else []
            )

        try:
            # Immediate connected event so clients know stream is live
            yield WorkbenchEvent(
                event="connected",
                job_id=job_id,
                data={"subscribed_job_id": job_id},
            ).to_sse_frame()

            for seq, ev in replay:
                yield ev.to_sse_frame(event_id=seq)

            while True:
                try:
                    seq, ev = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    yield ev.to_sse_frame(event_id=seq)
                except TimeoutError:
                    yield WorkbenchEvent(
                        event="heartbeat",
                        job_id=job_id,
                        data={},
                    ).to_sse_frame()
        finally:
            with self._lock:
                if sub in self._subscribers:
                    self._subscribers.remove(sub)
