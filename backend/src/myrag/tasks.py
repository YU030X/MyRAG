from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, suppress
from functools import partial
from typing import Literal

from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.ingestion import (
    DuplicateDocumentError,
    NotFoundError,
    ingest_file,
    list_reindex_documents,
    reindex_task_document,
)
from myrag.llm import LLMClient
from myrag.models import DocumentOut, TaskItemOut, TaskOut
from myrag.retrieval import VectorIndexCache

type _Work = Callable[[], Awaitable[DocumentOut]]
type _IndexContext = Callable[[], AbstractAsyncContextManager[tuple[Settings, LLMClient]]]


class TaskManager:
    def __init__(
        self, db: Database, vector_cache: VectorIndexCache, indexing: _IndexContext
    ) -> None:
        self._db = db
        self._vector_cache = vector_cache
        self._indexing = indexing
        self._queue: asyncio.Queue[tuple[TaskOut, list[_Work]]] = asyncio.Queue()
        self._tasks: dict[str, TaskOut] = {}
        self._worker: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._worker = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        self._queue = asyncio.Queue()
        self._tasks.clear()

    def get(self, task_id: str) -> TaskOut:
        task = self._tasks.get(task_id)
        if task is None:
            raise NotFoundError("任务不存在")
        return task

    def list(self) -> list[TaskOut]:
        return list(reversed(self._tasks.values()))

    def enqueue_upload(self, kb_id: str, files: list[tuple[str, bytes]]) -> TaskOut:
        items = [TaskItemOut(title=name, status="PENDING") for name, _ in files]
        work = [partial(self._upload, kb_id, name, content) for name, content in files]
        return self._enqueue("batch_upload", kb_id, items, work)

    def enqueue_reindex(self, kb_id: str | None, *, stale_only: bool) -> TaskOut:
        rows = list_reindex_documents(self._db, kb_id, stale_only=stale_only)
        items = [
            TaskItemOut(title=row["title"], doc_id=row["id"], status="PENDING") for row in rows
        ]
        work = [partial(self._reindex, row["id"]) for row in rows]
        return self._enqueue("reindex_stale" if stale_only else "reindex_kb", kb_id, items, work)

    def _enqueue(
        self,
        kind: Literal["batch_upload", "reindex_kb", "reindex_stale"],
        kb_id: str | None,
        items: list[TaskItemOut],
        work: list[_Work],
    ) -> TaskOut:
        now = utc_now()
        task = TaskOut(
            id=str(uuid.uuid4()),
            kind=kind,
            kb_id=kb_id,
            status="PENDING",
            total=len(items),
            items=items,
            created_at=now,
            updated_at=now,
        )
        self._tasks[task.id] = task
        if len(self._tasks) > 50:
            del self._tasks[next(iter(self._tasks))]
        self._queue.put_nowait((task, work))
        return task.model_copy(deep=True)

    async def _upload(self, kb_id: str, filename: str, content: bytes) -> DocumentOut:
        async with self._indexing() as (settings, client):
            return await ingest_file(
                self._db,
                settings,
                client,
                kb_id=kb_id,
                filename=filename,
                content=content,
                vector_cache=self._vector_cache,
            )

    async def _reindex(self, doc_id: str) -> DocumentOut:
        async with self._indexing() as (settings, client):
            return await reindex_task_document(
                self._db, settings, client, doc_id=doc_id, vector_cache=self._vector_cache
            )

    async def _run(self) -> None:
        while True:
            task, work = await self._queue.get()
            task.status = "RUNNING"
            task.updated_at = utc_now()
            try:
                for index, item in enumerate(task.items):
                    item.status = "RUNNING"
                    task.updated_at = utc_now()
                    try:
                        document = await work[index]()
                        item.doc_id = document.id
                        item.error_message = document.error_message
                        item.status = "READY" if document.status == "READY" else "FAILED"
                    except DuplicateDocumentError as exc:
                        item.status = "SKIPPED"
                        item.error_message = str(exc)
                    except Exception as exc:
                        item.status = "FAILED"
                        item.error_message = str(exc)
                    task.completed += 1
                    task.succeeded += item.status == "READY"
                    task.skipped += item.status == "SKIPPED"
                    task.failed += item.status == "FAILED"
                    task.updated_at = utc_now()
                task.status = "COMPLETED"
            except asyncio.CancelledError:
                task.status = "FAILED"
                raise
            finally:
                task.updated_at = utc_now()
                self._queue.task_done()
                # 处理结束后立即释放上传内容。
                work.clear()
