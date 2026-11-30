from __future__ import annotations

import asyncio
import logging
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
    get_sync_root,
    ingest_file,
    list_reindex_documents,
    record_sync_error,
    reindex_task_document,
    sync_folder,
)
from myrag.llm import LLMClient
from myrag.models import DocumentOut, TaskItemOut, TaskOut
from myrag.retrieval import VectorIndexCache

type _Work = Callable[[], Awaitable[DocumentOut]]
type _IndexContext = Callable[[], AbstractAsyncContextManager[tuple[Settings, LLMClient]]]

logger = logging.getLogger(__name__)


class TaskManager:
    def __init__(
        self, db: Database, vector_cache: VectorIndexCache, indexing: _IndexContext,
        sync_poll_seconds: float = 30.0,
    ) -> None:
        self._db = db
        self._vector_cache = vector_cache
        self._indexing = indexing
        self._sync_poll_seconds = sync_poll_seconds
        self._queue: asyncio.Queue[tuple[TaskOut, list[_Work] | None]] = asyncio.Queue()
        self._tasks: dict[str, TaskOut] = {}
        self._worker: asyncio.Task[None] | None = None
        self._scheduler: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._worker = asyncio.create_task(self._run())
        self._scheduler = asyncio.create_task(self._schedule())

    async def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.cancel()
            with suppress(asyncio.CancelledError):
                await self._scheduler
            self._scheduler = None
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

    def enqueue_folder_sync(self, kb_id: str) -> TaskOut:
        active = self._active_folder_sync(kb_id)
        if active is not None:
            return active.model_copy(deep=True)
        get_sync_root(self._db, kb_id)
        return self._enqueue("sync_folder", kb_id, [], None)

    def _active_folder_sync(self, kb_id: str) -> TaskOut | None:
        return next(
            (
                task for task in self._tasks.values()
                if task.kind == "sync_folder" and task.kb_id == kb_id
                and task.status in ("PENDING", "RUNNING")
            ),
            None,
        )

    def has_active_sync(self, kb_id: str) -> bool:
        return self._active_folder_sync(kb_id) is not None

    def enqueue_folder_sync_if_idle(self, kb_id: str) -> TaskOut | None:
        if self.has_active_sync(kb_id):
            return None
        # 由 worker 验证目录并记录错误，启动扫描无需访问同步目录。
        return self._enqueue("sync_folder", kb_id, [], None)

    def _enqueue_scheduled_syncs(self, *, startup: bool) -> None:
        try:
            with self._db.connect() as conn:
                query = (
                    "SELECT id FROM knowledge_bases "
                    "WHERE sync_dir IS NOT NULL AND sync_on_startup = 1"
                    if startup else
                    """
                    SELECT id FROM knowledge_bases
                    WHERE sync_dir IS NOT NULL AND sync_interval_minutes > 0
                      AND COALESCE(
                          julianday('now') >=
                          julianday(last_synced_at, '+' || sync_interval_minutes || ' minutes'),
                          1
                      )
                    """
                )
                rows = conn.execute(query).fetchall()
            for row in rows:
                self.enqueue_folder_sync_if_idle(row["id"])
        except Exception:
            logger.exception("扫描知识库自动同步计划失败")

    async def _schedule(self) -> None:
        self._enqueue_scheduled_syncs(startup=True)
        while True:
            await asyncio.sleep(self._sync_poll_seconds)
            self._enqueue_scheduled_syncs(startup=False)

    def _enqueue(
        self,
        kind: Literal["batch_upload", "reindex_kb", "reindex_stale", "sync_folder"],
        kb_id: str | None,
        items: list[TaskItemOut],
        work: list[_Work] | None,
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

    @staticmethod
    def _finish_item(task: TaskOut, item: TaskItemOut) -> None:
        task.completed += 1
        task.succeeded += item.status == "READY"
        task.skipped += item.status == "SKIPPED"
        task.failed += item.status == "FAILED"
        task.updated_at = utc_now()

    async def _sync(self, task: TaskOut) -> None:
        assert task.kb_id is not None

        def set_plan(items: list[TaskItemOut]) -> None:
            task.items = items
            task.total = len(items)
            task.updated_at = utc_now()

        async with self._indexing() as (settings, client):
            await sync_folder(
                self._db, settings, client, kb_id=task.kb_id, vector_cache=self._vector_cache,
                on_plan=set_plan, on_item=partial(self._finish_item, task),
            )

    async def _run(self) -> None:
        while True:
            task, work = await self._queue.get()
            task.status = "RUNNING"
            task.updated_at = utc_now()
            try:
                if work is None:
                    await self._sync(task)
                else:
                    for item, execute in zip(task.items, work, strict=True):
                        item.status = "RUNNING"
                        task.updated_at = utc_now()
                        try:
                            document = await execute()
                            item.doc_id = document.id
                            item.error_message = document.error_message
                            item.status = "READY" if document.status == "READY" else "FAILED"
                        except DuplicateDocumentError as exc:
                            item.status = "SKIPPED"
                            item.error_message = str(exc)
                        except Exception as exc:
                            item.status = "FAILED"
                            item.error_message = str(exc)
                        self._finish_item(task, item)
                task.status = "COMPLETED"
            except asyncio.CancelledError:
                task.status = "FAILED"
                raise
            except Exception as exc:
                if task.kind == "sync_folder" and task.kb_id is not None:
                    record_sync_error(self._db, task.kb_id, str(exc))
                item = TaskItemOut(title="同步目录", status="FAILED", error_message=str(exc))
                task.items.append(item)
                task.total += 1
                self._finish_item(task, item)
                task.status = "FAILED"
            finally:
                task.updated_at = utc_now()
                self._queue.task_done()
                if len(self._tasks) > 50:
                    finished = [
                        key for key, tracked in self._tasks.items()
                        if tracked.status in ("COMPLETED", "FAILED")
                    ]
                    for key in finished[:-50]:
                        del self._tasks[key]
                # 处理结束后立即释放上传内容。
                if work is not None:
                    work.clear()
