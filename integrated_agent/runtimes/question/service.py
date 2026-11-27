from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Protocol
from uuid import uuid4

from .models import TaskAccepted, TaskCreate, TaskRequest, TaskResult, TaskSnapshot
from .stores import InMemoryEventStore, InMemoryTaskStore


class TaskWorker(Protocol):
    """问数队列依赖的任务执行协议。"""
    # 执行 request 对应的问数任务并交付结构化结果。
    async def execute_complex_task(self, request: TaskRequest) -> TaskResult: ...


class ServiceBusyError(RuntimeError):
    """表示受理队列已满，HTTP 层将其映射为背压响应。"""
    pass


class QuestionTaskService:
    """管理任务受理、并行 Worker 与终态发布。"""
    def __init__(
        self,
        *,
        worker: TaskWorker,
        tasks: InMemoryTaskStore,
        events: InMemoryEventStore,
        worker_count: int = 4,
        queue_capacity: int = 32,
    ) -> None:
        """配置执行器、任务与事件存储，以及 Worker 数和排队容量。"""
        if worker_count < 1:
            raise ValueError("worker_count must be positive")
        if queue_capacity < 1:
            raise ValueError("queue_capacity must be positive")
        self.worker = worker
        self.tasks = tasks
        self.events = events
        self.worker_count = worker_count
        self.queue_capacity = queue_capacity
        # 仅缓存已经受理、尚未交给 Worker 的任务。
        self._queue: asyncio.Queue[TaskRequest] = asyncio.Queue(
            maxsize=queue_capacity
        )
        # 跟踪当前后台 Worker，供就绪检查和关闭使用。
        self._runners: list[asyncio.Task[None]] = []

    @property
    def ready(self) -> bool:
        """判断后台 Worker 是否都处于可用状态。"""
        return len(self._runners) == self.worker_count and all(
            not runner.done() for runner in self._runners
        )

    async def start(self) -> None:
        """按配置启动后台 Worker，已就绪时直接返回。"""
        if self.ready:
            return
        self._runners = [
            asyncio.create_task(
                self._run(worker_index),
                name=f"question-task-worker-{worker_index}",
            )
            for worker_index in range(self.worker_count)
        ]

    async def stop(self) -> None:
        """取消并等待后台 Worker 退出，配合应用生命周期关闭。"""
        runners, self._runners = self._runners, []
        for runner in runners:
            runner.cancel()
        for runner in runners:
            with suppress(asyncio.CancelledError):
                await runner

    async def join(self) -> None:
        """等待队列中已受理的任务完成队列处理。"""
        await self._queue.join()

    async def submit(self, command: TaskCreate) -> TaskAccepted:
        """将 command 转成有标识的任务，队列已满时立即拒绝。"""
        task_id = uuid4().hex
        request = TaskRequest(
            task_id=task_id,
            question=command.question,
            requester=command.requester,
            channel=command.channel,
        )
        await self.tasks.create(task_id)
        try:
            self._queue.put_nowait(request)
        # 未能进入队列的任务回滚初始记录，由 HTTP 层返回背压响应。
        except asyncio.QueueFull as exc:
            await self.tasks.delete(task_id)
            raise ServiceBusyError(
                f"task queue is full ({self.queue_capacity})"
            ) from exc
        await self.events.publish(
            task_id,
            "task.submitted",
            {"requester": request.requester, "channel": request.channel},
        )
        return TaskAccepted(
            task_id=task_id,
            task_url=f"/v1/tasks/{task_id}",
            events_url=f"/v1/tasks/{task_id}/events",
        )

    async def get(self, task_id: str) -> TaskSnapshot | None:
        """按 task_id 查找当前状态快照。"""
        return await self.tasks.get(task_id)

    async def _run(self, worker_index: int) -> None:
        """驱动 worker_index 对应的执行循环，保存任务结果并发布终态。"""
        while True:
            request = await self._queue.get()
            try:
                await self.tasks.mark_running(request.task_id)
                await self.events.publish(
                    request.task_id,
                    "worker.started",
                    {"worker_index": worker_index},
                )
                result = await self.worker.execute_complex_task(request)
                await self.tasks.complete(request.task_id, result)
                await self.events.publish(
                    request.task_id,
                    "task.completed",
                    {
                        "status": result.status,
                        "data_snapshot_id": result.data_snapshot_id,
                        "trace_ref": result.trace_ref,
                    },
                )
            # 业务异常由当前任务记录为失败，Worker 继续处理下一项。
            except Exception as exc:
                await self.tasks.fail(request.task_id, str(exc))
                await self.events.publish(
                    request.task_id,
                    "task.failed",
                    {"error_type": type(exc).__name__, "message": str(exc)},
                )
            finally:
                self._queue.task_done()
