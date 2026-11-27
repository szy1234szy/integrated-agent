from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from .models import TaskEvent, TaskResult, TaskSnapshot


class InMemoryTaskStore:
    """并发安全地保存当前进程内的任务状态快照。"""
    def __init__(self) -> None:
        """初始化任务记录和更新用的互斥锁。"""
        self._records: dict[str, TaskSnapshot] = {}
        self._lock = asyncio.Lock()

    async def create(self, task_id: str) -> TaskSnapshot:
        """以 task_id 登记新的待处理任务。"""
        async with self._lock:
            if task_id in self._records:
                raise ValueError(f"duplicate task id: {task_id}")
            record = TaskSnapshot(task_id=task_id, status="accepted")
            self._records[task_id] = record
            return record

    async def get(self, task_id: str) -> TaskSnapshot | None:
        """按 task_id 查找当前状态快照。"""
        async with self._lock:
            return self._records.get(task_id)

    async def delete(self, task_id: str) -> None:
        """移除 task_id 对应的任务记录，供受理失败回滚。"""
        async with self._lock:
            self._records.pop(task_id, None)

    async def mark_running(self, task_id: str) -> TaskSnapshot:
        """将 task_id 对应的任务标为执行中。"""
        return await self._replace(task_id, status="running")

    async def complete(self, task_id: str, result: TaskResult) -> TaskSnapshot:
        """保存 task_id 的 result 并更新完成状态。"""
        return await self._replace(task_id, status="completed", result=result)

    async def fail(self, task_id: str, error: str) -> TaskSnapshot:
        """保存 task_id 的 error 并标记失败。"""
        return await self._replace(task_id, status="failed", error=error)

    async def _replace(self, task_id: str, **updates: Any) -> TaskSnapshot:
        """在同一把锁下读取并替换 task_id 的快照。"""
        async with self._lock:
            current = self._records.get(task_id)
            if current is None:
                raise KeyError(task_id)
            updated = current.model_copy(update=updates)
            self._records[task_id] = updated
            return updated


class InMemoryEventStore:
    """在当前进程记录每项任务的事件序号并通知订阅者。"""
    def __init__(self) -> None:
        """初始化事件列表和用于唤醒等待者的条件变量。"""
        self._events: dict[str, list[TaskEvent]] = defaultdict(list)
        # 使 SSE 等待新事件时释放锁，并在事件追加后唤醒。
        self._condition = asyncio.Condition()

    async def publish(self, task_id: str, event_type: str, data: dict[str, Any] | None = None) -> TaskEvent:
        """向 task_id 追加 event_type 与 data 所描述的下一条事件。"""
        async with self._condition:
            event = TaskEvent(
                task_id=task_id,
                sequence=len(self._events[task_id]) + 1,
                event_type=event_type,
                data=data or {},
            )
            self._events[task_id].append(event)
            self._condition.notify_all()
            return event

    def list_for(self, task_id: str) -> list[TaskEvent]:
        """返回 task_id 当前已发布的事件快照。"""
        return list(self._events.get(task_id, []))

    async def wait_for_change(self, task_id: str, after_sequence: int, timeout: float = 10.0) -> list[TaskEvent]:
        """从 after_sequence 之后等待 task_id 的新事件，至多等待 timeout 秒。"""
        async with self._condition:
            # 只有游标追到最新事件时才等待，历史事件可直接补发。
            if len(self._events.get(task_id, [])) <= after_sequence:
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: len(self._events.get(task_id, [])) > after_sequence
                    ),
                    timeout=timeout,
                )
            return self.list_for(task_id)[after_sequence:]
