from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from integrated_agent.runtimes.question.models import (
    TaskAccepted,
    TaskCreate,
    TaskEvent,
    TaskSnapshot,
)
from integrated_agent.runtimes.question.service import (
    QuestionTaskService,
    ServiceBusyError,
)
from integrated_agent.storage import ArtifactStore


def event_to_sse(event: TaskEvent) -> str:
    # 把 event 按 SSE 协议序列化，保留事件类型和序号。
    payload = {
        "task_id": event.task_id,
        "sequence": event.sequence,
        "data": event.data,
    }
    return (
        f"id: {event.sequence}\n"
        f"event: {event.event_type}\n"
        f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


def create_question_api(
    service: QuestionTaskService,
    *,
    static_root: Path,
    artifacts_root: Path,
) -> FastAPI:
    # 组装问数服务、静态目录 static_root 和制品目录 artifacts_root 的 HTTP 入口。
    artifact_store = ArtifactStore(artifacts_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # 随 FastAPI 应用启动和关闭后台问数 Worker。
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="问数智能体流式服务", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=static_root), name="static")

    @app.get("/", response_class=FileResponse)
    async def index() -> FileResponse:
        # 返回问数演示页。
        return FileResponse(static_root / "index.html")

    @app.get("/health")
    async def health() -> dict[str, str]:
        # 提供进程存活探针。
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        # 判断后台 Worker 是否都处于可用状态。
        if not service.ready:
            raise HTTPException(status_code=503, detail="worker is not ready")
        return {"status": "ready"}

    @app.get("/v1/artifacts/{artifact_id}/{filename}")
    async def download_artifact(
        artifact_id: str,
        filename: str,
    ) -> FileResponse:
        # 校验 artifact_id 和 filename 后交付制品文件。
        artifact = artifact_store.resolve(artifact_id, filename)
        if artifact is None:
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(
            artifact.path,
            media_type=artifact.mime_type,
            filename=artifact.filename,
        )

    @app.post("/v1/tasks", response_model=TaskAccepted, status_code=202)
    async def create_task(command: TaskCreate) -> TaskAccepted:
        # 受理 command，队列达到容量时返回背压响应。
        try:
            return await service.submit(command)
        except ServiceBusyError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                # 告诉客户端稍后重试，避免立即重新冲击受理队列。
                headers={"Retry-After": "1"},
            ) from exc

    @app.get("/v1/tasks/{task_id}", response_model=TaskSnapshot)
    async def get_task(task_id: str) -> TaskSnapshot:
        # 返回 task_id 当前状态，标识不存在时返回 404。
        snapshot = await service.get(task_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="task not found")
        return snapshot

    @app.get("/v1/tasks/{task_id}/events")
    async def stream_events(
        task_id: str,
        after: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        # 按 after 指定的游标补发 task_id 的历史事件并等待后续事件。
        if await service.get(task_id) is None:
            raise HTTPException(status_code=404, detail="task not found")

        async def generate() -> AsyncIterator[str]:
            # 生成指定任务的 SSE 数据流，遇到终态即结束。
            cursor = after
            while True:
                batch = service.events.list_for(task_id)[cursor:]
                for event in batch:
                    cursor = event.sequence
                    yield event_to_sse(event)
                    if event.event_type in {"task.completed", "task.failed"}:
                        return
                snapshot = await service.get(task_id)
                if snapshot is not None and snapshot.status in {"completed", "failed"}:
                    terminal_events = {"task.completed", "task.failed"}
                    if any(
                        event.event_type in terminal_events
                        for event in service.events.list_for(task_id)[cursor:]
                    ):
                        continue
                try:
                    await service.events.wait_for_change(task_id, cursor, timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
