from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from typing import Protocol
from uuid import uuid4

from integrated_agent.gateway import GatewayEvent, GatewayRequest

from .client import CodexAcpClient


class AcpSession(Protocol):
    """ACP 运行时所需的客户端协议。"""
    # 跨消息复用的会话键，用于路由及工作区隔离。
    session_id: str | None

    # 在当前 ACP 会话提交 text，按到达顺序产出回复片段。
    def prompt_stream(self, text: str) -> AsyncIterator[str]: ...

    # 释放当前对象持有的连接和会话资源。
    async def close(self) -> None: ...


class AcpAgentRuntime:
    """为每个网关会话维护独立的 ACP 客户端。"""
    def __init__(
        self,
        client_factory: Callable[[], AcpSession] | None = None,
    ) -> None:
        """注入 client_factory 以创建独立客户端，缺省时使用 Codex ACP。"""
        self._client_factory = client_factory or (
            lambda: CodexAcpClient(
                cwd=os.environ.get("CODEX_CWD"),
                auto_approve=(
                    os.environ.get("CODEX_AUTO_APPROVE", "").lower()
                    in {"1", "true", "yes"}
                ),
            )
        )
        # 按网关会话隔离 ACP 客户端与外部对话上下文。
        self._clients: dict[str, AcpSession] = {}

    def _get_client(self, session_id: str) -> AcpSession:
        """获取或按需创建 session_id 对应的客户端，避免跨会话共享。"""
        client = self._clients.get(session_id)
        if client is None:
            client = self._client_factory()
            # 按网关会话隔离 ACP 客户端与外部对话上下文。
            self._clients[session_id] = client
        return client

    async def stream(
        self,
        request: GatewayRequest,
    ) -> AsyncIterator[GatewayEvent]:
        """把 ACP 文本增量与终态转换为网关事件。"""
        client = self._clients.get(request.session_id)
        yield GatewayEvent(
            "run.created",
            {
                "runtime_key": "codex",
                "run_id": uuid4().hex,
                "acp_session_id": client.session_id if client else None,
            },
        )
        try:
            client = self._get_client(request.session_id)
            async for delta in client.prompt_stream(request.text):
                yield GatewayEvent(
                    "message.delta",
                    {"delta": delta},
                )
        except Exception as exc:
            yield GatewayEvent(
                "run.failed",
                {
                    "runtime_key": "codex",
                    "message": str(exc),
                    "error_type": type(exc).__name__,
                },
            )
            return
        yield GatewayEvent(
            "run.completed",
            {
                "runtime_key": "codex",
                "acp_session_id": client.session_id,
            },
        )

    async def close(self) -> None:
        """释放当前对象持有的连接和会话资源。"""
        for client in self._clients.values():
            await client.close()
        self._clients.clear()

