from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


@dataclass(frozen=True)
class GatewayAttachment:
    # 网关接收的本地附件，保留原始文件名及可选媒体类型。
    # 应用可访问的本地文件路径。
    path: Path
    # 展示和下载所用文件名。
    filename: str
    # 媒体类型，可用于客户端识别文件格式。
    mime_type: str | None = None


@dataclass(frozen=True)
class GatewayRequest:
    # 各运行时共同消费的请求，包含用户文本、会话标识和附件。
    text: str
    # 跨消息复用的会话键，用于路由及工作区隔离。
    session_id: str
    # 本次请求关联的附件，按接收顺序处理。
    attachments: tuple[GatewayAttachment, ...] = ()


@dataclass(frozen=True)
class GatewayEvent:
    # 运行时与传输层之间的统一事件信封。
    # 稳定的事件名称，由消费者选择对应的处理逻辑。
    type: str
    # 事件载荷，具体字段随事件类型而定。
    data: dict[str, Any] = field(default_factory=dict)


class RouteDecision(BaseModel):
    # 意图模型返回的运行时键，由网关确认权限和可用性。
    model_config = ConfigDict(extra="forbid")

    # 可用于查找已注册运行时的键。
    runtime_key: str


class IntentModel(Protocol):
    # 网关依赖的语义分类接口。
    # offered 是宿主提供的候选，text 是待分类的用户文本。
    async def classify(
        self,
        *,
        text: str,
        offered: list[dict[str, str]],
    ) -> RouteDecision: ...


class AgentRuntime(Protocol):
    # 网关调用的运行时协议，以异步事件流返回执行结果。
    # 消费网关请求并逐条产出标准化事件。
    def stream(self, request: GatewayRequest) -> AsyncIterator[GatewayEvent]: ...

