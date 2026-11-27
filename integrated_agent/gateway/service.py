from __future__ import annotations

from collections.abc import AsyncIterator

from .contracts import (
    AgentRuntime,
    GatewayEvent,
    GatewayRequest,
    IntentModel,
)


class AgentGateway:
    """维护会话路由并转发各运行时的统一事件。"""
    AUTO_RUNTIMES = {
        "agent": "通用任务，包括搜索、Skills、Actions、文件处理与沙盒计算",
        "question": "查询企业经营数据库、计算指标或分析经营表现",
    }

    def __init__(
        self,
        *,
        intent_model: IntentModel,
        runtimes: dict[str, AgentRuntime],
    ) -> None:
        """注入意图模型 intent_model 与按键注册的 runtimes，并检查自动路由所需实现。"""
        missing = set(self.AUTO_RUNTIMES) - set(runtimes)
        if missing:
            raise ValueError(f"missing auto-route runtimes: {sorted(missing)}")
        self.intent_model = intent_model
        self.runtimes = dict(runtimes)
        # 仅保存显式会话选择，未登记的会话按自动路由处理。
        self._session_runtimes: dict[str, str] = {}

    def current_runtime(self, session_id: str) -> str:
        """按 session_id 读取已选运行时，新会话默认使用自动路由。"""
        return self._session_runtimes.get(session_id, "auto")

    async def handle_command(self, text: str, *, session_id: str) -> str:
        """解析 text 中的切换命令并更新 session_id 对应的路由设置。"""
        parts = text.split(maxsplit=1)
        if parts[0] != "/agent":
            raise ValueError("unsupported command")
        requested = parts[1].strip() if len(parts) == 2 else ""
        if not requested:
            current = self.current_runtime(session_id)
            return (
                f"当前运行时：{current}。"
                "用法：/agent auto | agent | question | codex"
            )
        if requested != "auto" and requested not in self.runtimes:
            raise ValueError(f"unknown runtime: {requested}")
        # 仅保存显式会话选择，未登记的会话按自动路由处理。
        self._session_runtimes[session_id] = requested
        return f"已切换到 {requested} 运行时。"

    async def stream(
        self,
        request: GatewayRequest,
    ) -> AsyncIterator[GatewayEvent]:
        """按请求附件、会话模式和候选校验结果路由，并转发执行事件。"""
        runtime_key = self.current_runtime(request.session_id)
        route_mode = "manual"

        # 附件按宿主规则强制进入文件运行时，优先于会话配置。
        if request.attachments:
            runtime_key = "agent"
            route_mode = "attachment"
        elif runtime_key == "auto":
            offered = [
                {"runtime_key": key, "description": description}
                for key, description in self.AUTO_RUNTIMES.items()
            ]
            decision = await self.intent_model.classify(
                text=request.text,
                offered=offered,
            )
            runtime_key = decision.runtime_key
            # 自动分类结果只可命中候选列表，外部 ACP 仍由用户显式选择。
            if runtime_key not in self.AUTO_RUNTIMES:
                raise ValueError(
                    f"intent model selected unauthorized runtime: {runtime_key}"
                )
            route_mode = "auto"

        yield GatewayEvent(
            "route.selected",
            {"runtime_key": runtime_key, "mode": route_mode},
        )
        runtime = self.runtimes.get(runtime_key)
        if runtime is None:
            raise ValueError(f"runtime is unavailable: {runtime_key}")
        async for event in runtime.stream(request):
            yield event

