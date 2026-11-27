from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel

from integrated_agent.config import build_chat_model

from .contracts import RouteDecision


class DeepSeekIntentModel:
    """使用 LangChain 模型在 Gateway 提供的候选中分类。"""

    def __init__(self, model: BaseChatModel | None = None) -> None:
        """允许注入已有模型。model 为空时按环境配置创建模型。"""
        self.model = model

    async def classify(self, *, text: str, offered: list[dict[str, str]]) -> RouteDecision:
        """区分经营问数与通用任务，具体候选由 Gateway 校验。"""
        model = self.model or build_chat_model()
        result = await model.with_structured_output(RouteDecision, method="json_mode").ainvoke(
            [
                ("system", "从候选中选择 runtime_key。经营数据库分析选 question，其余选 agent。输出 JSON：{\"runtime_key\": \"agent 或 question\"}"),
                ("human", json.dumps({"message": text, "offered_runtimes": offered}, ensure_ascii=False)),
            ]
        )
        return RouteDecision.model_validate(result)
