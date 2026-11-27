"""通过 LangChain LCEL 执行原有业务提示词。"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseChatModel

from .trace_log import TraceLog, observe


@lru_cache
def _load_prompt(path: Path) -> dict[str, Any]:
    """读取 path 指定的业务提示词 YAML，并缓存解析结果。"""
    return yaml.safe_load(path.read_text(encoding="utf-8"))[".execution"]


async def invoke_prompt(
    path: Path, values: dict[str, Any], model: BaseChatModel, trace: TraceLog, *,
    subject_id: str | None = None, attempt: int = 1,
) -> dict[str, Any]:
    """将 YAML 中的业务指令和输出定义转换为 JSON 模型调用。

    path 指定提示词文件，values 为 YAML 占位符提供业务输入。
    trace 记录模型调用，subject_id 与 attempt 用于区分子问题和修复轮次。
    """
    spec = _load_prompt(path)
    data = {
        key: values[value[2:-1]] if isinstance(value, str) and value.startswith("${") else value
        for group in ("input", "info")
        for key, value in spec[group].items()
    }
    template = ChatPromptTemplate.from_messages([
        ("system", "{instructions}\n仅输出 JSON 对象。字段定义如下，不输出以 $ 开头的描述键。\n{schema}"),
        ("human", "{data}"),
    ])
    chain = template | model.bind(response_format={"type": "json_object"})
    with observe(trace, "model", subject_id or path.stem, attempt_index=attempt, prompt=path.stem) as facts:
        message = await chain.ainvoke({
            "instructions": "\n".join(spec["instruct"]),
            "schema": yaml.safe_dump(spec["output"], allow_unicode=True),
            "data": json.dumps(data, ensure_ascii=False),
        }, config={"run_name": path.stem})
        # 只保留可排障的响应字段，不记录请求头或额外供应商载荷。
        metadata = message.response_metadata
        for key in ("model_name", "model_provider", "finish_reason", "id"):
            if isinstance(metadata.get(key), str):
                facts["response_id" if key == "id" else key] = metadata[key]
        if message.id and not message.id.startswith(("lc_run--", "run--")):
            facts.setdefault("response_id", message.id)
        if message.usage_metadata:
            facts["usage"] = message.usage_metadata
        result = await JsonOutputParser().ainvoke(message)
        if not isinstance(result, dict):
            raise ValueError("模型必须返回 JSON 对象")
    return result
