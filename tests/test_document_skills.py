from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from zipfile import ZipFile
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from fastapi.testclient import TestClient

from integrated_agent.gateway import (
    AgentGateway,
    GatewayEvent,
    GatewayRequest,
    RouteDecision,
)
from integrated_agent.runtimes.agent import LangChainAgentRuntime
from integrated_agent.runtimes.question.models import TaskRequest, TaskResult
from integrated_agent.runtimes.question.service import QuestionTaskService
from integrated_agent.runtimes.question.stores import (
    InMemoryEventStore,
    InMemoryTaskStore,
)
from integrated_agent.storage import ArtifactStore
from integrated_agent.transports.http import create_question_api


class ScriptedChatModel(FakeMessagesListChatModel):
    """通过 LangChain 解析真实消息格式，避免测试依赖外部 API。"""

    def with_structured_output(self, schema, **kwargs):
        return self | PydanticOutputParser(pydantic_object=schema)


def create_test_model(skill_id: str = "docx") -> ScriptedChatModel:
    """按顺序提供技能选择和文件内容。"""
    return ScriptedChatModel(responses=[
        AIMessage(content=json.dumps({"mode": "document", "skill_id": skill_id})),
        AIMessage(content=json.dumps({
            "title": "经营复盘",
            "summary": "已生成经营复盘文件。",
            "sections": [
                {"heading": "摘要", "paragraphs": ["验证文档生成链路。"]},
                {"heading": "后续建议", "paragraphs": ["打开下载文件。"]},
            ],
        }, ensure_ascii=False)),
    ])


class DocumentsIntent:
    async def classify(
        self,
        *,
        text: str,
        offered: list[dict[str, str]],
    ) -> RouteDecision:
        del text, offered
        return RouteDecision(runtime_key="agent")


class UnusedRuntime:
    async def stream(
        self,
        request: GatewayRequest,
    ) -> AsyncGenerator[GatewayEvent, None]:
        raise AssertionError(request)
        yield


class IdleWorker:
    async def execute_complex_task(
        self,
        request: TaskRequest,
    ) -> TaskResult:
        raise AssertionError(request)


@pytest.fixture
def agent_runtime(tmp_path: Path) -> LangChainAgentRuntime:
    return LangChainAgentRuntime(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        public_base_url="http://127.0.0.1:8000",
        skills_root=Path(__file__).parents[1] / "skills",
        workspace_root=tmp_path / "workspace",
        model_factory=create_test_model,
        sandbox="trusted_local",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "prompt",
        "selected_skill_key",
        "suffix",
        "signature",
    ),
    [
        (
            "生成一份《经营复盘》Word 文档",
            "docx",
            ".docx",
            b"PK",
        ),
        (
            "生成一份《经营复盘》Excel 工作簿",
            "xlsx",
            ".xlsx",
            b"PK",
        ),
        (
            "生成一份《经营复盘》PDF",
            "pdf",
            ".pdf",
            b"%PDF-",
        ),
        (
            "生成一份《经营复盘》PPT",
            "pptx",
            ".pptx",
            b"PK",
        ),
    ],
)
async def test_langchain_skill_generates_real_file(
    agent_runtime: LangChainAgentRuntime,
    prompt: str,
    selected_skill_key: str,
    suffix: str,
    signature: bytes,
) -> None:
    agent_runtime.model_factory = lambda: create_test_model(selected_skill_key)
    events = [
        event
        async for event in agent_runtime.stream(
            GatewayRequest(prompt, "course-user")
        )
    ]
    artifact_event = next(
        event for event in events if event.type == "artifact.ready"
    )
    artifact_path = Path(str(artifact_event.data["path"]))

    assert artifact_event.data["provider"] == "langchain-agent-skill-action"
    assert str(artifact_event.data["filename"]).endswith(suffix)
    assert artifact_path.read_bytes().startswith(signature)
    assert str(artifact_event.data["download_url"]).startswith(
        "http://127.0.0.1:8000/v1/artifacts/"
    )
    selected = next(event for event in events if event.type == "status.update")
    assert selected.data["revision_ref"].startswith(selected_skill_key + "@")
    workspace_files = tuple(
        agent_runtime.workspace_root.rglob(f"*{suffix}")
    )
    assert len(workspace_files) == 1
    assert workspace_files[0].parent.name == "outputs"
    assert workspace_files[0].parent.parent.name.startswith("course-user-")


@pytest.mark.asyncio
async def test_agent_runtime_emits_normalized_artifact_event(
    agent_runtime: LangChainAgentRuntime,
) -> None:
    events = [
        event
        async for event in agent_runtime.stream(
            GatewayRequest(
                "生成一份《经营复盘》Word 文档",
                "course-user",
            )
        )
    ]

    assert [event.type for event in events] == [
        "run.created",
        "status.update",
        "message.delta",
        "artifact.ready",
        "run.completed",
    ]
    assert events[3].data["download_url"].startswith(
        "http://127.0.0.1:8000/"
    )
    assert events[3].data["provider"] == "langchain-agent-skill-action"


@pytest.mark.asyncio
async def test_message_to_skill_action_and_download_is_end_to_end(
    tmp_path: Path,
) -> None:
    artifacts_root = tmp_path / "artifacts"
    agent_runtime = LangChainAgentRuntime(
        artifact_store=ArtifactStore(artifacts_root),
        public_base_url="http://127.0.0.1:8000",
        skills_root=Path(__file__).parents[1] / "skills",
        workspace_root=tmp_path / "workspace",
        model_factory=create_test_model,
        sandbox="trusted_local",
    )
    gateway = AgentGateway(
        intent_model=DocumentsIntent(),
        runtimes={
            "agent": agent_runtime,
            "question": UnusedRuntime(),
        },
    )

    events = [
        event
        async for event in gateway.stream(
            GatewayRequest(
                "请生成一份《经营复盘》Word 文档",
                "wecom-user",
            )
        )
    ]
    artifact_event = next(
        event for event in events if event.type == "artifact.ready"
    )
    app = create_question_api(
        QuestionTaskService(
            worker=IdleWorker(),
            tasks=InMemoryTaskStore(),
            events=InMemoryEventStore(),
        ),
        static_root=Path(__file__).parents[1] / "static",
        artifacts_root=artifacts_root,
    )
    download_url = str(artifact_event.data["download_url"])

    with TestClient(app) as client:
        response = client.get(download_url)

    assert events[0].data == {"runtime_key": "agent", "mode": "auto"}
    assert response.status_code == 200
    assert response.content.startswith(b"PK")
    assert artifact_event.data["filename"].endswith(".docx")
    assert "attachment;" in response.headers["content-disposition"]


class ToolChatModel(ScriptedChatModel):
    """模拟模型发出工具调用，交由实际 LangChain ToolNode 执行。"""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


@pytest.mark.asyncio
async def test_general_agent_writes_exports_and_replies(tmp_path: Path):
    """验证 LangChain 的模型循环、工作区写入与自定义制品流。"""
    model = ToolChatModel(responses=[
        AIMessage(content='{"mode":"tools"}'),
        AIMessage(content="", tool_calls=[
            {"name": "write_file", "args": {"path": "report.txt", "content": "hello"}, "id": "write"},
        ]),
        AIMessage(content="", tool_calls=[
            {"name": "export_file", "args": {"path": "report.txt"}, "id": "export"},
        ]),
        AIMessage(content="工具阶段完成。"),
        AIMessage(content="已导出文件。"),
    ])
    runtime = LangChainAgentRuntime(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        public_base_url="http://127.0.0.1:8000",
        skills_root=Path(__file__).parents[1] / "skills",
        workspace_root=tmp_path / "workspace",
        model_factory=lambda: model,
    )
    events = [event async for event in runtime.stream(GatewayRequest("导出文本", "session"))]
    assert [event.type for event in events] == [
        "run.created", "artifact.ready", "message.delta", "run.completed",
    ], events
    assert Path(events[1].data["path"]).read_text(encoding="utf-8") == "hello"
    assert events[2].data["delta"] == "已导出文件。"

class GatedReplyModel(ToolChatModel):
    """主动卡住流尾，检验首个增量确实早于模型结束。"""

    release_reply: asyncio.Event
    final_history: list[BaseMessage] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs).model_copy(deep=True)
        reply = result.generations[0].message
        if isinstance(reply, AIMessage) and reply.tool_calls and reply.tool_calls[0]["name"] == "create_document_file":
            source = next(item for item in messages if isinstance(item, ToolMessage) and item.tool_call_id == "read")
            reply.tool_calls[0]["args"]["sections"][0]["paragraphs"] = [source.text]
        return result

    async def astream(self, input, config=None, *, stop=None, **kwargs):
        self.final_history = self._convert_input(input).to_messages()
        yield AIMessageChunk(content="已处理")
        await self.release_reply.wait()
        yield AIMessageChunk(content="。")


@pytest.mark.asyncio
@pytest.mark.parametrize("compose", [False, True])
async def test_streams_final_reply_and_composes_document_from_tools(tmp_path: Path, compose: bool):
    """直接回复即时流出，组合任务从真实文件读取到文档发布再流式答复。"""
    steps: list[BaseMessage] = [AIMessage(content=json.dumps({"mode": "tools" if compose else "direct"}))]
    if compose:
        steps.extend([
            AIMessage(content="这是工具执行中的说明。", tool_calls=[
                {"name": "read_file", "args": {"path": "facts.txt"}, "id": "read"},
            ]),
            AIMessage(content="", tool_calls=[
                {"name": "create_document_file", "args": {
                    "skill_id": "docx", "title": "经营摘要",
                    "sections": [{"heading": "统计", "paragraphs": ["占位"]}],
                }, "id": "document"},
            ]),
            AIMessage(content="这是工具阶段的草稿。"),
        ])
    model = GatedReplyModel(responses=steps, release_reply=asyncio.Event())
    runtime = LangChainAgentRuntime(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        public_base_url="http://127.0.0.1:8000",
        skills_root=Path(__file__).parents[1] / "skills",
        workspace_root=tmp_path / "workspace",
        model_factory=lambda: model,
    )
    if compose:
        from integrated_agent.runtimes.agent.tools import SessionWorkspace
        file = SessionWorkspace(runtime.workspace_root, "case").resolve("facts.txt")
        file.parent.mkdir(parents=True)
        file.write_text("verified-value-42", encoding="utf-8")

    async with aclosing(runtime.stream(GatewayRequest("读取并生成摘要" if compose else "你好", "case"))) as events:
        assert (await anext(events)).type == "run.created"
        if compose:
            artifact = await asyncio.wait_for(anext(events), timeout=3)
            assert artifact.type == "artifact.ready"
            with ZipFile(artifact.data["path"]) as document:
                assert b"verified-value-42" in document.read("word/document.xml")
        first = await asyncio.wait_for(anext(events), timeout=3)
        assert first.type == "message.delta"
        assert first.data["delta"] == "已处理"
        assert not model.release_reply.is_set()
        model.release_reply.set()
        rest = [event async for event in events]
    assert [event.type for event in rest] == ["message.delta", "run.completed"]
    if compose:
        tool_outputs = [message.text for message in model.final_history if isinstance(message, ToolMessage)]
        assert any("verified-value-42" in output for output in tool_outputs)
        assert any("/v1/artifacts/" in output for output in tool_outputs)
    else:
        assert not any(isinstance(message, ToolMessage) for message in model.final_history)
