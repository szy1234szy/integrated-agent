"""用脚本化 LangChain 模型验证真实 SQLite 的两阶段并行链路。"""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from integrated_agent.runtimes.question.analysis.workflows.main_flow import run_question
from integrated_agent.runtimes.question.analysis.utils.database import validate_sql


DATABASE = Path(__file__).parents[1] / "data" / "business_analysis.sqlite"


class QuestionModel(FakeMessagesListChatModel):
    """按输入节点和子问题响应，使并行顺序不影响测试。"""

    break_right_branch: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        data = json.loads(messages[-1].text)
        if "subquestion" in data:
            item = data["subquestion"]
            subquestion_id = item["subquestion_id"]
            sql = "SELECT COUNT(*) AS order_count FROM order_performance"
            if subquestion_id == "q2" and (not data["repair"] or self.break_right_branch):
                sql = "SELECT COUNT(*) AS order_count FROM unavailable_table"
            payload = {"subquestion_id": subquestion_id, "sql": sql}
        elif "evidence" in data:
            payload = {
                "answer": "经营数据已汇总。",
                "claims": [
                    {"claim_id": "c1", "text": "已查询订单数。", "evidence_ids": data["evidence_ids"]},
                ],
                "limitations": [],
            }
        else:
            base: dict[str, Any] = {
                "metrics": ["order_count"], "time_scopes": ["全部"], "comparisons": ["汇总"],
            }
            payload = {
                "normalized_question": "查询订单数",
                "requirements": [{"requirement_id": "r1", "description": "查询订单数", **base}],
                "targets": [
                    {"target_id": key, "requirement_ids": ["r1"], "goal": "查数量", "question": "查询订单数", **base}
                    for key in ("q1", "q2")
                ],
            }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload)))])


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_question_graph_fanout_repairs_and_joins(tmp_path: Path, partial: bool):
    """校验两分支修复、部分失败、稳定排序、Trace 与真实证据。"""
    result = await run_question(
        "查询订单数",
        task_id="graph-test",
        database_path=DATABASE,
        output_directory=tmp_path,
        max_concurrency=2,
        model=QuestionModel(responses=[], break_right_branch=partial),
    )
    assert result["status"] == ("partial" if partial else "completed")
    assert [task["attempt_count"] for task in result["sql_tasks"]] == [1, 2]
    assert [item["subquestion_id"] for item in result["query_results"]] == ["q1", "q2"]
    assert result["query_results"][1]["status"] == ("skipped" if partial else "completed")
    assert [item["evidence_id"] for item in result["evidence"]] == (
        ["e-q1"] if partial else ["e-q1", "e-q2"]
    )
    assert result["evidence"][0]["rows_preview"][0]["order_count"] > 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {stage["stage"]: stage["instance_count"] for stage in summary["stages"]} == {
        "rewrite_question": 1, "generate_sql": 2, "execute_sql": 2,
        "normalize_results": 1, "compose_final_answer": 1,
    }
    assert sum(attempt["subject_id"] == "q2" for attempt in summary["attempts"]) == 2
    assert len(tuple((tmp_path / "results").glob("*.json"))) == 1


def test_sqlite_checks_actual_catalog_reads():
    """SQLite 本身拒绝对业务目录外的表读取。"""
    from integrated_agent.runtimes.question.analysis.utils.catalog import load_catalog

    snapshot_id = load_catalog(DATABASE)["metadata"]["data_snapshot_id"]
    result = validate_sql(
        DATABASE, "scope", "SELECT m.value FROM order_performance, dataset_metadata AS m",
        snapshot_id, attempt_count=1,
    )
    assert result["status"] == "failed"


def test_http_sse_to_langgraph_and_chat_completions(tmp_path: Path, monkeypatch):
    """经实际 HTTP 路由和 LangChain ChatOpenAI 请求格式运行问数。"""
    import httpx
    from fastapi.testclient import TestClient
    from langchain_openai import ChatOpenAI

    from integrated_agent.bootstrap.question_service import build_question_service
    from integrated_agent.runtimes.question.analysis.workflows import main_flow
    from integrated_agent.transports.http import create_question_api

    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        assert body["messages"][-1]["role"] == "user"
        calls.append(json.loads(body["messages"][-1]["content"]))
        model = QuestionModel(responses=[])
        answer = model.invoke(body["messages"]).text
        return httpx.Response(200, json={
            "id": f"chatcmpl-{len(calls)}", "object": "chat.completion", "created": 0,
            "model": "test", "usage": {"prompt_tokens": 31, "completion_tokens": 5, "total_tokens": 36}, "choices": [
                {"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}
            ],
        })

    def fake_chat() -> ChatOpenAI:
        return ChatOpenAI(
            model="test", api_key=lambda: "test",
            base_url="http://model.invalid/v1",
            http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )

    monkeypatch.setattr(main_flow, "build_chat_model", fake_chat)
    root = Path(__file__).parents[1]
    app = create_question_api(
        build_question_service(tmp_path), static_root=root / "static",
        artifacts_root=tmp_path / "artifacts",
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        response = client.post("/v1/tasks", json={"question": "查询订单数"})
        assert response.status_code == 202
        urls = response.json()
        events = client.get(urls["events_url"])
        task = client.get(urls["task_url"]).json()
        assert "event: evidence.ready" in events.text
        assert "event: task.completed" in events.text
        assert task["status"] == "completed"
        assert task["result"]["answer"] == "经营数据已汇总。"
    assert len(calls) == 6
    summary_path = tmp_path / "logs" / task["task_id"] / "summary.json"
    observed = json.loads(summary_path.read_text(encoding="utf-8"))["attempts"]
    assert len(observed) == 6
    assert all(item["facts"]["response_id"].startswith("chatcmpl-") for item in observed)
    assert all(item["facts"]["usage"]["total_tokens"] == 36 for item in observed)
    assert all(item["facts"]["duration_ms"] >= 0 for item in observed)


@pytest.mark.asyncio
async def test_rewrite_failure_keeps_trace(tmp_path: Path):
    """图的早期阶段失败仍记录节点、模型调用及执行终态。"""
    malformed = FakeMessagesListChatModel(responses=[AIMessage(content="not JSON")])
    with pytest.raises(ValueError):
        await run_question(
            "查询订单数",
            task_id="failure-test",
            database_path=DATABASE,
            output_directory=tmp_path,
            model=malformed,
        )
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["tasks"][-1]["event_type"] == "langgraph.execution.failed"
    assert summary["stages"][0]["status"] == "failed"
    assert summary["attempts"][0]["status"] == "failed"
