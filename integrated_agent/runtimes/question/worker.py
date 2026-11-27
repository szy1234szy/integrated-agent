from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .analysis import QuestionAnalysisCapability
from .charts import build_charts
from .models import Claim, EvidenceRef, TaskRequest, TaskResult
from .stores import InMemoryEventStore


@dataclass
class WorkerDependencies:
    """问数工作图注入的分析能力和统一事件存储。"""
    question_analysis: QuestionAnalysisCapability
    events: InMemoryEventStore


class WorkerInput(TypedDict):
    """问数服务工作图输入。"""

    request: TaskRequest


class WorkerState(WorkerInput):
    """服务工作图中的任务、分析结果和交付结果。"""
    question_analysis_run: dict[str, Any]
    # 已生成的任务结果，完成前可以为空。
    result: TaskResult


async def _stage(
    deps: WorkerDependencies, request: TaskRequest, event_type: str, stage: str,
    **values: Any,
) -> None:
    """发布现有 SSE 阶段事件。"""
    await deps.events.publish(request.task_id, event_type, {"stage": stage, **values})


async def analyze_question(state: WorkerState, runtime: Runtime[WorkerDependencies]):
    """调用问数分析子流程并发布证据事件。"""
    request = state["request"]
    deps = runtime.context
    await deps.events.publish(request.task_id, "task.accepted")
    await _stage(deps, request, "stage.started", "analyze_question")
    run = await deps.question_analysis.analyze(task_id=request.task_id, question=request.question)
    for evidence in cast(list[dict[str, Any]], run.get("evidence", [])):
        await deps.events.publish(
            request.task_id,
            "evidence.ready",
            {
                "evidence_id": evidence.get("evidence_id"),
                "query_id": evidence.get("query_id"),
                "result_ref": evidence.get("result_ref"),
            },
        )
    await _stage(
        deps,
        request,
        "stage.completed",
        "analyze_question",
        pipeline_status=run.get("status"),
        data_snapshot_id=run.get("data_snapshot_id"),
    )
    return {"question_analysis_run": run}


async def publish_answer(state: WorkerState, runtime: Runtime[WorkerDependencies]):
    """构造稳定的任务 DTO 并发布图表和答案。"""
    request = state["request"]
    deps = runtime.context
    await _stage(deps, request, "stage.started", "publish_answer")
    run = state["question_analysis_run"]
    # 分析整体失败由服务发布失败终态；部分分支失败仍允许交付已有证据。
    if run.get("status") == "failed":
        raise RuntimeError("问数流程未能生成有效答案")
    final_answer = cast(dict[str, Any], run["final_answer"])
    claims = [
        Claim.model_validate(item)
        for item in cast(list[dict[str, Any]], final_answer.get("claims", []))
    ]
    evidence = [
        EvidenceRef(
            evidence_id=str(item["evidence_id"]),
            query_id=str(item["query_id"]),
            result_ref=str(item["result_ref"]),
            summary=str(item.get("summary", "")),
        )
        for item in cast(list[dict[str, Any]], run.get("evidence", []))
        if item.get("result_ref")
    ]
    charts = build_charts(
        cast(list[dict[str, Any]], run.get("evidence", []))
    )
    result = TaskResult(
        task_id=request.task_id,
        status="partial" if run.get("status") == "partial" else "completed",
        answer=str(final_answer["answer"]),
        claims=claims,
        evidence=evidence,
        evidence_refs=[item.result_ref for item in evidence],
        charts=charts,
        data_snapshot_id=str(run["data_snapshot_id"]),
        trace_ref=str(run["trace_ref"]),
    )
    await deps.events.publish(
        request.task_id,
        "chart.ready",
        {
            "chart_count": len(result.charts),
            "charts": [
                chart.model_dump(mode="json")
                for chart in result.charts
            ],
        },
    )
    await deps.events.publish(
        request.task_id,
        "answer.ready",
        {
            "answer": result.answer,
            "claim_count": len(result.claims),
            "evidence_count": len(result.evidence),
            "chart_count": len(result.charts),
        },
    )
    await _stage(deps, request, "stage.completed", "publish_answer")
    return {"result": result}


builder = StateGraph(WorkerState, context_schema=WorkerDependencies, input_schema=WorkerInput)
builder.add_node("analyze_question", analyze_question)
builder.add_node("publish_answer", publish_answer)
builder.add_edge(START, "analyze_question")
builder.add_edge("analyze_question", "publish_answer")
builder.add_edge("publish_answer", END)
question_flow = builder.compile(name="enterprise-question-service")


class QuestionWorkflowWorker:
    """通过 LangGraph 执行一个队列任务。"""

    def __init__(self, dependencies: WorkerDependencies) -> None:
        """绑定本工作图使用的分析及事件依赖。"""
        self.dependencies = dependencies

    async def execute_complex_task(self, request: TaskRequest) -> TaskResult:
        """返回供 HTTP 和 SSE 共享的结果。"""
        state = await question_flow.ainvoke({"request": request}, context=self.dependencies)
        return state["result"]
