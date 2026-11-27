"""问数 LangGraph 编排与运行入口。"""

import asyncio
from dataclasses import dataclass
from operator import add
from pathlib import Path
from typing import Annotated, Any, TypedDict, cast
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from integrated_agent.config import build_chat_model

from ..trace_log import TraceLog, observe, save_run
from ..utils.catalog import build_rewrite_catalog, load_catalog
from .chunks.execute_sql import execute_sql
from .chunks.final_answer import compose_final_answer
from .chunks.generate_sql import generate_sql
from .chunks.normalize import normalize_results
from .chunks.rewrite import rewrite_question

PIPELINE_VERSION = "langgraph-1.0.0"
PROMPT_VERSION = "3.5.0"


class QuestionInput(TypedDict):
    """问数图输入。"""

    # 用户提出的经营问题。
    question: str


class QuestionState(QuestionInput):
    """同一任务的图状态，列表 reducer 合并并行分支。"""
    # 保留改写后的需求与子问题，是并行调度和排序的依据。
    rewrite: dict[str, Any]
    # 各 SQL 生成分支返回的工作项，由列表归并器追加。
    sql_tasks: Annotated[list[dict[str, Any]], add]
    # 各查询分支返回的结果，由列表归并器追加。
    query_results: Annotated[list[dict[str, Any]], add]
    # 归一后的查询证据，供答案生成和核验使用。
    evidence: list[dict[str, Any]]
    # 答复节点交付的结构化答案。
    final_answer: dict[str, Any]
    # 用于区分最终答复失败与部分 SQL 分支失败。
    final_failed: bool


class SubquestionInput(TypedDict):
    """传入 SQL 生成节点的分支工作项。"""

    subquestion: dict[str, Any]


class QueryInput(TypedDict):
    """传入 SQL 执行节点的分支工作项。"""

    sql_task: dict[str, Any]


@dataclass(frozen=True)
class AnalysisContext:
    """当前执行专属的目录、模型和 Trace。"""

    # 源数据表、字段及业务指标的完整目录。
    catalog: dict[str, Any]
    # 提供给问题改写阶段的业务目录子集。
    rewrite_catalog: dict[str, Any]
    database_path: Path
    # 本次问数绑定的数据版本。
    snapshot_id: str
    # 存放本次查询结果文件的目录。
    result_directory: Path
    # 本次运行专属的追踪记录。
    trace: TraceLog
    # 当前运行使用的对话模型。
    model: BaseChatModel


async def rewrite(state: QuestionState, runtime: Runtime[AnalysisContext]):
    """改写问题并保存子问题列表。"""
    c = runtime.context
    with observe(c.trace, "node", "rewrite_question"):
        return {"rewrite": await rewrite_question(state["question"], c.rewrite_catalog, c.trace, c.model)}


def dispatch_sql(state: QuestionState) -> list[Send]:
    """每个子问题派发一个 SQL 生成节点。"""
    return [Send("generate_sql", {"subquestion": item}) for item in state["rewrite"]["subquestions"]]


async def prepare(state: SubquestionInput, runtime: Runtime[AnalysisContext]):
    """生成单个 SQL 工作项。"""
    c = runtime.context
    with observe(c.trace, "node", "generate_sql"):
        task = await generate_sql(state["subquestion"], c.catalog, c.database_path, c.snapshot_id, c.trace, c.model)
        return {"sql_tasks": [task]}


def dispatch_queries(state: QuestionState) -> list[Send]:
    """在 SQL 生成全部结束后派发查询。"""
    return [Send("execute_sql", {"sql_task": task}) for task in state["sql_tasks"]]


async def query(state: QueryInput, runtime: Runtime[AnalysisContext]):
    """执行单个查询并合入结果。"""
    c = runtime.context
    with observe(c.trace, "node", "execute_sql"):
        result = await execute_sql(state["sql_task"], c.database_path, c.result_directory, c.trace)
        return {"query_results": [result]}


def normalize(state: QuestionState, runtime: Runtime[AnalysisContext]):
    """按改写顺序汇总证据。"""
    trace = runtime.context.trace
    with observe(trace, "node", "normalize_results"):
        order = {item["subquestion_id"]: i for i, item in enumerate(state["rewrite"]["subquestions"])}
        results = sorted(state["query_results"], key=lambda item: order[item["subquestion_id"]])
        return {"evidence": normalize_results(results, state["rewrite"], trace)}


async def compose(state: QuestionState, runtime: Runtime[AnalysisContext]):
    """生成最终答复及失败标志。"""
    c = runtime.context
    with observe(c.trace, "node", "compose_final_answer"):
        answer, failed = await compose_final_answer(state["question"], state["evidence"], c.trace, c.model)
        return {"final_answer": answer, "final_failed": failed}


builder = StateGraph(QuestionState, context_schema=AnalysisContext, input_schema=QuestionInput)
builder.add_node("rewrite_question", rewrite)
builder.add_node("generate_sql", prepare)
builder.add_node("sql_ready", lambda state: {})
builder.add_node("execute_sql", query)
builder.add_node("normalize_results", normalize)
builder.add_node("compose_final_answer", compose)
builder.add_edge(START, "rewrite_question")
builder.add_conditional_edges("rewrite_question", dispatch_sql, ["generate_sql"])
builder.add_edge("generate_sql", "sql_ready")
builder.add_conditional_edges("sql_ready", dispatch_queries, ["execute_sql"])
builder.add_edge("execute_sql", "normalize_results")
builder.add_edge("normalize_results", "compose_final_answer")
builder.add_edge("compose_final_answer", END)
QUESTION_DATA_FLOW = builder.compile(name="question-data")


async def run_question(
    question: str,
    *,
    task_id: str,
    database_path: Path,
    output_directory: Path,
    max_concurrency: int = 4,
    model: BaseChatModel | None = None,
) -> dict[str, Any]:
    """运行一次完整问数 Flow，并保存结果与 Trace。

    question 是用户原始问题，task_id 用作 Trace 标识。
    database_path 指向只读快照，output_directory 保存查询结果和日志。
    max_concurrency 限制同一次分析的图节点并发，model 可用于注入测试模型。
    """

    if not question.strip():
        raise ValueError("question must not be empty")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")

    trace = TraceLog(task_id, uuid4().hex)
    run = {
        "task_id": task_id,
        "execution_id": trace.execution_id,
        "question": question,
        "pipeline_version": PIPELINE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "dataset_version": "unknown",
        "data_snapshot_id": None,
        "events": trace.events,
    }
    try:
        with observe(trace, "langgraph.execution", task_id):
            catalog = await asyncio.to_thread(load_catalog, database_path)
            rewrite_catalog = build_rewrite_catalog(catalog)
            metadata = cast(dict[str, Any], catalog["metadata"])
            snapshot_id = str(metadata["data_snapshot_id"])
            run.update(dataset_version=str(metadata.get("analysis_export_version", "unknown")), data_snapshot_id=snapshot_id)
            context = AnalysisContext(
                catalog, rewrite_catalog, database_path, snapshot_id,
                output_directory / "results", trace, model or build_chat_model(),
            )
            state = await QUESTION_DATA_FLOW.ainvoke(
                {"question": question}, {"max_concurrency": max_concurrency}, context=context,
            )
    except Exception as error:
        # 改写或运行初始化失败时也保留已发生的 Trace，并继续由 Worker 发布失败终态。
        run.update(
            status="failed", rewrite={"subquestions": []}, sql_tasks=[], query_results=[],
            evidence=[], final_answer=None,
        )
        try:
            await asyncio.to_thread(save_run, run, output_directory)
        except OSError as trace_error:
            error.add_note(f"Trace 保存失败: {trace_error}")
        raise

    rewrite = cast(dict[str, Any], state["rewrite"])
    order = {
        str(item["subquestion_id"]): index
        for index, item in enumerate(rewrite["subquestions"])
    }
    sql_tasks = sorted(
        cast(list[dict[str, Any]], state["sql_tasks"]),
        key=lambda item: order[str(item["subquestion_id"])],
    )
    query_results = sorted(
        cast(list[dict[str, Any]], state["query_results"]),
        key=lambda item: order[str(item["subquestion_id"])],
    )
    evidence = sorted(
        cast(list[dict[str, Any]], state["evidence"]),
        key=lambda item: order[str(item["subquestion_id"])],
    )
    final_answer = cast(dict[str, Any], state["final_answer"])
    final_failed = bool(state.get("final_failed", False))
    branch_failed = any(item["status"] == "failed" for item in sql_tasks) or any(
        item["status"] in {"failed", "skipped"} for item in query_results
    )
    # 最终答案失败优先于分支失败，后者保留部分成功结果。
    status = "failed" if final_failed else "partial" if branch_failed else "completed"
    run.update(
        status=status, rewrite=rewrite, sql_tasks=sql_tasks, query_results=query_results,
        evidence=evidence, final_answer=final_answer,
    )
    await asyncio.to_thread(save_run, run, output_directory)
    return run


__all__ = ["PIPELINE_VERSION", "PROMPT_VERSION", "QUESTION_DATA_FLOW", "run_question"]
