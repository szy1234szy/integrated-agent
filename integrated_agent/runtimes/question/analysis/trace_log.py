"""记录问数业务、LangGraph 节点和模型调用事实。"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Literal



TraceLayer = Literal["business", "framework"]
TraceStatus = Literal["started", "completed", "failed", "retrying", "observed"]

_TRACE_LAYERS = {"business", "framework"}
_TRACE_STATUSES = {"started", "completed", "failed", "retrying", "observed"}
def bounded(
    value: Any,
    *,
    string_limit: int = 2_000,
    item_limit: int = 50,
    depth: int = 0,
) -> Any:
    """把事实转换为可写入 JSON 的有限值。"""

    if depth >= 8:
        return "<max-depth>"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {
            str(key): bounded(
                item,
                string_limit=string_limit,
                item_limit=item_limit,
                depth=depth + 1,
            )
            for key, item in list(value.items())[:item_limit]
        }
    if isinstance(value, (list, tuple)):
        return [
            bounded(
                item,
                string_limit=string_limit,
                item_limit=item_limit,
                depth=depth + 1,
            )
            for item in value[:item_limit]
        ]
    if isinstance(value, str) and len(value) > string_limit:
        return value[:string_limit] + "…"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return bounded(
            model_dump(mode="json"),
            string_limit=string_limit,
            item_limit=item_limit,
            depth=depth + 1,
        )
    return str(value)


def _error_payload(error: Any) -> dict[str, Any] | None:
    """将异常或错误值转换为可序列化的记录。"""
    if error is None:
        return None
    if isinstance(error, BaseException):
        return {"type": type(error).__name__, "message": str(error)}
    if isinstance(error, Mapping):
        return bounded(error)
    model_dump = getattr(error, "model_dump", None)
    if callable(model_dump):
        payload = model_dump(mode="json")
        if isinstance(payload, Mapping):
            return bounded(
                {
                    "type": payload.get("type"),
                    "message": payload.get("message"),
                    "retryable": payload.get("retryable"),
                    "fatal": payload.get("fatal"),
                    "code": payload.get("code"),
                }
            )
    return {"type": type(error).__name__, "message": str(error)}


class TraceLog:
    """一次 LangGraph 执行的有序事实列表。"""

    def __init__(self, task_id: str, execution_id: str) -> None:
        """按 task_id 和 execution_id 初始化本次问数的 Trace 容器。"""
        if not task_id.strip():
            raise ValueError("task_id must not be empty")
        if not execution_id.strip():
            raise ValueError("execution_id must not be empty")
        self.task_id = task_id
        self.execution_id = execution_id
        self.events: list[dict[str, Any]] = []

    def log(
        self,
        *,
        layer: TraceLayer,
        event_type: str,
        status: TraceStatus,
        subject_id: str | None = None,
        input: Any = None,
        output: Any = None,
        facts: Mapping[str, Any] | None = None,
        error: Any = None,
        runtime: Mapping[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """以同一结构追加一条业务或框架事实。"""

        if layer not in _TRACE_LAYERS:
            raise ValueError(f"unsupported trace layer: {layer}")
        if status not in _TRACE_STATUSES:
            raise ValueError(f"unsupported trace status: {status}")
        if not event_type.strip():
            raise ValueError("event_type must not be empty")
        event = {
            "event_id": f"{self.task_id}:event:{len(self.events) + 1:04d}",
            "task_id": self.task_id,
            "execution_id": self.execution_id,
            "layer": layer,
            "event_type": event_type,
            "status": status,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "subject_id": subject_id,
            "input": bounded(input) if input is not None else None,
            "output": bounded(output) if output is not None else None,
            "facts": bounded(dict(facts or {})),
            "error": _error_payload(error),
            "runtime": bounded(dict(runtime)) if runtime is not None else None,
        }
        self.events.append(event)
        return event


@contextmanager
def observe(trace: TraceLog, event: str, subject: str, **facts: Any):
    """记录独立执行、节点或模型调用的起止状态。"""
    trace.log(layer="framework", event_type=f"{event}.started", status="started",
              subject_id=subject, facts=facts)
    started = perf_counter()
    try:
        yield facts
    except Exception as error:
        facts["duration_ms"] = round((perf_counter() - started) * 1000, 2)
        trace.log(layer="framework", event_type=f"{event}.failed", status="failed",
                  subject_id=subject, facts=facts, error=error)
        raise
    else:
        facts["duration_ms"] = round((perf_counter() - started) * 1000, 2)
        trace.log(layer="framework", event_type=f"{event}.completed", status="completed",
                  subject_id=subject, facts=facts)


def task_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从 events 提取工作流的执行状态与时间线。"""
    return [
        {
            "task_id": event["task_id"],
            "execution_id": event["execution_id"],
            "event_type": event["event_type"],
            "status": event["status"],
            "timestamp": event["timestamp"],
            "error": event["error"],
        }
        for event in events
        if str(event.get("event_type", "")).startswith("langgraph.execution.")
    ]


def stage_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从 events 汇总每个图节点的执行次数及状态。"""
    grouped: dict[str, dict[str, Any]] = {}
    for event in events:
        if not str(event.get("event_type", "")).startswith("node."):
            continue
        facts = event.get("facts") or {}
        if facts.get("operator_kind") not in {None, "node"}:
            continue
        stage = str(facts.get("node_name") or event.get("subject_id") or "unknown")
        current = grouped.setdefault(
            stage,
            {
                "stage": stage,
                "status": "started",
                "instance_count": 0,
                "completed_count": 0,
                "failed_count": 0,
                "started_at": event.get("timestamp"),
                "completed_at": None,
                "input_shapes": [],
                "output_shapes": [],
            },
        )
        if event.get("event_type") == "node.started":
            current["instance_count"] += 1
        if event.get("status") == "completed":
            current["completed_count"] += 1
            current["completed_at"] = event.get("timestamp")
        if event.get("status") == "failed":
            current["failed_count"] += 1
            current["completed_at"] = event.get("timestamp")
        if event.get("input") is not None and event["input"] not in current["input_shapes"]:
            current["input_shapes"].append(event["input"])
        if event.get("output") is not None and event["output"] not in current["output_shapes"]:
            current["output_shapes"].append(event["output"])
        current["status"] = (
            "failed"
            if current["failed_count"]
            else "completed"
            if current["completed_count"] >= current["instance_count"] > 0
            else "started"
        )
    return list(grouped.values())


def operation_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从 events 提取可按阶段和任务追踪的业务操作。"""
    return [
        {
            "event_id": event["event_id"],
            "event_type": event["event_type"],
            "subject_id": event["subject_id"],
            "status": event["status"],
            "timestamp": event["timestamp"],
            "input": event["input"],
            "output": event["output"],
            "facts": event["facts"],
            "error": event["error"],
        }
        for event in events
        if event.get("layer") == "business"
    ]


def attempt_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按来源和业务尝试次数合并模型调用事件。"""
    grouped: dict[tuple[str, Any], dict[str, Any]] = {}
    for event in events:
        if not str(event.get("event_type", "")).startswith("model."):
            continue
        facts = dict(event.get("facts") or {})
        key = (str(event.get("subject_id") or "unknown"), facts.get("attempt_index"))
        current = grouped.setdefault(
            key,
            {
                "subject_id": key[0],
                "attempt_index": key[1],
                "status": event.get("status"),
                "started_at": None,
                "completed_at": None,
                "facts": {},
                "error": None,
                "events": [],
            },
        )
        current["events"].append(event["event_type"])
        current["facts"].update(facts)
        if event.get("status") == "started":
            current["started_at"] = event.get("timestamp")
        if event.get("status") in {"completed", "failed", "retrying"}:
            current["status"] = event["status"]
            current["completed_at"] = event.get("timestamp")
        if event.get("error") is not None:
            current["error"] = event["error"]
    return list(grouped.values())


def sql_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从 events 提取 SQL 预检及执行相关的操作。"""
    return [
        event
        for event in operation_view(events)
        if event["event_type"] in {"business.sql.prepared", "business.sql.executed"}
    ]


def evidence_view(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从 events 提取证据创建和答案生成相关的操作。"""
    return [
        event
        for event in operation_view(events)
        if event["event_type"]
        in {"business.evidence.created", "business.answer.composed"}
    ]


def save_run(run: dict[str, Any], output_directory: Path) -> None:
    """在 execution 结束后保存运行结果与六种 Trace 视图。"""

    output_directory.mkdir(parents=True, exist_ok=True)
    serializable_run = {
        str(key): bounded(value)
        for key, value in run.items()
        if key != "events"
    }
    events = [bounded(event) for event in run.get("events", [])]
    serializable_run["events"] = events
    (output_directory / "run.json").write_text(
        json.dumps(serializable_run, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_directory / "events.jsonl").write_text(
        "\n".join(json.dumps(event, ensure_ascii=False) for event in events) + "\n",
        encoding="utf-8",
    )
    summary = {
        "task_id": serializable_run["task_id"],
        "execution_id": serializable_run.get("execution_id"),
        "status": serializable_run["status"],
        "question": serializable_run["question"],
        "data_snapshot_id": serializable_run["data_snapshot_id"],
        "subquestion_count": len(serializable_run["rewrite"]["subquestions"]),
        "query_count": len(serializable_run["query_results"]),
        "evidence_count": len(serializable_run["evidence"]),
        "event_count": len(events),
        "tasks": task_view(events),
        "stages": stage_view(events),
        "operations": operation_view(events),
        "attempts": attempt_view(events),
        "sql_facts": sql_view(events),
        "evidence_facts": evidence_view(events),
        "final_answer": serializable_run["final_answer"],
    }
    (output_directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


__all__ = [
    "TraceLog",
    "attempt_view",
    "bounded",
    "evidence_view",
    "operation_view",
    "save_run",
    "sql_view",
    "stage_view",
    "task_view",
]
