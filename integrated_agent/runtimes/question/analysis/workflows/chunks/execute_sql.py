"""阶段三：执行一个已预检的 SQL 工作项。"""

import asyncio
from pathlib import Path
from typing import Any


from ...trace_log import TraceLog
from ...utils.database import execute_sql as run_sql


async def execute_sql(
    task: dict[str, Any], database_path: Path, result_directory: Path, trace: TraceLog,
) -> dict[str, Any]:
    """执行已预检的查询并记录结果引用。

    database_path 指向 SQLite 数据快照，task 是已预检的工作项。
    result_directory 保存成功执行的结果文件。
    """
    result = await asyncio.to_thread(
        run_sql,
        database_path,
        task,
        result_directory,
    )
    completed = result["status"] == "completed"
    trace.log(
        layer="business",
        event_type="business.sql.executed",
        status="completed" if completed else "failed",
        subject_id=str(task["subquestion_id"]),
        input={
            "subquestion_id": task["subquestion_id"],
            "sql": task.get("sql"),
            "attempt_count": task.get("attempt_count"),
        },
        output=result,
        facts={
            "query_id": result.get("query_id"),
            "row_count": result.get("row_count"),
            "result_ref": result.get("result_ref"),
            "sql_fingerprint": result.get("sql_fingerprint"),
            "data_snapshot_id": result.get("data_snapshot_id"),
        },
        error=(
            None
            if completed
            else RuntimeError(result.get("error") or f"query {result['status']}")
        ),
    )
    return result


__all__ = ["execute_sql"]
