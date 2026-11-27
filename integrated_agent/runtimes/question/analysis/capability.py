from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable

from .runner import run_question


RunQuestion = Callable[..., Awaitable[dict[str, Any]]]


class QuestionAnalysisCapability:
    """封装问数分析及其任务级日志目录，对工作图提供统一入口。"""
    def __init__(
        self,
        *,
        logs_root: Path,
        runner: RunQuestion = run_question,
    ) -> None:
        """指定 logs_root，并允许注入兼容问数运行函数 runner。"""
        self.logs_root = logs_root
        self.runner = runner

    async def analyze(
        self,
        *,
        task_id: str,
        question: str,
    ) -> dict[str, Any]:
        """在 task_id 对应目录分析 question，并返回包含 Trace 引用的结果。"""
        output_directory = self.logs_root / task_id
        run = await self.runner(
            question,
            task_id=task_id,
            output_directory=output_directory,
        )
        run["trace_ref"] = (output_directory / "run.json").resolve().as_uri()
        return run
