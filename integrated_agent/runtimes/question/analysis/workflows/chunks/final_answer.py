"""阶段五：只依据本次证据形成最终回答。"""

from pathlib import Path
from typing import Any


from ...prompts_chain import invoke_prompt
from ...trace_log import TraceLog


PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts/final_answer.yaml"
REVIEW_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "prompts/final_answer_review.yaml"
)


def _append_missing_gross_profit(
    answer: dict[str, Any],
    *,
    question: str,
    evidence: list[dict[str, Any]],
) -> None:
    """依据 question 和本次 evidence 补足 answer 中遗漏的毛利事实。"""
    if "毛利" not in question or "毛利率" not in question:
        return
    answer_text = str(answer.get("answer", ""))
    if "毛利" in answer_text.replace("毛利率", ""):
        return

    facts: list[str] = []
    evidence_ids: list[str] = []
    for item in evidence:
        for row in item.get("display_rows_preview", []):
            if not isinstance(row, dict):
                continue
            gross_profit = next(
                (
                    str(value)
                    for column, value in row.items()
                    if "gross_profit_cents" in str(column)
                    and "change" not in str(column)
                    and "diff" not in str(column)
                ),
                None,
            )
            if gross_profit is None:
                continue
            label = next(
                (
                    str(value)
                    for column, value in row.items()
                    if str(column)
                    in {"category", "channel", "city", "product", "order_year"}
                ),
                "当前范围",
            )
            facts.append(f"{label} {gross_profit}")
            evidence_ids.append(str(item["evidence_id"]))
    if not facts:
        return

    verified_text = "；".join(facts)
    answer["answer"] = f"{answer_text} 毛利核对：{verified_text}。"
    answer.setdefault("claims", []).append(
        {
            "claim_id": "host-verified-gross-profit",
            "text": f"毛利核对：{verified_text}",
            "evidence_ids": sorted(set(evidence_ids)),
        }
    )


async def compose_final_answer(
    question: str, evidence: list[dict[str, Any]], trace: TraceLog, model: Any,
) -> tuple[dict[str, Any], bool]:
    """生成并复核答案，校验所有证据引用。"""
    final_failed = False
    final_error: BaseException | None = None
    try:
        result = await invoke_prompt(
                PROMPT_PATH,
                {
                    "question": question,
                    "evidence": evidence,
                    "evidence_ids": [item["evidence_id"] for item in evidence],
                    "data_snapshot_ids": sorted(
                        {str(item["data_snapshot_id"]) for item in evidence}
                    ),
                },
                model,
                trace,
            )
        draft_answer = dict(result)
        try:
            reviewed = await invoke_prompt(
                    REVIEW_PROMPT_PATH,
                    {
                        "question": question,
                        "evidence": evidence,
                        "draft_answer": draft_answer,
                        "evidence_ids": [
                            item["evidence_id"] for item in evidence
                        ],
                    },
                    model,
                    trace,
                )
            answer = dict(reviewed)
        except Exception:
            answer = draft_answer
        if not isinstance(answer.get("answer"), str) or not answer["answer"].strip():
            raise ValueError("模型未返回最终答案文本")
        answer.setdefault("claims", [])
        answer.setdefault("limitations", [])
        if not answer["limitations"]:
            answer["limitations"] = [
                "结论仅适用于当前数据快照及问题指定的时间、指标和维度范围。"
            ]
        offered = {item["evidence_id"] for item in evidence}
        unknown = {
            evidence_id
            for claim in answer["claims"]
            for evidence_id in claim.get("evidence_ids", [])
            if evidence_id not in offered
        }
        # 模型只能引用本轮实际生成的证据标识。
        if unknown:
            raise ValueError(
                f"unknown evidence references: {', '.join(sorted(unknown))}"
            )
        _append_missing_gross_profit(
            answer,
            question=question,
            evidence=evidence,
        )
    except Exception as exc:
        final_failed = True
        final_error = exc
        answer = {
            "answer": "本次运行未能生成带有效证据引用的最终结论。",
            "claims": [],
            "limitations": [f"final stage failed: {type(exc).__name__}: {exc}"],
        }
    trace.log(
        layer="business",
        event_type="business.answer.composed",
        status="failed" if final_failed else "completed",
        subject_id=trace.task_id,
        input={"evidence_ids": [item["evidence_id"] for item in evidence]},
        output=answer,
        facts={
            "claim_count": len(answer["claims"]),
            "evidence_count": len(evidence),
            "limitation_count": len(answer["limitations"]),
        },
        error=final_error,
    )

    return answer, final_failed


__all__ = [
    "REVIEW_PROMPT_PATH",
    "_append_missing_gross_profit",
    "compose_final_answer",
]
