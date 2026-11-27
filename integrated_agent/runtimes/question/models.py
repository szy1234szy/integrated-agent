from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DomainModel(BaseModel):
    # 问数领域对象的公共 Pydantic 配置。
    model_config = ConfigDict(extra="forbid")


class TaskCreate(DomainModel):
    # 提交问数任务时接收的请求参数。
    # 用户提出的经营问题。
    question: str = Field(min_length=1)
    # 提交方标识，供任务受理和事件记录使用。
    requester: str = "course-user"
    # 请求来源渠道，用于区分 Web 与其他入口。
    channel: str = "web"


class TaskRequest(TaskCreate):
    # 服务受理之后派发到 Worker 的内部任务。
    # 服务生成的任务标识，用于查询状态和订阅事件。
    task_id: str = Field(min_length=1)


class TaskAccepted(DomainModel):
    # 任务受理响应，包含状态和查询、订阅地址。
    # 服务生成的任务标识，用于查询状态和订阅事件。
    task_id: str
    status: Literal["accepted"] = "accepted"
    # 查询任务当前状态和结果的 HTTP 地址。
    task_url: str
    # 订阅任务事件的 SSE 地址。
    events_url: str


class Claim(DomainModel):
    # 可引用查询证据的一条业务结论。
    # 结论在当前任务中的标识。
    claim_id: str
    text: str
    # 支撑当前结论或图表的证据标识集合。
    evidence_ids: list[str] = Field(default_factory=list)


class EvidenceRef(DomainModel):
    # 结论与具体查询结果之间的引用信息。
    # 证据在当前任务中的标识，可供结论和图表引用。
    evidence_id: str
    # 用于定位同一次快照中的查询产物。
    query_id: str
    # 对查询结果的逻辑引用，供输出追踪。
    result_ref: str
    summary: str


class ChartSeries(DomainModel):
    # 图表的一组数据点，按分类顺序与横轴对齐。
    name: str
    # 按横轴分类顺序排列的数值。
    values: list[float]


class ChartSpec(DomainModel):
    # 提供给客户端的图表配置及来源证据。
    chart_id: str
    title: str
    chart_type: Literal["bar", "line"]
    # 图表展示单位，来自指标转换规则。
    unit: str
    # 图表横轴标签，顺序与系列数据点对应。
    categories: list[str]
    # 一组或多组共享横轴的指标数据。
    series: list[ChartSeries]
    # 支撑当前结论或图表的证据标识集合。
    evidence_ids: list[str] = Field(default_factory=list)


class TaskResult(DomainModel):
    # 工作流交付的答案、结论、证据、图表与 Trace。
    # 服务生成的任务标识，用于查询状态和订阅事件。
    task_id: str
    status: Literal["completed", "partial"]
    answer: str
    claims: list[Claim]
    # 归一后的查询证据，供答案生成和核验使用。
    evidence: list[EvidenceRef]
    evidence_refs: list[str]
    charts: list[ChartSpec] = Field(default_factory=list)
    # 实际参与分析的数据快照标识。
    data_snapshot_id: str
    # 任务执行轨迹的引用。
    trace_ref: str


class TaskSnapshot(DomainModel):
    # 供客户端轮询的任务状态及已产生的结果或错误。
    # 服务生成的任务标识，用于查询状态和订阅事件。
    task_id: str
    status: Literal["accepted", "running", "completed", "failed"]
    # 已生成的任务结果，完成前可以为空。
    result: TaskResult | None = None
    # 失败任务的错误说明，其他状态下通常为空。
    error: str | None = None


class TaskEvent(DomainModel):
    # 带序号的任务事件，由 SSE 按序发送。
    # 服务生成的任务标识，用于查询状态和订阅事件。
    task_id: str
    # 任务内单调递增的事件序号，SSE 可据此续接。
    sequence: int
    event_type: str
    # 事件载荷，具体字段随事件类型而定。
    data: dict[str, Any] = Field(default_factory=dict)
    # 事件创建时刻，统一使用 UTC。
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
