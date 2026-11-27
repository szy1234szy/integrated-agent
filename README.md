# 综合智能体服务

通过企业微信统一接入通用 Agent、经营问数和 Codex ACP。问数服务可独立运行，通过 HTTP/SSE 向网页和企业微信交付答案、证据和图表。

- **LangChain** 负责意图分类、文档技能选择、模型调用和回复流。组合任务可使用搜索、浏览、文件工作区和计算工具，再使用同一工具循环生成文档。
- **LangGraph** 负责问数流程。问题改写后为各子问题并行生成并预检 SQL，随后并行只读执行，汇总证据并生成和复核答案。
- **FastAPI 与企业微信** 沿用任务、SSE 和文件交付接口。ACP 通过会话内显式命令选择。

## 在 Windows 启动

在项目根目录执行，使用 Python 3.11 或更新版本。本次验收使用 Python 3.13。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`。可通过 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_DEFAULT_MODEL` 指定支持 JSON 模式和工具调用的 OpenAI 兼容模型。

```powershell
.\.venv\Scripts\python run_server.py
```

打开 [问数页面](http://127.0.0.1:8000/) 并输入「统计 2025 年每月订单数量」。任务接口如下。

| 方法和路径 | 用途 |
| --- | --- |
| `GET /health` 与 `GET /ready` | 检查进程及队列 Worker |
| `POST /v1/tasks` | 提交含 `question` 的 JSON，返回 202 和任务链接。队列满返回 503 |
| `GET /v1/tasks/{task_id}` | 获取任务状态、答案、证据引用和图表 |
| `GET /v1/tasks/{task_id}/events` | 消费 SSE，直到 `task.completed` 或 `task.failed` |
| `GET /v1/artifacts/{artifact_id}/{filename}` | 下载文件制品 |

### 企业微信

保持问数服务运行，在 `.env` 中填写 `WECOM_BOT_ID`、`WECOM_BOT_SECRET`，再执行 `.\.venv\Scripts\python run_im_assistant.py`。

- `/agent auto` 根据意图在 `agent` 和 `question` 中选择。
- `/agent agent` 使用通用 Agent。支持生成 DOCX、XLSX、PPTX、PDF，接收 XLSX、DOCX 和 Markdown 附件。Markdown 转换生成 PDF。
- `/agent question` 使用经营问数服务。
- `/agent codex` 显式切换到 ACP。需要 Node.js、npx 及可用的 Codex 登录。权限请求默认拒绝或取消。

通用 Agent 默认通过 Docker 运行 Python 和白名单命令。镜像默认使用 `python:3.13-slim`，可在 `.env` 配置 `AGENT_SANDBOX_IMAGE`。使用 `trusted_local` 会以宿主账号运行 Python。公开搜索可通过 `AGENT_SEARCH_BACKEND` 和 DDGS 的代理配置选择可访问的服务。

两个进程默认共享项目的 `workspace/artifacts`。跨主机部署时，需要让问数服务读取企业微信进程发布的制品目录。任务状态和事件保存在进程内，问数结果和 Trace 写入 `logs/<task_id>/`。

## 验证

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\pyright --pythonpath .venv/Scripts/python.exe
.\.venv\Scripts\python load_test.py --help
```

## 实现与测试入口

- [通用 Agent 与文档交付](integrated_agent/runtimes/agent/runtime.py) · [工具与流式回复测试](tests/test_document_skills.py)
- [问数分析图](integrated_agent/runtimes/question/analysis/workflows/main_flow.py) · [真实 SQLite 与 SSE 测试](tests/test_langgraph_workflow.py)
- [有界任务队列](integrated_agent/runtimes/question/service.py) · [并发和背压测试](tests/test_concurrency.py)

项目参考第 26 课的 Agently 综合智能体集成工程，并使用 LangChain 与 LangGraph 重构执行链路。SQLite 文件用于课程演示和本地回归。
