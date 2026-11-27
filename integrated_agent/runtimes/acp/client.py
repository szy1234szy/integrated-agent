"""持久化 codex ACP 后端：把 codex 当成一个长期会话，每条消息 = 这个会话里的一轮 prompt。

和第17课的一次性 run_acp_task 不同：这里**只 spawn 一次 codex、只建一次会话**，之后所有
prompt 复用同一个 session_id——非 new_session() 不重建（满足“会话不被动重置”）。session_update
里的文本块（agent_message_chunk）实时推进队列，供上层流式回传给 IM。
"""
from __future__ import annotations

import asyncio
import os
import shutil
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import Any, AsyncIterator, cast

from acp import PROTOCOL_VERSION, Client, spawn_agent_process, text_block
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    ToolCallUpdate,
)

CODEX_ACP_VERSION = "@agentclientprotocol/codex-acp@0.0.46"


def codex_command() -> tuple[str, tuple[str, ...]]:
    """codex 通过 npx 的 ACP 适配器启动（codex CLI 本身不直接讲 ACP）。"""
    npx = shutil.which("npx")
    if not npx:
        raise RuntimeError("未找到 npx。请先安装 Node.js，并确认 npx 在 PATH 中。")
    if os.name == "nt":
        # 用 Node 直接运行 npm 的 npx 脚本，保留标准输入输出协议。
        node = shutil.which("node")
        npx_cli = Path(npx).with_name("node_modules") / "npm/bin/npx-cli.js"
        if node and npx_cli.is_file():
            return node, (str(npx_cli), "-y", CODEX_ACP_VERSION)
    return npx, ("-y", CODEX_ACP_VERSION)


class _StreamingClient:
    """ACP Client：把 agent_message_chunk 文本推进当前 sink 队列。

    自动批准由调用方显式配置，缺省时选择拒绝或取消。
    """

    def __init__(self, auto_approve: bool = False) -> None:
        """初始化 ACP 回调状态，auto_approve 控制是否接受权限请求。"""
        # 只在当前提示词执行期间指向回调队列。
        self.sink: asyncio.Queue[str | None] | None = None
        self.auto_approve = auto_approve

    def on_connect(self, conn: Any) -> None:
        """保存 ACP SDK 提供的连接对象 conn。"""
        self._conn = conn

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        """接收 session_id 的增量 update，将文本送入当前轮次的队列。"""
        content = getattr(update, "content", None)
        text = getattr(content, "text", None)
        if getattr(content, "type", None) == "text" and isinstance(text, str) and self.sink is not None:
            self.sink.put_nowait(text)

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        """按配置从 options 选择允许或拒绝项，tool_call 表示触发请求的工具调用。"""
        pool = options
        pick = None
        if self.auto_approve:
            pick = next((o for o in pool if o.kind.startswith("allow")), None)
        # 按协议从服务端提供的拒绝项中选择，缺少选项时取消请求。
        if pick is None:
            pick = next((o for o in pool if o.kind.startswith("reject")), None)
        if pick is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=pick.option_id)
        )

    async def write_text_file(self, **kwargs: Any) -> None:
        """拒绝 ACP 写文件回调，当前客户端未声明该能力。"""
        raise RuntimeError("no fs write capability")

    async def read_text_file(self, **kwargs: Any) -> Any:
        """拒绝 ACP 读文件回调，当前客户端未声明该能力。"""
        raise RuntimeError("no fs read capability")

    async def create_terminal(self, **kwargs: Any) -> Any:
        """拒绝 ACP 创建终端的请求。"""
        raise RuntimeError("no terminal capability")

    async def terminal_output(self, **kwargs: Any) -> Any:
        """拒绝 ACP 读取终端输出的请求。"""
        raise RuntimeError("no terminal capability")

    async def release_terminal(self, **kwargs: Any) -> None:
        """拒绝 ACP 释放终端的请求。"""
        raise RuntimeError("no terminal capability")

    async def wait_for_terminal_exit(self, **kwargs: Any) -> Any:
        """拒绝 ACP 等待终端退出的请求。"""
        raise RuntimeError("no terminal capability")

    async def kill_terminal(self, **kwargs: Any) -> None:
        """拒绝 ACP 终止终端进程的请求。"""
        raise RuntimeError("no terminal capability")

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """拒绝未注册的扩展方法，method 是收到的方法名。"""
        raise RuntimeError(f"unsupported ext method: {method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """忽略当前客户端未处理的扩展通知。"""
        return None


class CodexAcpClient:
    """长期持有一个 codex ACP 会话；prompt_stream 在同一会话里跑一轮并流式吐文本。"""

    def __init__(self, cwd: str | Path | None = None, *, auto_approve: bool = False) -> None:
        """准备 Codex 子进程命令，cwd 为工作目录，auto_approve 控制权限请求策略。"""
        self._command, self._args = codex_command()
        self._cwd = Path(cwd or Path.cwd()).resolve()
        self._client = _StreamingClient(auto_approve=auto_approve)
        self._stack: AsyncExitStack | None = None
        self._conn: Any = None
        self._lock = asyncio.Lock()
        # 防止同一客户端同时启动多个进程或首个会话。
        self._startup_lock = asyncio.Lock()
        self.session_id: str | None = None
        self.sessions: list[str] = []      # 本次运行建过的所有 codex 会话
        self.agent_info: str = ""

    async def ensure_started(self) -> None:
        """串行建立连接与首个会话，初始化失败时关闭子进程。"""
        async with self._startup_lock:
            # 已有连接时复用同一进程和会话，保留前轮对话。
            if self._conn is not None:
                return
            async with AsyncExitStack() as stack:
                connection, _process = await stack.enter_async_context(
                    spawn_agent_process(
                        cast(Client, self._client), self._command, *self._args,
                        cwd=self._cwd, transport_kwargs={"stderr": None},
                    )
                )
                async with asyncio.timeout(90):
                    init = await connection.initialize(
                        protocol_version=PROTOCOL_VERSION,
                        client_capabilities=ClientCapabilities(),
                        client_info=Implementation(
                            name="wecom-acp-router", title="WeCom ACP Router", version="0.1.0"
                        ),
                    )
                    session = await connection.new_session(cwd=str(self._cwd), mcp_servers=[])
                self.agent_info = init.agent_info.name if init.agent_info else "codex"
                self.session_id = str(session.session_id)
                self.sessions.append(self.session_id)
                self._stack = stack.pop_all()
                self._conn = connection

    async def new_session(self) -> str:
        """在已连接的进程中创建并切换到新会话。"""
        await self.ensure_started()
        session = await self._conn.new_session(cwd=str(self._cwd), mcp_servers=[])
        sid = str(session.session_id)
        self.session_id = sid
        self.sessions.append(sid)
        return sid

    def list_sessions(self) -> list[str]:
        """返回该进程已创建的会话标识副本。"""
        return list(self.sessions)

    def switch(self, session_id: str) -> bool:
        """切到一个已存在的会话；未知 id 返回 False。"""
        if session_id in self.sessions:
            self.session_id = session_id
            return True
        return False

    async def prompt_stream(self, text: str) -> AsyncIterator[str]:
        """在当前 ACP 会话提交 text，按到达顺序产出回复片段。"""
        await self.ensure_started()
        async with self._lock:  # 同一会话一次只跑一轮，串行化
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            self._client.sink = queue
            task = asyncio.create_task(
                self._conn.prompt(prompt=[text_block(text)], session_id=self.session_id)
            )
            task.add_done_callback(lambda _t: queue.put_nowait(None))
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
            finally:
                self._client.sink = None
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            if not task.cancelled():
                await task  # 让 prompt 的异常（如有）抛出来

    async def close(self) -> None:
        """释放当前对象持有的连接和会话资源。"""
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._conn = None
            self.session_id = None


async def _selftest() -> None:
    """同一会话连发两轮，验证会话持久（第二轮能记得第一轮内容）。"""
    backend = CodexAcpClient()
    try:
        print("启动 codex ACP 会话…")
        await backend.ensure_started()
        print(f"agent={backend.agent_info} session={backend.session_id}")

        print("\n[第1轮] 记住一个数字 73，只回复'好的'：")
        async for delta in backend.prompt_stream("请记住数字 73。只回复两个字：好的。"):
            print(delta, end="", flush=True)
        sid1 = backend.session_id

        print("\n\n[第2轮] 我刚让你记的数字是多少？（同一会话，应记得）：")
        async for delta in backend.prompt_stream("我刚让你记住的数字是多少？只回数字。"):
            print(delta, end="", flush=True)
        print(f"\n\n两轮 session 一致：{sid1 == backend.session_id}（{backend.session_id}）")
    finally:
        await backend.close()


if __name__ == "__main__":
    asyncio.run(_selftest())
