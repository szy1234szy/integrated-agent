"""通用 Agent 的搜索、工作区和计算工具。"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal
from uuid import uuid4

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool

SandboxMode = Literal["auto", "docker", "trusted_local"]
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOOL_TEXT = 12_000
SHELL_COMMANDS = {"pwd", "ls", "cat", "head", "tail", "wc", "python", "python3"}


class SessionWorkspace:
    """根据完整会话标识生成独立且稳定的目录。"""

    def __init__(self, root: Path, session_id: str) -> None:
        """从 root 和完整 session_id 推导稳定的隔离工作区目录。"""
        parent = root.resolve() / "agent_sessions"
        label = re.sub(r"[^0-9A-Za-z_-]", "_", session_id)[:48]
        digest = sha256(session_id.encode()).hexdigest()[:20]
        # 将可读前缀和完整标识摘要结合，避免会话目录名冲突。
        self.root = parent / f"{label or 'session'}-{digest}"

    def resolve(self, name: str) -> Path:
        """限制工具的工作区路径，包括符号链接解析后的目标。"""
        path = Path(name)
        if path.is_absolute() or path.drive or not (self.root / path).resolve().is_relative_to(self.root):
            raise ValueError("路径必须位于当前会话工作区")
        return (self.root / path).resolve()

    def files(self) -> list[Path]:
        """查找当前会话内的常规文件。"""
        return [
            path for path in islice(self.root.rglob("*"), 1000)
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(self.root)
        ][:100]


async def _browse(url: str) -> str:
    """读取公开网页，将连接地址固定为已验证的公网 IP。"""
    target = httpx.URL(url)
    async with httpx.AsyncClient(trust_env=False, timeout=15, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        # 每一次跳转都重新验证地址，连接继续固定到已经检查的 IP。
        for _ in range(5):
            if target.scheme not in {"http", "https"} or not target.host or target.userinfo:
                raise ValueError("请输入公开网页地址")
            port = target.port or (443 if target.scheme == "https" else 80)
            addresses = await asyncio.wait_for(
                asyncio.to_thread(socket.getaddrinfo, target.host, port, type=socket.SOCK_STREAM),
                timeout=10,
            )
            ips = [ipaddress.ip_address(item[4][0]) for item in addresses]
            if not ips or any(not ip.is_global or ip.is_multicast for ip in ips):
                raise ValueError("仅支持公开网页地址")
            async with client.stream(
                "GET", target.copy_with(host=str(ips[0])),
                headers={"Host": target.netloc.decode("ascii")},
                extensions={"sni_hostname": target.host},
            ) as response:
                if response.is_redirect and (location := response.headers.get("location")):
                    target = target.join(location)
                    continue
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    data.extend(chunk)
                    if len(data) >= 524288:
                        break
                break
        else:
            raise ValueError("公开网页重定向次数过多")
    page = BeautifulSoup(bytes(data), "html.parser")
    for element in page(["script", "style", "noscript"]):
        element.decompose()
    return page.get_text(" ", strip=True)[:MAX_TOOL_TEXT]


def _execute(workspace: SessionWorkspace, sandbox: SandboxMode, arguments: list[str]) -> str:
    """运行带超时的 Python 或白名单命令。"""
    workspace.root.mkdir(parents=True, exist_ok=True)
    if workspace.root.is_symlink() or workspace.root.resolve() != workspace.root:
        raise ValueError("会话工作区必须是普通目录")
    container = f"integrated-agent-{uuid4().hex}"
    if sandbox in {"auto", "docker"}:
        cmd = [
            "docker", "run", "--rm", "--name", container, "--network", "none",
            "--memory", "256m", "--cpus", "1", "--pids-limit", "64", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:rw,size=16m",
            "--mount", f"type=bind,source={workspace.root},target=/workspace",
            "-w", "/workspace", os.getenv("AGENT_SANDBOX_IMAGE", "python:3.13-slim"), *arguments,
        ]
    elif sandbox == "trusted_local":
        if arguments[0] not in {"python", "python3"}:
            raise ValueError("本地模式请使用工作区文件工具或 Python")
        cmd = [sys.executable, *arguments[1:]]
    else:
        raise ValueError("不支持的 AGENT_SANDBOX 配置")
    try:
        with TemporaryFile() as output:
            result = subprocess.run(
                cmd, cwd=workspace.root, stdout=output, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, timeout=30, check=False,
            )
            output.seek(0)
            text = output.read(MAX_TOOL_TEXT).decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as error:
        if sandbox in {"auto", "docker"}:
            subprocess.run(
                ["docker", "rm", "-f", container], capture_output=True, timeout=10, check=False,
            )
        raise RuntimeError("沙盒执行超时") from error
    return f"退出码 {result.returncode}\n{text}"


def build_tools(workspace: SessionWorkspace, sandbox: SandboxMode, publish_file: Callable):
    """将作用范围绑定到本次请求的 LangChain 工具集合。

    workspace 决定文件访问范围，sandbox 决定命令执行方式。
    publish_file 将经过工作区校验的文件发布为制品。
    """

    @tool
    def search(query: str) -> list[dict]:
        """搜索公开资料，返回网页标题、摘要和链接。"""
        proxy = os.getenv("HTTPS_PROXY") or os.getenv("ALL_PROXY")
        backend = os.getenv("AGENT_SEARCH_BACKEND", "auto")
        engine = DDGS(timeout=12, proxy=proxy)
        try:
            try:
                region = "us-en" if backend == "wikipedia" else "cn-zh"
                return engine.text(query[:500], region=region, max_results=5, backend=backend)
            except DDGSException:
                if backend != "auto":
                    raise
                return engine.text(query[:500], max_results=5, backend="wikipedia")
        except DDGSException as error:
            raise RuntimeError("公开搜索服务暂时无可用结果") from error


    @tool
    async def browse(url: str) -> str:
        """读取一个公开网页的可见文本。"""
        try:
            return await asyncio.wait_for(_browse(url), timeout=25)
        except (httpx.HTTPError, OSError, TimeoutError) as error:
            raise RuntimeError("网页读取失败") from error

    @tool
    def list_files() -> list[str]:
        """列出当前会话工作区内的文件。"""
        return [path.relative_to(workspace.root).as_posix() for path in workspace.files()]

    @tool
    def read_file(path: str) -> str:
        """读取当前会话工作区的 UTF-8 文本预览。"""
        with workspace.resolve(path).open("r", encoding="utf-8") as file:
            return file.read(MAX_TOOL_TEXT)

    @tool
    def write_file(path: str, content: str) -> str:
        """在当前会话工作区创建或覆盖 UTF-8 文本文件。"""
        if len(content.encode()) > MAX_FILE_BYTES:
            raise ValueError("内容超过 20MB")
        output = workspace.resolve(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")
        return path

    @tool
    def search_files(query: str) -> list[str]:
        """在当前会话文本文件预览中搜索关键词。"""
        matches = []
        for path in workspace.files():
            try:
                with path.open("r", encoding="utf-8") as file:
                    if query.casefold() in file.read(MAX_TOOL_TEXT).casefold():
                        matches.append(path.relative_to(workspace.root).as_posix())
            except (UnicodeError, OSError):
                continue
        return matches

    @tool
    def export_file(path: str) -> dict:
        """将工作区文件发布为下载制品。"""
        file = workspace.resolve(path)
        if file.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("文件超过 20MB")
        return publish_file(file)

    @tool
    def run_python(code: str) -> str:
        """在配置的沙盒中执行 Python 计算。"""
        return _execute(workspace, sandbox, ["python", "-c", code])

    @tool
    def run_shell(command: str, arguments: list[str]) -> str:
        """使用参数列表执行允许的命令。"""
        if command not in SHELL_COMMANDS:
            raise ValueError("命令必须位于允许列表")
        if sandbox == "trusted_local" and command not in {"python", "python3"}:
            for name in arguments:
                workspace.resolve(name)
            if command == "pwd":
                return str(workspace.root)
            if command == "ls":
                folder = workspace.resolve(arguments[0] if arguments else ".")
                return "\n".join(path.name for path in islice(folder.iterdir(), 100))
            displays = []
            for name in arguments:
                with workspace.resolve(name).open("r", encoding="utf-8") as file:
                    content = file.read(MAX_TOOL_TEXT)
                lines = content.splitlines()
                if command == "head":
                    content = "\n".join(lines[:10])
                elif command == "tail":
                    content = "\n".join(lines[-10:])
                elif command == "wc":
                    content = f"{len(lines)} {len(content.split())} {len(content.encode())}"
                displays.append(content)
            return "\n".join(displays)
        return _execute(workspace, sandbox, [command, *arguments])

    return [search, browse, list_files, read_file, write_file, search_files, export_file, run_python, run_shell]
