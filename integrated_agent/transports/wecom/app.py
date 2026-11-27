from __future__ import annotations

from typing import Any

from aibot import WSClient, generate_req_id

from integrated_agent.gateway import (
    AgentGateway,
    GatewayAttachment,
    GatewayRequest,
)
from integrated_agent.runtimes.agent import WorkspaceFileService

from .presenter import WeComEventPresenter


class WeComAssistant:
    """将企业微信文本和文件回调接入统一网关。"""
    def __init__(
        self,
        *,
        client: WSClient,
        gateway: AgentGateway,
        file_service: WorkspaceFileService,
        presenter: WeComEventPresenter,
    ) -> None:
        """注入 SDK、网关、文件服务及事件呈现器并注册回调。"""
        self.client = client
        self.gateway = gateway
        self.file_service = file_service
        self.presenter = presenter
        client.on("authenticated")(self.on_authenticated)
        client.on("message.text")(self.on_text)
        client.on("message.file")(self.on_file)

    @staticmethod
    def session_id(frame: dict[str, Any]) -> str:
        """从 frame 提取会话标识，依次尝试会话、用户与请求字段。"""
        body = frame.get("body", {})
        return str(
            body.get("chatid")
            or body.get("from", {}).get("userid")
            or frame.get("req_id")
        )

    def on_authenticated(self) -> None:
        """在机器人认证完成后输出启动提示。"""
        print("企业微信综合智能助理已认证，默认使用自动路由。")

    async def on_text(self, frame: dict[str, Any]) -> None:
        """解析 frame 的文本，处理路由命令或交给网关。"""
        body = frame.get("body", {})
        text = (body.get("text", {}) or {}).get("content", "").strip()
        if not text:
            return
        session_id = self.session_id(frame)
        if text.startswith("/agent"):
            reply = await self.gateway.handle_command(
                text,
                session_id=session_id,
            )
            stream_id = generate_req_id("agent")
            await self.client.reply_stream(
                frame,
                stream_id,
                reply,
                True,
            )
            return
        request = GatewayRequest(text=text, session_id=session_id)
        await self.presenter.reply(
            frame,
            self.gateway.stream(request),
            session_id=session_id,
        )

    async def on_file(self, frame: dict[str, Any]) -> None:
        """下载 frame 中的附件并保存，再构造带附件的网关请求。"""
        body = frame.get("body", {})
        file_info = body.get("file", {}) or {}
        download_url = str(file_info.get("url", ""))
        aes_key = str(file_info.get("aeskey", "")) or None
        if not download_url:
            stream_id = generate_req_id("agent")
            await self.client.reply_stream(
                frame,
                stream_id,
                "文件消息缺少下载地址。",
                True,
            )
            return
        session_id = self.session_id(frame)
        try:
            content, downloaded_name = await self.client.download_file(
                download_url,
                aes_key,
            )
            filename = str(
                downloaded_name
                or file_info.get("filename")
                or file_info.get("name")
                or "upload.bin"
            )
            source_path = self.file_service.save_upload(
                session_id=session_id,
                filename=filename,
                content=content,
            )
        except Exception as exc:
            stream_id = generate_req_id("agent")
            await self.client.reply_stream(
                frame,
                stream_id,
                f"文件下载或保存失败：{exc}",
                True,
            )
            return
        request = GatewayRequest(
            text=f"处理上传文件：{filename}",
            session_id=session_id,
            attachments=(
                GatewayAttachment(
                    path=source_path,
                    filename=filename,
                ),
            ),
        )
        await self.presenter.reply(
            frame,
            self.gateway.stream(request),
            session_id=session_id,
        )

    def run(self) -> None:
        """启动 SDK 的企业微信 WebSocket 接收循环。"""
        self.client.run()

