from __future__ import annotations

import asyncio
import base64
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aibot import WSClient, generate_req_id


UPLOAD_MEDIA_INIT = "aibot_upload_media_init"
UPLOAD_MEDIA_CHUNK = "aibot_upload_media_chunk"
UPLOAD_MEDIA_FINISH = "aibot_upload_media_finish"
CHUNK_SIZE = 512 * 1024
MAX_FILE_SIZE = 20 * 1024 * 1024


@dataclass(frozen=True)
class UploadedMedia:
    """企业微信上传完成后返回的媒体标识和类型。"""
    # 企业微信上传成功后用于发送原生文件消息的引用。
    media_id: str
    media_type: str


class WeComMediaClient:
    """负责企业微信分片上传以及原生文件消息发送。"""
    def __init__(self, client: WSClient) -> None:
        """注入负责发送企业微信协议请求的 SDK 客户端。"""
        self.client = client

    async def upload_file(self, path: Path) -> UploadedMedia:
        """将 path 所指文件按企业微信协议分片上传，返回媒体引用。"""
        content = path.read_bytes()
        if not content:
            raise ValueError("不能向企业微信上传空文件")
        if len(content) > MAX_FILE_SIZE:
            raise ValueError("企业微信文件消息不能超过 20MB")

        chunks = [
            content[offset : offset + CHUNK_SIZE]
            for offset in range(0, len(content), CHUNK_SIZE)
        ]
        init_result = await self._request(
            UPLOAD_MEDIA_INIT,
            {
                "type": "file",
                "filename": path.name,
                "total_size": len(content),
                "total_chunks": len(chunks),
                "md5": hashlib.md5(content).hexdigest(),
            },
        )
        upload_id = str(init_result.get("body", {}).get("upload_id", ""))
        # 只有初始化成功并取得上传标识后才开始发送分片。
        if not upload_id:
            raise RuntimeError("企业微信没有返回 upload_id")

        for chunk_index, chunk in enumerate(chunks):
            await self._upload_chunk(
                upload_id=upload_id,
                chunk_index=chunk_index,
                chunk=chunk,
            )

        finish_result = await self._request(
            UPLOAD_MEDIA_FINISH,
            {"upload_id": upload_id},
        )
        body = finish_result.get("body", {})
        media_id = str(body.get("media_id", ""))
        if not media_id:
            raise RuntimeError("企业微信没有返回 media_id")
        return UploadedMedia(
            media_id=media_id,
            media_type=str(body.get("type", "file")),
        )

    async def send_file(self, chat_id: str, path: Path) -> UploadedMedia:
        """上传 path 后将媒体交付给 chat_id 对应的会话。"""
        media = await self.upload_file(path)
        await self.client.send_message(
            chat_id,
            {
                "msgtype": "file",
                "file": {"media_id": media.media_id},
            },
        )
        return media

    async def _upload_chunk(
        self,
        *,
        upload_id: str,
        chunk_index: int,
        chunk: bytes,
    ) -> None:
        """将从零开始编号的 chunk_index 与 chunk 提交到 upload_id。"""
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                await self._request(
                    UPLOAD_MEDIA_CHUNK,
                    {
                        "upload_id": upload_id,
                        "chunk_index": chunk_index,
                        "base64_data": base64.b64encode(chunk).decode("ascii"),
                    },
                )
                return
            except Exception as exc:
                last_error = exc
                # 只重试本分片，避免重新初始化或重复上传全部内容。
                if attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            f"企业微信文件分片 {chunk_index} 上传失败"
        ) from last_error

    async def _request(
        self,
        command: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """发送 command 和 body，将企业微信 SDK 响应转成普通字典。"""
        frame = {"headers": {"req_id": generate_req_id(command)}}
        result = await self.client.reply(frame, body, command)
        return dict(result)
