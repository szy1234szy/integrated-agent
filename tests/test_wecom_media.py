from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from integrated_agent.gateway import GatewayEvent
from integrated_agent.storage import ArtifactStore
from integrated_agent.transports.wecom import presenter
from integrated_agent.transports.wecom.media import (
    CHUNK_SIZE,
    WeComMediaClient,
)


class FakeWSClient:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.messages: list[tuple[str, dict[str, Any]]] = []
        self.stream_frames: list[tuple[str, str, bool]] = []

    async def reply_stream(self, frame, stream_id: str, content: str, finish: bool) -> None:
        self.stream_frames.append((stream_id, content, finish))

    async def reply(
        self,
        frame: dict[str, Any],
        body: dict[str, Any],
        command: str,
    ) -> dict[str, Any]:
        self.requests.append((command, body))
        if command == "aibot_upload_media_init":
            return {"body": {"upload_id": "upload-1"}}
        if command == "aibot_upload_media_finish":
            return {
                "body": {
                    "media_id": "media-1",
                    "type": "file",
                }
            }
        return {"body": {}}

    async def send_message(
        self,
        chat_id: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        self.messages.append((chat_id, body))
        return {"errcode": 0}


@pytest.mark.asyncio
async def test_uploads_chunks_then_sends_native_file_message(
    tmp_path: Path,
) -> None:
    path = tmp_path / "经营复盘.docx"
    path.write_bytes(b"x" * (CHUNK_SIZE + 7))
    client = FakeWSClient()

    media = await WeComMediaClient(client).send_file(  # type: ignore[arg-type]
        "chat-1",
        path,
    )

    assert media.media_id == "media-1"
    assert [command for command, _ in client.requests] == [
        "aibot_upload_media_init",
        "aibot_upload_media_chunk",
        "aibot_upload_media_chunk",
        "aibot_upload_media_finish",
    ]
    assert client.requests[0][1]["filename"] == "经营复盘.docx"
    assert client.requests[0][1]["total_chunks"] == 2
    assert client.messages == [
        (
            "chat-1",
            {
                "msgtype": "file",
                "file": {"media_id": "media-1"},
            },
        )
    ]

@pytest.mark.asyncio
async def test_wecom_sends_first_delta_inside_throttle_window(tmp_path: Path, monkeypatch):
    """首段正文绕过路由状态的限速窗口，后续正文保持节流与唯一终态。"""
    client = FakeWSClient()
    transport = presenter.WeComEventPresenter(
        client=client,  # type: ignore[arg-type]
        media=WeComMediaClient(client),  # type: ignore[arg-type]
        artifact_store=ArtifactStore(tmp_path),
    )
    monkeypatch.setattr(presenter, "time", SimpleNamespace(monotonic=lambda: 1.0))

    async def events():
        yield GatewayEvent("route.selected", {"runtime_key": "agent"})
        yield GatewayEvent("message.delta", {"delta": "首段"})
        assert client.stream_frames[-1][1].endswith("首段▍")
        yield GatewayEvent("message.delta", {"delta": "正文"})
        assert len(client.stream_frames) == 2

    await transport.reply({}, events(), session_id="test")
    assert client.stream_frames[-1][1:] == ("首段正文", True)
    assert len({frame[0] for frame in client.stream_frames}) == 1
    assert sum(frame[2] for frame in client.stream_frames) == 1
