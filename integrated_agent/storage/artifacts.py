from __future__ import annotations

import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


def _safe_filename(value: str) -> str:
    """清理 value 中不适合制品文件名的字符并设置长度上限。"""
    cleaned = re.sub(r"[^0-9A-Za-z._\-\u4e00-\u9fff]+", "_", value).strip("._")
    return cleaned[:120] or "artifact.bin"


@dataclass(frozen=True)
class StoredArtifact:
    """已发布制品的定位和下载元数据。"""
    # 不透明的下载标识，用来定位已发布副本。
    artifact_id: str
    # 展示和下载所用文件名。
    filename: str
    # 应用可访问的本地文件路径。
    path: Path
    # 媒体类型，可用于客户端识别文件格式。
    mime_type: str
    # 制品内容的字节长度。
    size_bytes: int


class ArtifactStore:
    """用不透明标识保存制品并限制下载解析范围。"""
    def __init__(self, root: Path) -> None:
        """将 root 解析为实际的制品存储根目录。"""
        self.root = root.resolve()

    def save(
        self,
        *,
        filename: str,
        content: bytes,
        mime_type: str | None = None,
    ) -> StoredArtifact:
        """以独立标识保存 content，记录清理后的 filename 和媒体类型。"""
        if not content:
            raise ValueError("generated artifact is empty")
        artifact_id = uuid4().hex
        safe_name = _safe_filename(Path(filename).name)
        artifact_dir = self.root / artifact_id
        artifact_dir.mkdir(parents=True, exist_ok=False)
        path = artifact_dir / safe_name
        path.write_bytes(content)
        resolved_mime = (
            mime_type
            or mimetypes.guess_type(safe_name)[0]
            or "application/octet-stream"
        )
        return StoredArtifact(
            artifact_id=artifact_id,
            filename=safe_name,
            path=path,
            mime_type=resolved_mime,
            size_bytes=len(content),
        )

    def resolve(self, artifact_id: str, filename: str) -> StoredArtifact | None:
        """按 artifact_id 和 filename 查找制品，并核验解析路径在存储目录内。"""
        if re.fullmatch(r"[0-9a-f]{32}", artifact_id) is None:
            return None
        safe_name = _safe_filename(Path(filename).name)
        path = (self.root / artifact_id / safe_name).resolve()
        if self.root not in path.parents or not path.is_file():
            return None
        return StoredArtifact(
            artifact_id=artifact_id,
            filename=safe_name,
            path=path,
            mime_type=(
                mimetypes.guess_type(safe_name)[0]
                or "application/octet-stream"
            ),
            size_bytes=path.stat().st_size,
        )
