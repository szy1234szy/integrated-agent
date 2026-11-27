from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from integrated_agent.storage import ArtifactStore, StoredArtifact

from .renderers import DOCUMENT_MIME_TYPES, render_document


DOCUMENT_SKILL_IDS = ("docx", "xlsx", "pdf", "pptx")


class DocumentArtifactAction:
    """渲染、回读校验及发布文档。"""

    def __init__(self, artifact_store: ArtifactStore) -> None:
        """注入 artifact_store，供工作区文件校验后发布。"""
        self.artifact_store = artifact_store

    @staticmethod
    def normalize_title(value: object) -> str:
        """将标题 value 转换为可用的文件名主体，并限制长度。"""
        title = re.sub(
            r"[^0-9A-Za-z._\-\u4e00-\u9fff]+",
            "_",
            str(value).strip(),
        ).strip("._")
        return (title or "企业经营分析")[:80]

    @staticmethod
    def validate_skill_id(skill_id: str) -> str:
        """验证 skill_id 对应宿主支持的文档格式。"""
        if skill_id not in DOCUMENT_SKILL_IDS:
            raise ValueError(f"未授权的文档 Skill：{skill_id}")
        return skill_id

    @staticmethod
    def normalize_sections(
        value: object,
    ) -> list[tuple[str, list[str]]]:
        """从模型返回的 value 提取有标题和有效正文的章节，并限制规模。"""
        if not isinstance(value, list):
            raise ValueError("模型未返回 sections 列表")
        sections: list[tuple[str, list[str]]] = []
        for item in value[:12]:
            if not isinstance(item, dict):
                continue
            heading = str(item.get("heading", "")).strip()[:120]
            raw_paragraphs = item.get("paragraphs", [])
            if not heading or not isinstance(raw_paragraphs, list):
                continue
            paragraphs = [
                str(paragraph).strip()[:2_000]
                for paragraph in raw_paragraphs[:20]
                if str(paragraph).strip()
            ]
            if paragraphs:
                sections.append((heading, paragraphs))
        if not sections:
            raise ValueError("模型未返回可写入文件的章节")
        return sections

    def execute(
        self,
        *,
        workspace: Path,
        skill_id: str,
        title: str,
        sections_json: str,
    ) -> StoredArtifact:
        """保存工作区文件并核对内容摘要后发布制品。

        workspace 是会话目录，skill_id 决定文档格式。
        title 是文件标题，sections_json 是受大小限制的章节数据。
        """
        skill_id = self.validate_skill_id(skill_id)
        title = self.normalize_title(title)
        if len(sections_json.encode("utf-8")) > 64_000:
            raise ValueError("模型生成的文档结构超过 64KB 上限")
        sections = self.normalize_sections(json.loads(sections_json))
        content = render_document(skill_id, title, sections)
        output_dir = (workspace / "outputs").resolve()
        # 检查解析后的输出路径，避免目录映射越过工作区。
        if not output_dir.is_relative_to(workspace.resolve()):
            raise ValueError("输出目录必须位于会话工作区")
        output_dir.mkdir(parents=True, exist_ok=True)
        workspace_path = output_dir / f"{uuid4().hex}-{title}.{skill_id}"
        workspace_path.write_bytes(content)
        saved = workspace_path.read_bytes()
        # 校验实际回读的文件字节，再发布可下载副本。
        if sha256(saved).digest() != sha256(content).digest():
            raise RuntimeError("工作区文件发布前摘要校验失败")
        return self.artifact_store.save(
            filename=f"{title}.{skill_id}",
            content=saved,
            mime_type=DOCUMENT_MIME_TYPES[skill_id],
        )
