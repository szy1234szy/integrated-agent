from __future__ import annotations

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

PACKAGE_ROOT = Path(__file__).parent
PROJECT_ROOT = PACKAGE_ROOT.parent


def load_model_settings() -> None:
    """从项目环境文件加载模型配置。"""
    project_env = PROJECT_ROOT / ".env"
    load_dotenv(project_env if project_env.is_file() else find_dotenv(usecwd=True))


def build_chat_model() -> ChatOpenAI:
    """按原有环境变量连接 OpenAI 兼容模型服务。"""
    load_model_settings()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请在 .env 中配置 DEEPSEEK_API_KEY")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    return ChatOpenAI(
        model=os.environ.get("DEEPSEEK_DEFAULT_MODEL", "deepseek-v4-flash"),
        base_url=base_url,
        api_key=SecretStr(api_key),
        temperature=0,
        timeout=90,
        max_retries=1,
        extra_body={"thinking": {"type": "disabled"}} if base_url.rstrip("/") == "https://api.deepseek.com" else None,
    )
