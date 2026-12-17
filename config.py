"""Project configuration, environment loading, and Gemini LLM helpers."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DB_PATH = BASE_DIR / "mas_state.db"
CHROMA_DIR = BASE_DIR / "chroma_db"
TRACES_DIR = BASE_DIR / "traces"
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"

load_dotenv(dotenv_path=ENV_PATH, override=False)

T = TypeVar("T")

GEMINI_FALLBACK_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]


@dataclass(frozen=True)
class AppConfig:
    """Typed runtime configuration loaded from .env."""

    gemini_api_key: str
    gemini_model: str
    langsmith_tracing: bool
    langsmith_api_key: str
    langsmith_project: str
    langsmith_endpoint: str


def load_config() -> AppConfig:
    """Load and validate configuration from environment variables."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "Missing GEMINI_API_KEY/GOOGLE_API_KEY in environment. "
            "Create .env from .env.example and set your Gemini API key."
        )

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    ls_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    ls_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true" and bool(ls_key)
    ls_project = os.getenv("LANGSMITH_PROJECT", "travel-mas-platform").strip()
    ls_endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()

    if ls_enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = ls_key
        os.environ["LANGSMITH_PROJECT"] = ls_project
        os.environ["LANGSMITH_ENDPOINT"] = ls_endpoint
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=model,
        langsmith_tracing=ls_enabled,
        langsmith_api_key=ls_key,
        langsmith_project=ls_project,
        langsmith_endpoint=ls_endpoint,
    )


def get_llm(model: str | None = None, timeout: int = 30) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance."""
    cfg = load_config()
    return ChatGoogleGenerativeAI(
        model=model or cfg.gemini_model,
        api_key=cfg.gemini_api_key,
        max_retries=1,
        timeout=timeout,
    )


def get_candidate_llms(
    primary_llm: ChatGoogleGenerativeAI | None = None,
) -> list[ChatGoogleGenerativeAI]:
    """Return primary LLM followed by distinct fallback models."""
    primary = primary_llm or get_llm()
    primary_name = getattr(primary, "model", "").replace("models/", "")
    candidates = [primary]
    for fallback_name in GEMINI_FALLBACK_MODELS:
        if fallback_name != primary_name:
            candidates.append(get_llm(model=fallback_name))
    return candidates


def invoke_with_fallback(
    runnables: list,
    prompt,
    config: dict | None = None,
    rounds: int = 4,
    base_delay: float = 2.0,
) -> T:
    """Invoke runnables with retry and model fallback on transient API errors."""
    last_error: Exception | None = None
    for attempt in range(rounds):
        for runnable in runnables:
            try:
                if config is not None:
                    return runnable.invoke(prompt, config=config)
                return runnable.invoke(prompt)
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                is_transient = any(
                    code in err_str
                    for code in (
                        "503",
                        "504",
                        "429",
                        "UNAVAILABLE",
                        "DEADLINE_EXCEEDED",
                        "RESOURCE_EXHAUSTED",
                        "NOT_FOUND",
                        "404",
                    )
                )
                if not is_transient:
                    raise
        if attempt < rounds - 1:
            time.sleep(base_delay * (attempt + 1))

    assert last_error is not None
    raise last_error


async def ainvoke_with_fallback(
    runnables: list,
    prompt,
    config: dict | None = None,
    rounds: int = 4,
    base_delay: float = 2.0,
) -> T:
    """Async version of invoke_with_fallback."""
    import asyncio

    last_error: Exception | None = None
    for attempt in range(rounds):
        for runnable in runnables:
            try:
                if config is not None:
                    return await runnable.ainvoke(prompt, config=config)
                return await runnable.ainvoke(prompt)
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                is_transient = any(
                    code in err_str
                    for code in (
                        "503",
                        "504",
                        "429",
                        "UNAVAILABLE",
                        "DEADLINE_EXCEEDED",
                        "RESOURCE_EXHAUSTED",
                        "NOT_FOUND",
                        "404",
                    )
                )
                if not is_transient:
                    raise
        if attempt < rounds - 1:
            await asyncio.sleep(base_delay * (attempt + 1))

    assert last_error is not None
    raise last_error


def extract_response_text(response) -> str:
    """Extract plain text from a LangChain / Gemini message response."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()
