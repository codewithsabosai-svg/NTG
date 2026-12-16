"""The one model boundary: settings from .env and a LangChain chat model with structured output.

Settings: OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL from the environment, else API_KEY / BASE_URL /
MODEL from the nearest .env (searched upward from this folder, then from the current folder).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def env_settings() -> dict[str, str | None]:
    """{"api_key", "base_url", "model"}; None for anything not configured."""
    out = {"api_key": os.environ.get("OPENAI_API_KEY"), "base_url": os.environ.get("OPENAI_BASE_URL"),
           "model": os.environ.get("OPENAI_MODEL")}
    from dotenv import dotenv_values
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for d in (start, *start.parents):
            if not (d / ".env").is_file():
                continue
            v = dotenv_values(d / ".env")
            out["api_key"] = out["api_key"] or v.get("OPENAI_API_KEY") or v.get("API_KEY")
            out["base_url"] = out["base_url"] or v.get("OPENAI_BASE_URL") or v.get("BASE_URL")
            out["model"] = out["model"] or v.get("OPENAI_MODEL") or v.get("MODEL")
            if out["api_key"]:
                return out
    return out


def chat_model(*, timeout: float = 120.0):
    """The configured chat model. Raises LLMUnavailable when no model is configured."""
    s = env_settings()
    if not s["api_key"] or not s["model"]:
        raise LLMUnavailable("no model configured: set API_KEY and MODEL in .env (or OPENAI_API_KEY / OPENAI_MODEL)")
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=s["model"], api_key=s["api_key"], base_url=s["base_url"], timeout=timeout, max_retries=2)


def structured(schema: type[T], system: str, user: str, *, timeout: float = 120.0) -> T:
    """One chat completion parsed into `schema`. Raises LLMUnavailable when no model is configured."""
    return chat_model(timeout=timeout).with_structured_output(schema).invoke([("system", system), ("user", user)])
