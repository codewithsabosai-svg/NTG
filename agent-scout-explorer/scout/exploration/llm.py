"""LLM clients. `LLMClient` is the only model boundary; `OpenAIClient` talks to the provider configured in .env."""
from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMError(Exception):
    """Transport or provider failure (the reply never arrived)."""


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, str]], *, stage: str, max_tokens: int,
                 timeout: float) -> LLMResponse: ...


class OpenAIClient:
    """POST {BASE_URL}/chat/completions with BASE_URL, API_KEY, MODEL from .env (environment variables win)."""

    def __init__(self, env_file: str | os.PathLike | None = None):
        path = env_file or find_env_file()
        cfg = {**(read_env_file(path) if path else {}), **os.environ}
        self.base_url, self.api_key, self.model = (cfg.get(k, "") for k in ("BASE_URL", "API_KEY", "MODEL"))
        if not self.base_url or not self.model:
            raise ValueError(f"BASE_URL and MODEL must be set (in .env or the environment); looked in {path or 'no .env'}")
        self.url = self.base_url.rstrip("/") + "/chat/completions"

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def complete(self, messages, *, stage, max_tokens, timeout) -> LLMResponse:
        """One chat completion. Transient failures (timeouts, 429, 5xx, connection errors) are retried up to
        twice with backoff, always inside `timeout`; anything else fails at once."""
        body = json.dumps({"model": self.model, "messages": messages, "max_completion_tokens": max_tokens,
                           "response_format": {"type": "json_object"}}).encode()
        deadline = time.monotonic() + max(timeout, 1.0)
        for attempt in range(3):
            req = urllib.request.Request(self.url, data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.api_key}"})
            wait = None
            try:
                with urllib.request.urlopen(req, timeout=max(deadline - time.monotonic(), 1.0)) as r:
                    data = json.loads(r.read(4_000_000))
                usage = data.get("usage") or {}
                return LLMResponse(data["choices"][0]["message"]["content"] or "",
                                   usage.get("prompt_tokens"), usage.get("completion_tokens"))
            except urllib.error.HTTPError as ex:
                err = LLMError(f"HTTP {ex.code}: {ex.read(2_000).decode('utf-8', 'replace')[:300]}")
                if ex.code not in self.RETRY_STATUS:
                    raise err from None
                ra = ex.headers.get("Retry-After") if ex.headers else None
                wait = min(float(ra), 5.0) if ra and ra.replace(".", "", 1).isdigit() else None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as ex:
                err = LLMError(f"{type(ex).__name__}: {ex}"[:300])
                reason = getattr(ex, "reason", ex)
                if isinstance(reason, (ConnectionRefusedError, socket.gaierror)):
                    raise err from None   # nothing listening / unknown host: retrying cannot help
            except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as ex:
                raise LLMError(f"{type(ex).__name__}: {ex}"[:300]) from None
            wait = wait if wait is not None else 1.0 * (attempt + 1)
            if attempt == 2 or time.monotonic() + wait + 1.0 > deadline:
                raise err from None
            time.sleep(wait)
        raise AssertionError("unreachable")


@dataclass
class ScriptedLLM:
    """Test double. Each item: a dict/str reply, an Exception to raise, or callable(stage, messages) -> reply.
    Replies are consumed in order; when exhausted, `default` (if given) answers."""
    script: list[Any]
    default: Any = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, messages, *, stage, max_tokens, timeout) -> LLMResponse:
        self.calls.append({"stage": stage, "messages": messages, "timeout": timeout})
        if self.script:
            item = self.script.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            raise LLMError("script exhausted")
        if callable(item) and not isinstance(item, type):
            item = item(stage, messages)
        if isinstance(item, BaseException):
            raise item
        return LLMResponse(item if isinstance(item, str) else json.dumps(item))


def extract_json(text: str) -> str:
    """Tolerate ```json fences and prose around a single JSON object."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, re.S)
    if m:
        return m.group(1)
    a, b = t.find("{"), t.rfind("}")
    return t[a:b + 1] if a != -1 and b > a else t


def find_env_file() -> Path | None:
    """Nearest .env walking up from the current folder, then from this project's folder."""
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        for d in (base, *base.parents):
            if (d / ".env").is_file():
                return d / ".env"
    return None


def read_env_file(path: str | os.PathLike) -> dict[str, str]:
    """KEY=VALUE lines; '#' comments and surrounding quotes are ignored. Values are never logged."""
    out: dict[str, str] = {}
    for line in Path(path).read_text("utf-8", errors="replace").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k and not k.startswith("#"):
            out[k.strip()] = v.strip().strip("'\"")
    return out
