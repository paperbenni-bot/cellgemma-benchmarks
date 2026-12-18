"""Minimal sequential Bifrost/llama.cpp client with health checks."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .config import (
    BIFROST_API_KEY,
    BIFROST_COMPLETIONS_URL,
    BIFROST_HEALTH_URL,
    LLAMA_HEALTH_URL,
    MODEL_ID,
)
from .prompts import request_body


def _get_json(url: str, timeout: int = 10) -> Any:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def check_health() -> dict[str, Any]:
    bifrost = _get_json(BIFROST_HEALTH_URL)
    llama = _get_json(LLAMA_HEALTH_URL)
    if not isinstance(bifrost, dict) or bifrost.get("status") != "ok":
        raise RuntimeError(f"Bifrost unhealthy: {bifrost}")
    if not isinstance(llama, dict) or llama.get("status") != "ok":
        raise RuntimeError(f"llama.cpp unhealthy: {llama}")
    return {"bifrost": bifrost, "llama_cpp": llama}


def complete(
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    timeout: int = 3600,
) -> tuple[dict[str, Any], float]:
    body = request_body(prompt, max_tokens, temperature, top_p, top_k)
    body["model"] = MODEL_ID
    request = urllib.request.Request(
        BIFROST_COMPLETIONS_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {BIFROST_API_KEY}",
        },
        method="POST",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload: dict[str, Any] = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:2000]
        raise RuntimeError(f"Bifrost HTTP {exc.code}: {detail}") from exc
    return payload, time.monotonic() - start


def extract_text(payload: dict[str, Any]) -> str:
    try:
        text = payload["choices"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected completion payload: {payload}") from exc
    if not isinstance(text, str):
        raise TypeError("completion text is not a string")
    return text
