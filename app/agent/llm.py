"""OpenAI-compatible LLM client with automatic per-model fallback.

Security model
--------------
The LLM API key is received **per request** from the calling backend (which
owns all secrets) and is used only to authenticate the upstream call. It is
never written to logs, never persisted, and never echoed back in responses.
"""

from typing import Any, Dict, List, Sequence, Tuple

import httpx

DEFAULT_LLM_BASE_URL = "https://api.groq.com/openai/v1"


class LlmError(Exception):
    """Raised when every candidate model failed."""

    def __init__(
        self,
        message: str,
        last_model: str,
        last_status: int,
        last_body: str,
        attempts: List[Dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.last_model = last_model
        self.last_status = last_status
        self.last_body = last_body
        self.attempts = attempts


async def chat_with_fallback(
    *,
    api_key: str,
    models: Sequence[str],
    messages: List[Dict[str, str]],
    temperature: float = 0.4,
    max_tokens: int = 1200,
    timeout: float = 35.0,
    llm_base_url: str = DEFAULT_LLM_BASE_URL,
) -> Tuple[str, str, Dict[str, Any], List[Dict[str, Any]]]:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint.

    Tries each candidate model in order and returns on the first HTTP 200:
    ``(reply, model, usage, attempts)``. Raises :class:`LlmError` when every
    model fails (transport errors included).
    """
    base = llm_base_url.rstrip("/")
    url = f"{base}/chat/completions"
    attempts: List[Dict[str, Any]] = []
    last_status = 0
    last_body = "No response from LLM"

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in models:
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }

            try:
                response = await client.post(
                    url,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
            except httpx.HTTPError as exc:
                last_status = 0
                last_body = f"transport error: {exc}"
                attempts.append({"model": model, "http_status": 0, "ok": False})
                continue

            if response.status_code == 200:
                data = response.json()
                reply = ""
                usage: Dict[str, Any] = {}
                try:
                    reply = data["choices"][0]["message"]["content"] or ""
                    usage = data.get("usage") or {}
                except (KeyError, IndexError, TypeError):
                    pass
                attempts.append({"model": model, "http_status": 200, "ok": True})
                return reply, data.get("model", model), usage, attempts

            last_status = response.status_code
            last_body = response.text[:2000]
            attempts.append({"model": model, "http_status": last_status, "ok": False})

    raise LlmError(
        f"LLM HTTP {last_status}: {last_body[:500]}",
        last_model=models[-1] if models else "",
        last_status=last_status,
        last_body=last_body,
        attempts=attempts,
    )
