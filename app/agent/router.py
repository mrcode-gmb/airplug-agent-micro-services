"""Agent chat router.

Contract with the calling backend
--------------------------------
The backend (which owns all secrets) sends the conversation, the ordered
candidate models, and the LLM API key via the ``X-LLM-API-Key`` header.
This service executes the LLM calls with automatic model fallback,
post-processes the reply, and returns the structured result the backend
needs: ``{status, reply, model, usage, attempts}``.
"""

from typing import List, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.agent import llm, stt
from app.agent.postprocess import fix_zero_amount, normalize_reply
from app.agent.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    ModelAttempt,
    TranscribeResponse,
)

router = APIRouter(prefix="/v1/agent", tags=["agent"])

SERVICE_NAME = "airplug-agent-api"
SERVICE_VERSION = "0.3.0"


@router.get("/info")
async def agent_info() -> dict:
    """Service metadata (handy for open-source consumers)."""
    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "description": (
            "Open-source AI agent orchestration: OpenAI-compatible LLM calls with "
            "automatic model fallback, reply post-processing, and offline "
            "speech-to-text (local Whisper models via faster-whisper — no API "
            "keys, no cloud). LLM API keys are supplied per-request by the "
            "calling backend via the X-LLM-API-Key header and are never stored "
            "or logged."
        ),
        "endpoints": {
            "chat": "POST /v1/agent/chat",
            "transcribe": "POST /v1/agent/transcribe",
            "info": "GET /v1/agent/info",
        },
    }


@router.post("/chat", response_model=AgentChatResponse)
async def agent_chat(
    request: AgentChatRequest,
    x_llm_api_key: str = Header(..., alias="X-LLM-API-Key"),
) -> AgentChatResponse:
    """Run one agent chat turn: LLM call (with model fallback) + reply post-processing."""
    api_key = x_llm_api_key.strip()
    if not api_key:
        raise HTTPException(status_code=422, detail="X-LLM-API-Key header is required.")

    messages = [message.model_dump() for message in request.messages]

    try:
        reply, model, usage, attempts = await llm.chat_with_fallback(
            api_key=api_key,
            models=request.models,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            timeout=request.timeout,
            llm_base_url=request.llm_base_url or llm.DEFAULT_LLM_BASE_URL,
        )
    except llm.LlmError as exc:
        return JSONResponse(
            status_code=502,
            content={
                "status": "error",
                "message": "LLM upstream failed for all candidate models.",
                "last_model": exc.last_model,
                "last_http_status": exc.last_status,
                "attempts": exc.attempts,
            },
        )

    if not reply:
        reply = "No response generated."

    reply = normalize_reply(reply)
    if request.known_amount is not None:
        reply = fix_zero_amount(reply, request.known_amount)

    typed_attempts: List[ModelAttempt] = [ModelAttempt(**attempt) for attempt in attempts]

    return AgentChatResponse(
        reply=reply,
        model=model,
        usage=usage,
        attempts=typed_attempts,
    )


MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB


@router.post("/transcribe", response_model=TranscribeResponse)
async def agent_transcribe(request: Request) -> TranscribeResponse:
    """Offline speech-to-text: audio in, text out (local Whisper, no API keys).

    Accepts either:
      - multipart/form-data with a ``file`` field (optional ``language`` field)
      - a raw ``audio/*`` (or application/octet-stream) body, with an optional
        ``language`` query parameter
    """
    content_type = (request.headers.get("content-type") or "").lower()
    audio_bytes: bytes = b""
    language: Optional[str] = None

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            audio_bytes = await upload.read()
        language_value = form.get("language")
        if isinstance(language_value, str):
            language = language_value.strip().lower() or None
    elif content_type.startswith("audio/") or "octet-stream" in content_type:
        audio_bytes = await request.body()
        language = (request.query_params.get("language") or "").strip().lower() or None

    if not audio_bytes:
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "message": (
                    "No audio received. Send multipart/form-data with a 'file' "
                    "field, or a raw audio/* body."
                ),
            },
        )

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return JSONResponse(
            status_code=413,
            content={"status": "error", "message": "Audio too large (max 25 MB)."},
        )

    try:
        result = await stt.transcribe_audio(audio_bytes, language=language)
    except stt.SttUnavailableError as exc:
        return JSONResponse(status_code=503, content={"status": "error", "message": str(exc)})
    except stt.SttError as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})

    return TranscribeResponse(**result)
