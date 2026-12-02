"""Pydantic schemas for the agent chat endpoint.

The calling backend owns all secrets. It sends the conversation, the ordered
list of candidate models, and (optionally) the OpenAI-compatible LLM base URL.
The LLM API key travels in the ``X-LLM-API-Key`` request header — never in the
body, never stored, never logged.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single conversation message (OpenAI chat format)."""

    role: Literal["system", "user", "assistant"]
    content: str


class AgentChatRequest(BaseModel):
    """Inbound request from the calling backend."""

    messages: List[ChatMessage] = Field(..., min_length=1)
    models: List[str] = Field(
        ...,
        min_length=1,
        description="Candidate models in fallback order (first is preferred).",
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        description=(
            "OpenAI-compatible base URL, e.g. https://api.groq.com/openai/v1. "
            "Defaults to Groq when omitted."
        ),
    )
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1200, gt=0)
    timeout: float = Field(default=35.0, gt=0, description="Upstream LLM timeout in seconds.")
    known_amount: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "Resolved transaction amount (if any) used to repair accidental "
            "₦0.00 glitches in the model reply."
        ),
    )


class ModelAttempt(BaseModel):
    """Diagnostics: one attempted model and its outcome."""

    model: str
    http_status: int
    ok: bool


class AgentChatResponse(BaseModel):
    """The structured result the calling backend needs."""

    status: Literal["success"] = "success"
    reply: str
    model: str
    usage: Dict[str, Any] = {}
    attempts: List[ModelAttempt] = []


class TranscribeResponse(BaseModel):
    """Result of offline speech-to-text (local Whisper models, no API keys)."""

    status: Literal["success"] = "success"
    text: str
    language: str
    duration: float
    model: str
