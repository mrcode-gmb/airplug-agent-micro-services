"""Offline speech-to-text (STT) using faster-whisper (local Whisper models).

No API keys, no cloud calls: Whisper models run locally via CTranslate2.
A model downloads once from Hugging Face on first use and is then cached;
point STT_MODEL at a local model directory for fully air-gapped deployments.

faster-whisper is an OPTIONAL dependency: the service boots fine without it
and the transcribe endpoint returns HTTP 503 with install instructions until
the package is present.

Configuration (environment variables):
    STT_MODEL         Model size ("tiny", "base", "small", "medium", "large-v3")
                      or a path to a local model directory. Default: "small".
    STT_DEVICE        "auto", "cpu", or "cuda". Default: "auto".
    STT_COMPUTE_TYPE  CTranslate2 compute type, e.g. "int8" (CPU) or
                      "float16" (GPU). Default: "int8".
"""

import asyncio
import io
import os
import threading
from typing import Any, Dict, Optional

DEFAULT_MODEL = "small"
DEFAULT_DEVICE = "auto"
DEFAULT_COMPUTE_TYPE = "int8"


class SttError(Exception):
    """Base error for the offline STT engine."""


class SttUnavailableError(SttError):
    """faster-whisper is not installed."""


class SttModelError(SttError):
    """The Whisper model could not be loaded."""


class SttInferenceError(SttError):
    """Transcription failed."""


_model: Any = None
_model_lock = threading.Lock()


def _load_model() -> Any:
    """Load the Whisper model once (singleton). Raises SttError subclasses."""
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        try:
            from faster_whisper import WhisperModel  # lazy: optional dependency
        except ImportError as exc:
            raise SttUnavailableError(
                "STT engine unavailable: the 'faster-whisper' package is not "
                "installed on the agent service. Install it with: "
                "pip install faster-whisper"
            ) from exc

        model_name = os.environ.get("STT_MODEL", DEFAULT_MODEL)
        device = os.environ.get("STT_DEVICE", DEFAULT_DEVICE)
        compute_type = os.environ.get("STT_COMPUTE_TYPE", DEFAULT_COMPUTE_TYPE)

        try:
            _model = WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception as exc:
            raise SttModelError(
                f"Could not load Whisper model '{model_name}' "
                f"(device={device}, compute_type={compute_type}): {exc}"
            ) from exc

    return _model


async def transcribe_audio(audio: bytes, language: Optional[str] = None) -> Dict[str, Any]:
    """Transcribe audio bytes to text with the local Whisper model.

    Inference runs in a worker thread so the event loop is never blocked.

    Returns ``{"text": str, "language": str, "duration": float, "model": str}``.
    Raises SttUnavailableError / SttModelError / SttInferenceError.
    """
    model = await asyncio.to_thread(_load_model)

    def _run() -> Dict[str, Any]:
        try:
            segments, info = model.transcribe(
                io.BytesIO(audio),
                language=language or None,
                task="transcribe",
            )
            text = " ".join(segment.text for segment in segments).strip()
        except Exception as exc:
            raise SttInferenceError(f"Transcription failed: {exc}") from exc

        return {
            "text": text,
            "language": str(getattr(info, "language", "") or ""),
            "duration": float(getattr(info, "duration", 0.0) or 0.0),
            "model": os.environ.get("STT_MODEL", DEFAULT_MODEL),
        }

    return await asyncio.to_thread(_run)
