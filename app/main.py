"""Airplug Agent API — open-source AI agent service.

Receives the conversation + candidate models from a calling backend, executes
OpenAI-compatible LLM calls with automatic model fallback, post-processes the
reply, and returns the structured result. LLM API keys are supplied
per-request via the X-LLM-API-Key header and are never stored or logged.
"""

from fastapi import FastAPI

from app.agent.router import router as agent_router

app = FastAPI(
    title="Airplug Agent API",
    version="0.2.0",
    description=(
        "Open-source AI agent orchestration service. Receives conversation + "
        "model candidates from a calling backend, executes OpenAI-compatible LLM "
        "calls with automatic model fallback, post-processes replies, and returns "
        "the structured result. LLM API keys are supplied per-request via the "
        "X-LLM-API-Key header and are never stored or logged."
    ),
)


@app.get("/")
async def root() -> dict:
    return {"service": "airplug-agent-api", "status": "running", "docs": "/docs"}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


app.include_router(agent_router)
