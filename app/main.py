from fastapi import FastAPI

app = FastAPI(
    title="Airplug Agent API",
    description="AI agent service for Airplug Pay",
    version="0.1.0",
)


@app.get("/")
async def root():
    return {"service": "Airplug Agent API", "status": "running", "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok"}
