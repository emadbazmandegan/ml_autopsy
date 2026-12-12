"""Local HTTP interface to the audit engine."""

from fastapi import FastAPI

from api.routes import runs
from engine import __version__

app = FastAPI(
    title="Model Autopsy",
    description="Audit one or two binary classifiers on aligned CSV rows.",
    version=__version__,
)
app.include_router(runs.router, prefix="/runs", tags=["runs"])


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "model-autopsy"}
