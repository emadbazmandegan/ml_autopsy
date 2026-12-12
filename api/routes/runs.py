"""In-process runs for local use. Only the reports and status persist on disk."""

import re
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from engine.audit import audit
from engine.ingest import Inputs, load_inputs
from engine.report import write_bundle
from engine.validate import ValidationError

router = APIRouter()
RUNS_DIR = Path("runs")
MAX_FILE_SIZE = 10 * 1024 * 1024


class RunStatus(BaseModel):
    run_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    message: str | None = None


def _read(file: UploadFile | None):
    if file is None:
        return None
    content = file.file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "File too large. Upload at most 10 MiB per file.")
    return content


def _save_status(folder: Path, status: str, message=None):
    record = RunStatus(run_id=folder.name, status=status, message=message)
    temp = folder / "status.tmp"
    temp.write_text(record.model_dump_json(), encoding="utf-8")
    temp.replace(folder / "status.json")
    return record


def _process(folder: Path, inputs: Inputs, threshold: float, min_support: int):
    _save_status(folder, "processing")
    try:
        write_bundle(audit(inputs, threshold, min_support), folder, run_id=folder.name)
    except Exception:
        # Do not include uploaded values or local paths in the HTTP response.
        _save_status(folder, "failed", "Analysis failed. Verify the input and retry locally.")
    else:
        _save_status(folder, "completed")


@router.post("/")
def create_run(
    background: BackgroundTasks,
    dataset: UploadFile,
    predictions: UploadFile,
    labels: UploadFile | None = None,
    challenger: UploadFile | None = None,
    threshold: float = Form(0.5, ge=0, le=1, allow_inf_nan=False),
    min_support: int = Form(10, ge=1),
) -> RunStatus:
    """Validate CSVs and schedule a single-model audit or a paired comparison."""
    try:
        inputs = load_inputs(_read(dataset), _read(predictions), _read(labels), _read(challenger))
    except ValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    folder = RUNS_DIR / uuid.uuid4().hex[:8]
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise HTTPException(503, "Run ID in use. Retry the upload.") from exc
    record = _save_status(folder, "pending")
    background.add_task(_process, folder, inputs, threshold, min_support)
    return record


@router.get("/{run_id}/status")
def get_run_status(run_id: str) -> RunStatus:
    """Check whether the report has been written."""
    path = RUNS_DIR / run_id / "status.json"
    if not re.fullmatch(r"[0-9a-f]{8}", run_id) or not path.is_file():
        raise HTTPException(404, "Run not found.")
    return RunStatus.model_validate_json(path.read_bytes())


@router.get("/{run_id}/report")
def get_report(run_id: str, format: Literal["json", "markdown"] = "json"):
    """Download a completed report in JSON or Markdown."""
    if get_run_status(run_id).status != "completed":
        raise HTTPException(409, "This run has no completed report.")
    filename, mime = (
        ("report.json", "application/json") if format == "json" else ("report.md", "text/markdown")
    )
    return FileResponse(RUNS_DIR / run_id / filename, media_type=mime, filename=filename)
