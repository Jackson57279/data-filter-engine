"""FastAPI application for submitting and monitoring filter jobs."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from data_filter_engine.core.engine import FilterEngine, JobResult
from data_filter_engine.core.filters import (
    MLFilterConfig,
    RuleFilterConfig,
    StatsFilterConfig,
)

logger = structlog.get_logger()
app = FastAPI(title="Data Filter Engine")

# In-memory job store (swap for Redis/etc in production)
_jobs: dict[str, JobResult] = {}


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    input: str
    output: str
    total_original: int
    total_retained: int
    total_dropped: int
    chunk_metrics: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class SubmitJobResponse(BaseModel):
    job_id: str
    status: str
    output_path: str


@app.post("/jobs", response_model=SubmitJobResponse)
async def submit_job(
    file: UploadFile = File(...),
    rules: str = Form("[]"),
    stats: str = Form("[]"),
    ml: str = Form("[]"),
    chunk_size: int = Form(100_000),
    max_workers: int | None = Form(None),
) -> SubmitJobResponse:
    import json

    rules_cfg = json.loads(rules)
    stats_cfg = json.loads(stats)
    ml_cfg = json.loads(ml)

    configs = []
    for r in rules_cfg:
        configs.append(RuleFilterConfig.model_validate(r))
    for s in stats_cfg:
        configs.append(StatsFilterConfig.model_validate(s))
    for m in ml_cfg:
        configs.append(MLFilterConfig.model_validate(m))

    if not configs:
        raise HTTPException(status_code=400, detail="No filters provided")

    # Save uploaded file to temp
    suffix = Path(file.filename or "data.csv").suffix
    tmp_input = Path(tempfile.gettempdir()) / f"upload_{uuid.uuid4().hex}{suffix}"
    tmp_output = Path(tempfile.gettempdir()) / f"filtered_{uuid.uuid4().hex}.parquet"

    with tmp_input.open("wb") as f:
        f.write(await file.read())

    engine = FilterEngine(
        filter_configs=configs,
        max_workers=max_workers,
        chunk_size=chunk_size,
    )

    try:
        result = engine.run(tmp_input, tmp_output)
    except Exception as exc:
        logger.error("job_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _jobs[result.job_id] = result
    return SubmitJobResponse(
        job_id=result.job_id,
        status=result.status,
        output_path=str(result.output_path),
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str) -> JobStatusResponse:
    result = _jobs.get(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=result.job_id,
        status=result.status,
        input=str(result.input_path),
        output=str(result.output_path),
        total_original=result.total_original,
        total_retained=result.total_retained,
        total_dropped=result.total_dropped,
        chunk_metrics=result.chunk_metrics,
        error=result.error,
    )


@app.get("/jobs/{job_id}/download")
async def download_job(job_id: str) -> FileResponse:
    result = _jobs.get(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Job not found")
    if not Path(result.output_path).exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(
        path=result.output_path,
        filename=f"filtered_{job_id}.parquet",
        media_type="application/octet-stream",
    )


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({"status": "ok", "jobs_in_memory": len(_jobs)})


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
