"""
FastAPI application exposing the Persian NLP Cleaning & Normalization Pipeline.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend import pipeline_service

app = FastAPI(
    title="Persian NLP Cleaning & Normalization API",
    description="REST API wrapping the 6-stage zero-dependency Persian NLP preprocessor.",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProcessRequest(BaseModel):
    text: str = Field(..., description="Raw Persian input text to preprocess.")
    task_mode: str = Field("general", description="general | sentiment | topic | ner")
    use_placeholders: bool = Field(True, description="Replace entities/numbers with <URL>, <NUM>, ...")
    anonymize_pii: bool = Field(True, description="Mask email addresses and Iranian phone numbers.")


class CompareRequest(BaseModel):
    text: str
    use_placeholders: bool = True
    anonymize_pii: bool = True


class TokenInspectRequest(BaseModel):
    token: str
    task_mode: str = "general"
    use_placeholders: bool = True
    anonymize_pii: bool = True


class ExportRequest(ProcessRequest):
    format: str = Field("json", description="json or csv")


class BatchItem(BaseModel):
    id: Optional[str] = None
    text: str


class BatchRequest(BaseModel):
    items: List[BatchItem]
    task_mode: str = "general"
    use_placeholders: bool = True
    anonymize_pii: bool = True


@app.get("/api/health")
def health() -> Dict[str, Any]:
    mod = pipeline_service.load_pipeline_module()
    return {
        "status": "ok",
        "valid_modes": list(mod.VALID_MODES),
    }


@app.get("/api/metadata")
def metadata() -> Dict[str, Any]:
    return pipeline_service.get_metadata()


@app.post("/api/process")
def process_endpoint(req: ProcessRequest) -> Dict[str, Any]:
    try:
        return pipeline_service.process_text(
            text=req.text,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/compare")
def compare_endpoint(req: CompareRequest) -> Dict[str, Any]:
    try:
        return pipeline_service.compare_modes(
            text=req.text,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/token")
def token_endpoint(req: TokenInspectRequest) -> Dict[str, Any]:
    try:
        return pipeline_service.inspect_token(
            token=req.token,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/export")
def export_endpoint(req: ExportRequest) -> Response:
    try:
        content, media_type, filename = pipeline_service.build_export_bytes(
            text=req.text,
            fmt=req.format,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/batch")
def batch_endpoint(req: BatchRequest) -> Dict[str, Any]:
    try:
        items = [
            {"id": item.id if item.id is not None else str(i), "text": item.text}
            for i, item in enumerate(req.items, 1)
        ]
        return pipeline_service.process_batch(
            items=items,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/batch/upload")
async def batch_upload_endpoint(
    file: UploadFile = File(...),
    task_mode: str = Form("general"),
    use_placeholders: bool = Form(True),
    anonymize_pii: bool = Form(True),
    text_column: Optional[str] = Form(None),
) -> Dict[str, Any]:
    max_bytes = 5 * 1024 * 1024  # 5 MB
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 5 MB limit.")
    try:
        items = pipeline_service.parse_uploaded_batch(
            filename=file.filename or "batch.txt",
            raw_bytes=raw_bytes,
            text_column=text_column or None,
        )
        return pipeline_service.process_batch(
            items=items,
            task_mode=task_mode,
            use_placeholders=use_placeholders,
            anonymize_pii=anonymize_pii,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, csv.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/batch/export")
def batch_export_endpoint(
    req: BatchRequest,
    format: str = "json",
) -> Response:
    fmt_clean = format.lower().lstrip(".")
    if fmt_clean not in ("json", "csv"):
        raise HTTPException(status_code=422, detail="format must be 'json' or 'csv'.")
    try:
        items = [
            {"id": item.id if item.id is not None else str(i), "text": item.text}
            for i, item in enumerate(req.items, 1)
        ]
        batch_result = pipeline_service.process_batch(
            items=items,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if fmt_clean == "json":
        body = json.dumps(batch_result, ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            content=body,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="nlp-batch-{req.task_mode}.json"'
            },
        )

    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "id",
            "raw_text",
            "normalized_text",
            "content_tokens",
            "lemmas",
            "raw_token_count",
            "final_token_count",
            "content_token_count",
            "is_idempotent",
        ],
    )
    writer.writeheader()
    for doc in batch_result["documents"]:
        writer.writerow(
            {
                "id": doc["id"],
                "raw_text": doc["raw_text"],
                "normalized_text": doc["normalized_text"],
                "content_tokens": " | ".join(doc["content_tokens"]),
                "lemmas": " | ".join(doc["lemmas"]),
                "raw_token_count": doc["stats"]["raw_token_count"],
                "final_token_count": doc["stats"]["final_token_count"],
                "content_token_count": doc["stats"]["content_token_count"],
                "is_idempotent": doc["stats"]["is_idempotent"],
            }
        )
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="nlp-batch-{req.task_mode}.csv"'
        },
    )
