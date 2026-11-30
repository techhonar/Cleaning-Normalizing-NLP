"""
FastAPI REST API for the Persian NLP Cleaning & Normalization Pipeline.

How this works:
- FastAPI listens for HTTP requests from the browser (like GET /api/metadata or POST /api/process).
- Pydantic BaseModel classes automatically check that incoming JSON has the right field types.
- Every endpoint calls `pipeline_service`, catches invalid-input errors cleanly, and returns JSON or downloadable files.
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

# Create the FastAPI web app and put its automatic Swagger docs at /api/docs.
app = FastAPI(
    title="Persian NLP Cleaning & Normalization API",
    description="REST API wrapping the 6-stage zero-dependency Persian NLP preprocessor.",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

# Allow browser requests from other local ports during standalone dev (when not going through Nginx).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Schemas (define what JSON body each POST endpoint expects)
# ---------------------------------------------------------------------------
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
    # Inherits text, task_mode, use_placeholders, anonymize_pii from ProcessRequest!
    format: str = Field("json", description="json or csv")


class BatchItem(BaseModel):
    id: Optional[str] = None
    text: str


class BatchRequest(BaseModel):
    items: List[BatchItem]
    task_mode: str = "general"
    use_placeholders: bool = True
    anonymize_pii: bool = True


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Quick health check used by Docker and the UI's green status dot."""
    mod = pipeline_service.load_pipeline_module()
    return {
        "status": "ok",
        "valid_modes": list(mod.VALID_MODES),
    }


@app.get("/api/metadata")
def metadata() -> Dict[str, Any]:
    """Send task modes, preset texts, and dictionary sizes when the page first loads."""
    return pipeline_service.get_metadata()


@app.post("/api/process")
def process_endpoint(req: ProcessRequest) -> Dict[str, Any]:
    """Run all 6 NLP stages on a single input text."""
    try:
        return pipeline_service.process_text(
            text=req.text,
            task_mode=req.task_mode,
            use_placeholders=req.use_placeholders,
            anonymize_pii=req.anonymize_pii,
        )
    except ValueError as exc:
        # HTTP 422 means the request was readable JSON, but a value (like task_mode) was invalid.
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/compare")
def compare_endpoint(req: CompareRequest) -> Dict[str, Any]:
    """Run the same text across general, sentiment, topic, and ner modes at once."""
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
    """Analyze one single word/token (stem, lemma, ZWNJ parts, verb lookup)."""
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
    """Download the processed output as a .json or Excel-friendly .csv file."""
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

    # Content-Disposition: attachment tells the browser "save this as a file download".
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/batch")
def batch_endpoint(req: BatchRequest) -> Dict[str, Any]:
    """Process a JSON list of documents and return corpus-wide stats."""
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
    """Accept an uploaded .txt, .csv, or .jsonl file and process every row/line."""
    # Read up to 5 MB + 1 byte so we can reject oversized files with HTTP 413 (Payload Too Large).
    max_bytes = 5 * 1024 * 1024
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
    """Download the entire batch run as a .json or Excel-ready .csv summary."""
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
    # Encode with "utf-8-sig" (adds UTF-8 BOM) so Excel renders Persian letters cleanly.
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="nlp-batch-{req.task_mode}.csv"'
        },
    )
