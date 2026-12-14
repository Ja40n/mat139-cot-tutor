from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from mat139_tutor.capture_service import (
    distill_student_profile,
    extract_hotspots,
    generate_cued_recall_questions,
    generate_micro_probes,
    transcribe_scratchpad_image,
)
from mat139_tutor.colab_pipeline import run_colab_pipeline_dry_run
from mat139_tutor.llm_client import LLMClient, OfflineMockLLMClient, OpenAICompatLLMClient
from mat139_tutor.schemas import (
    AuditDecision,
    CuedRecallQA,
    MicroProbeQA,
    ProofProblem,
    RawTrace,
    TraceEvent,
)
from mat139_tutor.storage import BundleValidationError, StudentStorage
from mat139_tutor.teaching_service import (
    build_teaching_item,
    evaluate_cloze_and_hint,
    render_teaching_view,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = DEFAULT_ROOT / "data"
DEFAULT_BANK_PATH = DEFAULT_DATA_DIR / "mat139_series_bank.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class OCRScratchpadRequest(BaseModel):
    problem_id: str
    image_data_url: str


class SubmitTraceRequest(BaseModel):
    trace_id: str
    problem_id: str
    draft_text: str = ""
    scratchpad_image_b64: str | None = None
    ocr_transcription: str | None = None
    crossed_out_notes: list[str] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)


class FollowupsRequest(BaseModel):
    cued_recall: list[CuedRecallQA] = Field(default_factory=list)
    micro_probes: list[MicroProbeQA] = Field(default_factory=list)


class AuditMarkRequest(BaseModel):
    status: Literal["pending", "approved", "rejected_fallacy", "rejected_off_style"]
    reviewer_note: str = ""


class ClozeSubmitRequest(BaseModel):
    student_fill: str


def create_app(
    data_dir: Path | None = None,
    bank_path: Path | None = None,
    llm: LLMClient | None = None,
) -> FastAPI:
    load_dotenv(DEFAULT_ROOT / ".env")
    resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    resolved_bank_path = Path(bank_path) if bank_path is not None else DEFAULT_BANK_PATH

    store = StudentStorage(resolved_data_dir)
    bank = [
        ProofProblem.model_validate(item)
        for item in json.loads(resolved_bank_path.read_text(encoding="utf-8"))
    ]
    bank_by_id = {p.problem_id: p for p in bank}

    if llm is not None:
        active_llm: LLMClient = llm
        api_mode = "custom"
    else:
        env_client = OpenAICompatLLMClient.from_env()
        if env_client is not None:
            active_llm = env_client
            api_mode = "live"
        else:
            active_llm = OfflineMockLLMClient()
            api_mode = "offline_mock"

    app = FastAPI(title="UTM MAT139H5 个性化思维蒸馏实验平台")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict:
        return {
            "api_mode": api_mode,
            "problem_count": len(bank),
            "unit": "UTM MAT139H5 Infinite Series Convergence & Divergence Proofs",
        }

    @app.get("/api/problems")
    def list_problems() -> list[dict]:
        return [p.model_dump() for p in bank]

    @app.post("/api/ocr-scratchpad")
    def ocr_scratchpad(req: OCRScratchpadRequest) -> dict:
        problem = bank_by_id.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        return transcribe_scratchpad_image(problem, req.image_data_url, active_llm)

    @app.post("/api/students/{student_id}/traces")
    def submit_trace(student_id: str, req: SubmitTraceRequest) -> dict:
        problem = bank_by_id.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")

        trace = RawTrace(
            trace_id=req.trace_id,
            student_id=student_id,
            problem_id=req.problem_id,
            draft_text=req.draft_text,
            scratchpad_image_b64=req.scratchpad_image_b64,
            ocr_transcription=req.ocr_transcription,
            crossed_out_notes=req.crossed_out_notes,
            events=req.events,
        )
        try:
            store.save_trace(student_id, trace)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        combined_draft = "\n".join(
            part for part in [req.draft_text.strip(), (req.ocr_transcription or "").strip()] if part
        )
        hotspots = extract_hotspots(req.events)
        recall_qs = generate_cued_recall_questions(
            problem, combined_draft, req.events, active_llm, req.crossed_out_notes
        )
        micro_probes = generate_micro_probes(problem, combined_draft, active_llm)
        return {
            "trace_id": trace.trace_id,
            "hotspots": hotspots,
            "cued_recall_questions": recall_qs,
            "micro_probes": micro_probes,
        }

    @app.post("/api/students/{student_id}/traces/{trace_id}/followups")
    def save_followups(student_id: str, trace_id: str, req: FollowupsRequest) -> dict:
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        target = next((t for t in traces if t.trace_id == trace_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")

        target.cued_recall = req.cued_recall
        target.micro_probes = req.micro_probes
        store.save_trace(student_id, target)
        return {"saved": True, "trace_id": trace_id}

    @app.post("/api/students/{student_id}/export-bundle")
    def export_bundle(student_id: str) -> Response:
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        profile = distill_student_profile(student_id, traces, active_llm)
        store.save_profile(student_id, profile)

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / f"{student_id}_student_bundle.zip"
            store.export_student_bundle(student_id, out_zip)
            zip_bytes = out_zip.read_bytes()

        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{student_id}_student_bundle.zip"'
            },
        )

    @app.post("/api/students/{student_id}/dry-run-generate")
    def dry_run_generate(student_id: str, max_problems: int = Query(default=4, ge=1, le=12)) -> dict:
        """Local zero-GPU demo shortcut: simulates Colab pipeline and auto-imports teaching bundle."""
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        profile = distill_student_profile(student_id, traces, active_llm)
        store.save_profile(student_id, profile)

        with tempfile.TemporaryDirectory() as tmp:
            s_zip = Path(tmp) / "student_bundle.zip"
            t_zip = Path(tmp) / "teaching_bundle.zip"
            store.export_student_bundle(student_id, s_zip)
            run_colab_pipeline_dry_run(
                student_bundle_zip=s_zip,
                bank_path=resolved_bank_path,
                out_teaching_zip=t_zip,
                llm=active_llm,
                max_problems=max_problems,
                teaching_item_builder=build_teaching_item,
            )
            items = store.import_teaching_bundle(student_id, t_zip)
        return {"imported_count": len(items), "student_id": student_id}

    @app.post("/api/students/{student_id}/import-teaching-bundle")
    async def import_teaching_bundle(student_id: str, file: UploadFile = File(...)) -> dict:
        content = await file.read()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_zip = Path(tmp) / "uploaded.zip"
            tmp_zip.write_bytes(content)
            try:
                items = store.import_teaching_bundle(student_id, tmp_zip)
            except (BundleValidationError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"imported_count": len(items), "student_id": student_id}

    @app.get("/api/students/{student_id}/audit")
    def list_audit_items(student_id: str) -> list[dict]:
        try:
            items = store.list_teaching_items(student_id)
            decisions = store.get_audit_decisions(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return [
            {
                "item": item.model_dump(),
                "problem": bank_by_id[item.problem_id].model_dump()
                if item.problem_id in bank_by_id
                else None,
                "decision": decisions.get(
                    item.item_id, AuditDecision(item_id=item.item_id)
                ).model_dump(),
            }
            for item in items
        ]

    @app.post("/api/students/{student_id}/audit/{item_id}")
    def mark_audit(student_id: str, item_id: str, req: AuditMarkRequest) -> dict:
        decision = AuditDecision(
            item_id=item_id,
            status=req.status,
            reviewer_note=req.reviewer_note,
        )
        try:
            store.save_audit_decision(student_id, item_id, decision)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return decision.model_dump()

    @app.get("/api/students/{student_id}/teaching-items")
    def list_teaching_item_summaries(student_id: str) -> list[dict]:
        """Lightweight summary list for Tab 3 so control mode never fetches audit/diff payloads."""
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return [
            {
                "item_id": item.item_id,
                "problem_id": item.problem_id,
                "variant_problem_id": item.variant_problem_id,
                "problem_title": bank_by_id[item.problem_id].title
                if item.problem_id in bank_by_id
                else item.problem_id,
            }
            for item in items
        ]

    @app.get("/api/students/{student_id}/teaching/{item_id}")
    def get_teaching_view(
        student_id: str,
        item_id: str,
        mode: Literal["treatment", "control"] = Query(default="treatment"),
    ) -> dict:
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")

        payload = render_teaching_view(item, mode=mode)
        if item.problem_id in bank_by_id:
            prob = bank_by_id[item.problem_id]
            payload["problem"] = {
                "problem_id": prob.problem_id,
                "title": prob.title,
                "latex_statement": prob.latex_statement,
            }
        if item.variant_problem_id in bank_by_id:
            var_prob = bank_by_id[item.variant_problem_id]
            # Strip reference_proof / valid_strategies / answer_type so transfer test is never spoiled
            payload["variant_problem"] = {
                "problem_id": var_prob.problem_id,
                "title": var_prob.title,
                "latex_statement": var_prob.latex_statement,
            }
        return payload

    @app.post("/api/students/{student_id}/teaching/{item_id}/cloze")
    def submit_cloze(student_id: str, item_id: str, req: ClozeSubmitRequest) -> dict:
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")
        return evaluate_cloze_and_hint(item, req.student_fill, active_llm)

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("mat139_tutor.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
