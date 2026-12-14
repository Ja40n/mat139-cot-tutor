from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from mat139_tutor.analytics import (
    compute_experiment_metrics,
    export_experiment_csv,
    export_experiment_markdown,
)
from mat139_tutor.byo_chat import (
    build_byo_profile_prompt,
    build_byo_teaching_prompt,
    import_byo_profile_json,
    import_byo_teaching_json,
)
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
    AlignmentRating,
    AuditDecision,
    CuedRecallQA,
    MicroProbeQA,
    ProofProblem,
    RawTrace,
    ReadinessAttempt,
    StudentConfig,
    StudentProfile,
    TraceEvent,
    VariantSubmission,
)
from mat139_tutor.storage import BundleValidationError, StudentStorage
from mat139_tutor.teaching_service import (
    build_patchbook,
    build_teaching_item,
    evaluate_cloze_and_hint,
    evaluate_variant_submission,
    render_teaching_view,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = DEFAULT_ROOT / "data"
DEFAULT_BANK_PATH = DEFAULT_DATA_DIR / "mat139_series_bank.json"
DEFAULT_PRIMER_PATH = DEFAULT_DATA_DIR / "mat139_primer.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_ZIP_BYTES = 20 * 1024 * 1024  # 20 MB


class ReadinessCheckRequest(BaseModel):
    answers: dict[str, int] = Field(default_factory=dict)


class StudentConfigRequest(BaseModel):
    experiment_group: Literal["treatment", "control"]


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


class VariantSubmitRequest(BaseModel):
    mode: Literal["treatment", "control"] = "treatment"
    student_proof: str
    used_patch_hint: bool = False
    time_spent_sec: int | None = Field(default=None, ge=0)


class RatingSubmitRequest(BaseModel):
    mode: Literal["treatment", "control"] = "treatment"
    feels_like_my_thinking: int = Field(ge=1, le=5)
    clarity_score: int = Field(ge=1, le=5)
    comment: str = ""


class ByoImportProfileRequest(BaseModel):
    raw_json: str


class ByoTeachingPromptRequest(BaseModel):
    problem_id: str


class ByoImportTeachingRequest(BaseModel):
    problem_id: str
    raw_json: str


def create_app(
    data_dir: Path | None = None,
    bank_path: Path | None = None,
    llm: LLMClient | None = None,
    primer_path: Path | None = None,
) -> FastAPI:
    load_dotenv(DEFAULT_ROOT / ".env")
    resolved_data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    resolved_bank_path = Path(bank_path) if bank_path is not None else DEFAULT_BANK_PATH
    resolved_primer_path = Path(primer_path) if primer_path is not None else DEFAULT_PRIMER_PATH

    store = StudentStorage(resolved_data_dir)
    bank = [
        ProofProblem.model_validate(item)
        for item in json.loads(resolved_bank_path.read_text(encoding="utf-8"))
    ]
    primer_raw = json.loads(resolved_primer_path.read_text(encoding="utf-8"))
    bank_by_id = {p.problem_id: p for p in bank}
    variant_by_core = {
        p.paired_core_id: p for p in bank if p.role == "variant" and p.paired_core_id
    }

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
            "core_count": sum(1 for p in bank if p.role == "core"),
            "unit": "UTM MAT139H5 Infinite Series Convergence & Divergence Proofs",
        }

    @app.get("/api/problems")
    def list_problems() -> list[dict]:
        return [p.model_dump() for p in bank]

    @app.get("/api/primer")
    def get_primer() -> dict:
        """Return zero-background primer & open-book tool cards without leaking quiz answers."""
        sanitized_quiz = [
            {
                "question_id": q["question_id"],
                "prompt_latex": q["prompt_latex"],
                "options": q["options"],
            }
            for q in primer_raw.get("readiness_quiz", [])
        ]
        return {
            "title": primer_raw.get("title", ""),
            "subtitle": primer_raw.get("subtitle", ""),
            "definitions": primer_raw.get("definitions", []),
            "benchmarks": primer_raw.get("benchmarks", []),
            "tool_cards": primer_raw.get("tool_cards", []),
            "readiness_quiz": sanitized_quiz,
        }

    # --- Student Config (Experiment Group Assignment) ---
    @app.get("/api/students/{student_id}/config")
    def get_student_config(student_id: str) -> dict:
        try:
            saved = store.load_student_config(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if saved is not None:
            return saved.model_dump()
        return {"student_id": student_id, "experiment_group": "treatment", "is_default": True}

    @app.post("/api/students/{student_id}/config")
    def set_student_config(student_id: str, req: StudentConfigRequest) -> dict:
        cfg = StudentConfig(student_id=student_id, experiment_group=req.experiment_group)
        try:
            store.save_student_config(student_id, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return cfg.model_dump()

    # --- Readiness Quiz ---
    @app.get("/api/students/{student_id}/readiness")
    def get_readiness(student_id: str) -> dict | None:
        try:
            saved = store.load_readiness_attempt(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved.model_dump() if saved is not None else None

    @app.post("/api/students/{student_id}/readiness-check")
    def check_readiness(student_id: str, req: ReadinessCheckRequest) -> dict:
        quiz = primer_raw.get("readiness_quiz", [])
        # Strict validation: every quiz question must be answered with an in-range integer index
        for q in quiz:
            qid = q["question_id"]
            if qid not in req.answers:
                raise HTTPException(status_code=422, detail=f"请完成所有热身题（缺少 {qid}）")
            chosen = req.answers[qid]
            if not isinstance(chosen, int) or isinstance(chosen, bool) or not (0 <= chosen < len(q["options"])):
                raise HTTPException(status_code=422, detail=f"题目 {qid} 的选项索引越界：{chosen}")

        score = 0
        blindspots: list[str] = []
        feedback: list[dict] = []
        for q in quiz:
            qid = q["question_id"]
            chosen = req.answers[qid]
            is_right = chosen == q["correct_index"]
            if is_right:
                score += 1
            else:
                tag = str(q.get("blindspot_tag", "")).strip()
                if tag and tag not in blindspots:
                    blindspots.append(tag)
            feedback.append(
                {
                    "question_id": qid,
                    "is_correct": is_right,
                    "explanation": q["explanation"],
                    "correct_option": q["options"][q["correct_index"]],
                }
            )
        attempt = ReadinessAttempt(
            student_id=student_id,
            answers=req.answers,
            score=score,
            total=len(quiz),
            detected_blindspots=blindspots,
        )
        try:
            store.save_readiness_attempt(student_id, attempt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            **attempt.model_dump(),
            "ready_for_capture": score >= max(1, len(quiz) - 1),
            "per_question_feedback": feedback,
        }

    @app.post("/api/ocr-scratchpad")
    def ocr_scratchpad(req: OCRScratchpadRequest) -> dict:
        problem = bank_by_id.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        try:
            return transcribe_scratchpad_image(problem, req.image_data_url, active_llm)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"上游视觉识图服务暂时不可用，请稍后重试或检查 .env 配置：{exc}",
            ) from exc

    @app.get("/api/students/{student_id}/traces/summary")
    def get_trace_summary(student_id: str) -> dict:
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        completed_ids = sorted({t.problem_id for t in traces})
        return {
            "student_id": student_id,
            "trace_count": len(traces),
            "completed_problem_ids": completed_ids,
        }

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
            readiness = store.load_readiness_attempt(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Graceful degradation: never lose student drafts if upstream LLM is down
        try:
            profile = distill_student_profile(student_id, traces, active_llm, readiness=readiness)
        except Exception:  # noqa: BLE001
            profile = store.load_profile(student_id) or StudentProfile(
                student_id=student_id,
                common_blindspots=list(readiness.detected_blindspots) if readiness else [],
                summary="(上游模型暂不可用，已导出原始采集数据与热身盲区基线)",
                sample_count=len(traces),
            )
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
            readiness = store.load_readiness_attempt(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            profile = distill_student_profile(student_id, traces, active_llm, readiness=readiness)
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
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"生成教学包失败（上游模型服务异常或不可用）：{exc}",
            ) from exc
        return {"imported_count": len(items), "student_id": student_id}

    @app.post("/api/students/{student_id}/import-teaching-bundle")
    async def import_teaching_bundle(student_id: str, file: UploadFile = File(...)) -> dict:
        content = await file.read(MAX_UPLOAD_ZIP_BYTES + 1)
        if len(content) > MAX_UPLOAD_ZIP_BYTES:
            raise HTTPException(status_code=413, detail="上传的 ZIP 超过 20 MB 限制")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_zip = Path(tmp) / "uploaded.zip"
            tmp_zip.write_bytes(content)
            try:
                items = store.import_teaching_bundle(student_id, tmp_zip)
            except (BundleValidationError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"imported_count": len(items), "student_id": student_id}

    # --- BYO-Chat Zero-API Bridge Endpoints ---
    @app.post("/api/students/{student_id}/byo/profile-prompt")
    def byo_profile_prompt(student_id: str) -> dict:
        try:
            traces = store.list_traces(student_id)
            readiness = store.load_readiness_attempt(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "prompt": build_byo_profile_prompt(student_id, traces, readiness=readiness),
            "trace_count": len(traces),
        }

    @app.post("/api/students/{student_id}/byo/import-profile")
    def byo_import_profile(student_id: str, req: ByoImportProfileRequest) -> dict:
        try:
            traces = store.list_traces(student_id)
            profile = import_byo_profile_json(student_id, req.raw_json, sample_count=len(traces))
            store.save_profile(student_id, profile)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"画像 JSON 解析失败: {exc}") from exc
        return profile.model_dump()

    @app.post("/api/students/{student_id}/byo/teaching-prompt")
    def byo_teaching_prompt(student_id: str, req: ByoTeachingPromptRequest) -> dict:
        problem = bank_by_id.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        variant = variant_by_core.get(problem.problem_id, problem)
        try:
            traces = store.list_traces(student_id)
            profile = store.load_profile(student_id) or StudentProfile(
                student_id=student_id, sample_count=len(traces)
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        matching_trace = next((t for t in reversed(traces) if t.problem_id == problem.problem_id), None)
        draft = (
            "\n".join(
                p
                for p in [
                    matching_trace.draft_text.strip(),
                    (matching_trace.ocr_transcription or "").strip(),
                ]
                if p
            )
            if matching_trace
            else ""
        )
        return {"prompt": build_byo_teaching_prompt(problem, variant, draft, profile)}

    @app.post("/api/students/{student_id}/byo/import-teaching")
    def byo_import_teaching(student_id: str, req: ByoImportTeachingRequest) -> dict:
        problem = bank_by_id.get(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        variant = variant_by_core.get(problem.problem_id, problem)
        try:
            traces = store.list_traces(student_id)
            matching_trace = next(
                (t for t in reversed(traces) if t.problem_id == problem.problem_id), None
            )
            draft = (
                "\n".join(
                    p
                    for p in [
                        matching_trace.draft_text.strip(),
                        (matching_trace.ocr_transcription or "").strip(),
                    ]
                    if p
                )
                if matching_trace
                else ""
            )
            item = import_byo_teaching_json(req.raw_json, problem, variant, draft)
            store.upsert_teaching_item(student_id, item)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"教学 JSON 解析失败: {exc}") from exc
        return {"saved": True, "item_id": item.item_id}

    # --- Audit Endpoints ---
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
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not any(i.item_id == item_id for i in items):
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")

        decision = AuditDecision(
            item_id=item_id,
            status=req.status,
            reviewer_note=req.reviewer_note,
        )
        store.save_audit_decision(student_id, item_id, decision)
        return decision.model_dump()

    # --- Teaching, Variant Transfer, Rating & Patchbook Endpoints ---
    @app.get("/api/students/{student_id}/teaching-items")
    def list_teaching_item_summaries(student_id: str) -> list[dict]:
        """Lightweight summary list for Tab 3 (includes audit_status, zero diff/patch leak)."""
        try:
            items = store.list_teaching_items(student_id)
            decisions = store.get_audit_decisions(student_id)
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
                "audit_status": decisions[item.item_id].status if item.item_id in decisions else "pending",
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
            decisions = store.get_audit_decisions(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")

        audit_status = decisions[item_id].status if item_id in decisions else "pending"
        if audit_status == "rejected_fallacy":
            raise HTTPException(
                status_code=403,
                detail="该题项已被主导者抽检标记为存在伪证，已拦截不向学生展示。请重新生成或通过 BYO-Chat 修正后再审。",
            )

        payload = render_teaching_view(item, mode=mode)
        payload["audit_status"] = audit_status
        if item.problem_id in bank_by_id:
            prob = bank_by_id[item.problem_id]
            payload["problem"] = {
                "problem_id": prob.problem_id,
                "title": prob.title,
                "latex_statement": prob.latex_statement,
            }
        if item.variant_problem_id in bank_by_id:
            var_prob = bank_by_id[item.variant_problem_id]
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
        try:
            return evaluate_cloze_and_hint(item, req.student_fill, active_llm)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"上游判分服务暂时不可用，请稍后重试：{exc}",
            ) from exc

    @app.post("/api/students/{student_id}/teaching/{item_id}/variant-submit")
    def submit_variant_proof(student_id: str, item_id: str, req: VariantSubmitRequest) -> dict:
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")
        var_prob = bank_by_id.get(item.variant_problem_id) or bank_by_id.get(item.problem_id)
        if var_prob is None:
            raise HTTPException(status_code=404, detail="Variant problem not found")

        try:
            result = evaluate_variant_submission(
                var_prob, item, req.student_proof, mode=req.mode, llm=active_llm
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"变体证明判题服务暂不可用，请稍后重试：{exc}",
            ) from exc

        sub_id = f"sub_{uuid.uuid4().hex[:16]}"
        submission = VariantSubmission(
            submission_id=sub_id,
            student_id=student_id,
            item_id=item_id,
            variant_problem_id=var_prob.problem_id,
            mode=req.mode,
            student_proof=req.student_proof,
            is_rigorous=bool(result["is_rigorous"]),
            first_error_step=result.get("first_error_step"),
            feedback=str(result.get("feedback", "")),
            used_patch_hint=req.used_patch_hint,
            time_spent_sec=req.time_spent_sec,
        )
        store.save_variant_submission(student_id, submission)
        return {**result, "submission_id": sub_id}

    @app.post("/api/students/{student_id}/teaching/{item_id}/rate")
    def submit_rating(student_id: str, item_id: str, req: RatingSubmitRequest) -> dict:
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not any(i.item_id == item_id for i in items):
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")

        rating = AlignmentRating(
            student_id=student_id,
            item_id=item_id,
            mode=req.mode,
            feels_like_my_thinking=req.feels_like_my_thinking,
            clarity_score=req.clarity_score,
            comment=req.comment,
        )
        store.save_alignment_rating(student_id, rating)
        return rating.model_dump()

    @app.get("/api/students/{student_id}/patchbook")
    def get_patchbook(student_id: str) -> list[dict]:
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return build_patchbook(items)

    # --- Experiment Analytics & Export Endpoints ---
    @app.get("/api/analytics/metrics")
    def get_analytics_metrics() -> dict:
        return compute_experiment_metrics(store)

    @app.get("/api/analytics/export.csv")
    def download_analytics_csv() -> Response:
        csv_text = export_experiment_csv(store)
        return Response(
            content=csv_text.encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mat139_experiment_data.csv"'},
        )

    @app.get("/api/analytics/export.md", response_class=PlainTextResponse)
    def download_analytics_md() -> Response:
        md_text = export_experiment_markdown(store)
        return Response(
            content=md_text.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mat139_experiment_report.md"'},
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("mat139_tutor.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
