from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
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
from mat139_tutor.i18n import (
    SUPPORTED_LANGS,
    get_default_lang,
    get_meta_skill_categories,
    normalize_lang,
)
from mat139_tutor.llm_client import LLMClient, OfflineMockLLMClient, OpenAICompatLLMClient
from mat139_tutor.problem_intake import (
    InvalidProblemInputError,
    build_byo_intake_prompt,
    generate_similar_problem,
    import_byo_intake_json,
    ocr_problem_statement,
    synthesize_custom_problem,
)
from mat139_tutor.schemas import (
    META_SKILL_CATEGORIES,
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
from mat139_tutor.unit_registry import (
    BUILTIN_SERIES_UNIT_ID,
    CUSTOM_INTAKE_UNIT_ID,
    UnitRegistry,
    UnitValidationError,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = DEFAULT_ROOT / "data"
DEFAULT_BANK_PATH = DEFAULT_DATA_DIR / "mat139_series_bank.json"
DEFAULT_PRIMER_PATH = DEFAULT_DATA_DIR / "mat139_primer.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_ZIP_BYTES = 20 * 1024 * 1024  # 20 MB
_UNIT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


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


class OCRStatementRequest(BaseModel):
    image_data_url: str


class ProblemIntakeRequest(BaseModel):
    latex_statement: str
    reference_proof: str | None = None
    domain_hint: str = ""
    title_hint: str = ""
    created_by_student_id: str | None = None


class ByoIntakePromptRequest(BaseModel):
    latex_statement: str
    reference_proof: str | None = None
    domain_hint: str = ""


class ByoIntakeImportRequest(BaseModel):
    latex_statement: str
    raw_json: str
    reference_proof: str | None = None
    created_by_student_id: str | None = None


class VerifyReferenceRequest(BaseModel):
    reference_proof: str | None = None
    mandatory_checks: list[str] | None = None
    reference_status: Literal[
        "ai_verified_by_human", "user_provided", "curated"
    ] = "ai_verified_by_human"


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
    registry = UnitRegistry(
        resolved_data_dir,
        default_bank_path=resolved_bank_path,
        default_primer_path=resolved_primer_path,
        builtin_units_dir=DEFAULT_DATA_DIR / "units",
    )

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

    def _resolve_lang(
        lang_param: str | None,
        header_lang: str | None,
        *,
        fallback: str = "zh",
    ) -> str:
        raw = (lang_param or "").strip() or (header_lang or "").strip()
        if raw:
            return normalize_lang(raw, default="en" if fallback == "en" else "zh")
        return fallback

    def _normalize_unit_filter(unit_id: str | None) -> str | None:
        if isinstance(unit_id, str):
            cleaned = unit_id.strip()
            if cleaned and cleaned != "all":
                return cleaned
        return None

    def _validate_existing_unit(unit_id: str) -> str:
        cleaned = (unit_id or "").strip()
        if not _UNIT_ID_RE.fullmatch(cleaned):
            raise HTTPException(status_code=400, detail=f"Invalid unit_id: {unit_id!r}")
        if registry.get_unit_meta(cleaned) is None:
            raise HTTPException(status_code=404, detail=f"Unknown unit_id: {cleaned}")
        return cleaned

    def _sanitize_primer(primer_raw: dict, unit_id: str) -> dict:
        sanitized_quiz = [
            {
                "question_id": q["question_id"],
                "prompt_latex": q["prompt_latex"],
                "options": q["options"],
            }
            for q in primer_raw.get("readiness_quiz", [])
        ]
        return {
            "unit_id": primer_raw.get("unit_id") or unit_id,
            "title": primer_raw.get("title", ""),
            "subtitle": primer_raw.get("subtitle", ""),
            "definitions": primer_raw.get("definitions", []),
            "benchmarks": primer_raw.get("benchmarks", []),
            "tool_cards": primer_raw.get("tool_cards", []),
            "readiness_quiz": sanitized_quiz,
        }

    def _resolve_problem_unit(problem_id: str, fallback_unit: str = "") -> str:
        prob = registry.get_problem(problem_id)
        if prob is not None and prob.unit_id:
            return prob.unit_id
        return fallback_unit or BUILTIN_SERIES_UNIT_ID

    def _problem_meta_map() -> dict[str, ProofProblem]:
        return {p.problem_id: p for p in registry.list_problems("all")}

    def _problem_unit_map() -> dict[str, str]:
        return {p.problem_id: p.unit_id for p in registry.list_problems("all")}

    def _collect_problems_with_variants(problem_ids: list[str]) -> list[ProofProblem]:
        collected: list[ProofProblem] = []
        seen: set[str] = set()

        def _add(prob: ProofProblem | None) -> None:
            if prob is not None and prob.problem_id not in seen:
                seen.add(prob.problem_id)
                collected.append(prob)

        for pid in problem_ids:
            prob = registry.get_problem(pid)
            if prob is None:
                continue
            _add(prob)
            if prob.role == "core":
                _add(registry.get_variant_for_core(prob.problem_id))
            elif prob.role == "variant" and prob.paired_core_id:
                _add(registry.get_problem(prob.paired_core_id))
        return collected

    app = FastAPI(title="UTM MAT137H5 / MAT139H5 Proof Studio")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    _ALLOWED_ASSETS = {
        "nailong-study.png": ("image/png", DEFAULT_ROOT / "assets" / "nailong-study.png"),
        "nailong-study.ico": ("image/x-icon", DEFAULT_ROOT / "assets" / "nailong-study.ico"),
    }

    @app.get("/assets/{asset_name}")
    def get_brand_asset(asset_name: str) -> Response:
        entry = _ALLOWED_ASSETS.get(asset_name)
        if entry is None or not entry[1].exists():
            raise HTTPException(status_code=404, detail="Asset not found")
        media_type, path = entry
        return Response(content=path.read_bytes(), media_type=media_type)

    @app.get("/api/status")
    def get_status() -> dict:
        series_probs = registry.list_problems(BUILTIN_SERIES_UNIT_ID)
        all_probs = registry.list_problems("all")
        custom_probs = registry.list_problems(CUSTOM_INTAKE_UNIT_ID)
        units = registry.list_units()
        builtin_units = [u for u in units if u["is_builtin"]]
        default_unit_id = (
            builtin_units[0]["unit_id"] if builtin_units else BUILTIN_SERIES_UNIT_ID
        )
        return {
            "api_mode": api_mode,
            "problem_count": len(series_probs),
            "core_count": sum(1 for p in series_probs if p.role == "core"),
            "total_problem_count": len(all_probs),
            "unit_count": len(units),
            "custom_problem_count": len(custom_probs),
            "default_unit_id": default_unit_id,
            "default_lang": get_default_lang(),
            "supported_langs": list(SUPPORTED_LANGS),
            "meta_skill_categories": META_SKILL_CATEGORIES,
            "meta_skill_categories_by_lang": {
                "en": get_meta_skill_categories("en"),
                "zh": get_meta_skill_categories("zh"),
            },
            "unit": "UTM MAT137H5 & MAT139H5 Proof-Based Calculus",
        }

    # --- Universal Unit Registry Endpoints ---
    @app.get("/api/units")
    def list_units(
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> list[dict]:
        explicit = (lang or "").strip() or (x_app_lang or "").strip()
        return registry.list_units(lang=normalize_lang(explicit) if explicit else None)

    @app.get("/api/units/{unit_id}/primer")
    def get_unit_primer(
        unit_id: str,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_unit = _validate_existing_unit(unit_id)
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            primer_raw = registry.get_primer(resolved_unit, lang=resolved_lang)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown unit_id: {resolved_unit}") from exc
        return _sanitize_primer(primer_raw, resolved_unit)

    @app.get("/api/units/{unit_id}/problems")
    def get_unit_problems(unit_id: str) -> list[dict]:
        resolved_unit = _validate_existing_unit(unit_id)
        return [p.model_dump() for p in registry.list_problems(resolved_unit)]

    @app.post("/api/units/import")
    async def import_unit_pack(file: UploadFile = File(...)) -> dict:
        content = await file.read(MAX_UPLOAD_ZIP_BYTES + 1)
        if len(content) > MAX_UPLOAD_ZIP_BYTES:
            raise HTTPException(status_code=413, detail="上传的单元包超过 20 MB 限制")
        filename = (file.filename or "").lower()
        is_zip = filename.endswith(".zip") or content[:4] == b"PK\x03\x04"
        try:
            if is_zip:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_zip = Path(tmp) / "unit_pack.zip"
                    tmp_zip.write_bytes(content)
                    meta = registry.import_unit_pack_zip(tmp_zip)
            else:
                raw_payload = json.loads(content.decode("utf-8"))
                meta = registry.import_unit_pack_json(raw_payload)
        except (UnitValidationError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"单元包校验失败：{exc}") from exc
        return {"imported": True, "unit": meta.model_dump()}

    @app.get("/api/units/{unit_id}/export")
    def export_unit_pack(unit_id: str) -> Response:
        resolved_unit = _validate_existing_unit(unit_id)
        try:
            payload = registry.export_unit_pack_json(resolved_unit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown unit_id: {resolved_unit}") from exc
        return Response(
            content=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{resolved_unit}_unit_pack.json"'
            },
        )

    # --- Universal Custom Problem Intake & Reference Verification ---
    @app.post("/api/problems/ocr-statement")
    def ocr_statement(req: OCRStatementRequest) -> dict:
        try:
            return ocr_problem_statement(req.image_data_url, active_llm)
        except InvalidProblemInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"上游题目识图服务暂时不可用，请稍后重试或检查 .env 配置：{exc}",
            ) from exc

    @app.post("/api/problems/intake")
    def intake_custom_problem(
        req: ProblemIntakeRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            core, variant = synthesize_custom_problem(
                req.latex_statement,
                active_llm,
                reference_proof=req.reference_proof,
                domain_hint=req.domain_hint,
                title_hint=req.title_hint,
                created_by_student_id=req.created_by_student_id,
                lang=resolved_lang,
            )
        except InvalidProblemInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Problem intake service temporarily unavailable. Please retry or use BYO-Chat: {exc}"
                    if resolved_lang == "en"
                    else f"上游自由录题合成服务暂时不可用，请稍后重试或使用 BYO-Chat：{exc}"
                ),
            ) from exc
        try:
            saved_core, saved_variant = registry.add_custom_problem_pair(core, variant)
        except UnitValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"core": saved_core.model_dump(), "variant": saved_variant.model_dump()}

    @app.post("/api/problems/intake/byo-prompt")
    def byo_intake_prompt(
        req: ByoIntakePromptRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            prompt = build_byo_intake_prompt(
                req.latex_statement,
                reference_proof=req.reference_proof,
                domain_hint=req.domain_hint,
                lang=resolved_lang,
            )
        except InvalidProblemInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"prompt": prompt}

    @app.post("/api/problems/intake/byo-import")
    def byo_intake_import(
        req: ByoIntakeImportRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            core, variant = import_byo_intake_json(
                req.raw_json,
                req.latex_statement,
                reference_proof=req.reference_proof,
                created_by_student_id=req.created_by_student_id,
                lang=resolved_lang,
            )
            saved_core, saved_variant = registry.add_custom_problem_pair(core, variant)
        except InvalidProblemInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (UnitValidationError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Custom intake JSON validation failed: {exc}"
                    if resolved_lang == "en"
                    else f"自由录题 JSON 校验失败：{exc}"
                ),
            ) from exc
        return {"core": saved_core.model_dump(), "variant": saved_variant.model_dump()}

    @app.patch("/api/problems/{problem_id}/verify-reference")
    def verify_reference(problem_id: str, req: VerifyReferenceRequest) -> dict:
        try:
            updated = registry.verify_or_update_reference(
                problem_id,
                reference_proof=req.reference_proof,
                mandatory_checks=req.mandatory_checks,
                reference_status=req.reference_status,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {problem_id}") from exc
        except UnitValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return updated.model_dump()

    @app.post("/api/problems/{problem_id}/similar")
    def create_similar_problem(
        problem_id: str,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        source = registry.get_problem(problem_id)
        if source is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {problem_id}")
        existing_statements = [p.latex_statement for p in registry.list_problems(CUSTOM_INTAKE_UNIT_ID)]
        try:
            sim_core, sim_variant = generate_similar_problem(
                source,
                active_llm,
                existing_statements=existing_statements,
                unit_id=CUSTOM_INTAKE_UNIT_ID,
                lang=resolved_lang,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Similar problem generation service unavailable: {exc}"
                    if resolved_lang == "en"
                    else f"举一反三出题服务暂不可用，请稍后重试：{exc}"
                ),
            ) from exc
        try:
            saved_core, saved_variant = registry.add_custom_problem_pair(sim_core, sim_variant)
        except UnitValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "source_problem_id": problem_id,
            "core": saved_core.model_dump(),
            "variant": saved_variant.model_dump(),
        }

    # --- Backward-Compatible Problem & Primer Endpoints ---
    @app.get("/api/problems")
    def list_problems(unit_id: str | None = Query(default=None)) -> list[dict]:
        if unit_id is None:
            return [p.model_dump() for p in registry.list_problems(BUILTIN_SERIES_UNIT_ID)]
        cleaned = unit_id.strip()
        if not cleaned:
            return [p.model_dump() for p in registry.list_problems(BUILTIN_SERIES_UNIT_ID)]
        if cleaned == "all":
            return [p.model_dump() for p in registry.list_problems("all")]
        resolved_unit = _validate_existing_unit(cleaned)
        return [p.model_dump() for p in registry.list_problems(resolved_unit)]

    @app.get("/api/primer")
    def get_primer(
        unit_id: str = Query(default=BUILTIN_SERIES_UNIT_ID),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        """Return zero-background primer & open-book tool cards without leaking quiz answers."""
        resolved_unit = _validate_existing_unit(unit_id)
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            primer_raw = registry.get_primer(resolved_unit, lang=resolved_lang)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown unit_id: {resolved_unit}") from exc
        return _sanitize_primer(primer_raw, resolved_unit)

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
    def get_readiness(
        student_id: str,
        unit_id: str = Query(default=BUILTIN_SERIES_UNIT_ID),
    ) -> dict | None:
        resolved_unit = _validate_existing_unit(unit_id)
        try:
            saved = store.load_readiness_attempt(student_id, unit_id=resolved_unit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved.model_dump() if saved is not None else None

    @app.post("/api/students/{student_id}/readiness-check")
    def check_readiness(
        student_id: str,
        req: ReadinessCheckRequest,
        unit_id: str = Query(default=BUILTIN_SERIES_UNIT_ID),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_unit = _validate_existing_unit(unit_id)
        resolved_lang = _resolve_lang(lang, x_app_lang)
        primer_raw = registry.get_primer(resolved_unit, lang=resolved_lang)
        quiz = primer_raw.get("readiness_quiz", [])
        # Strict validation: every quiz question must be answered with an in-range integer index
        for q in quiz:
            qid = q["question_id"]
            if qid not in req.answers:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Please answer all readiness questions (missing {qid})"
                        if resolved_lang == "en"
                        else f"请完成所有热身题（缺少 {qid}）"
                    ),
                )
            chosen = req.answers[qid]
            if not isinstance(chosen, int) or isinstance(chosen, bool) or not (0 <= chosen < len(q["options"])):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Option index out of range for {qid}: {chosen}"
                        if resolved_lang == "en"
                        else f"题目 {qid} 的选项索引越界：{chosen}"
                    ),
                )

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
            unit_id=resolved_unit,
            answers=req.answers,
            score=score,
            total=len(quiz),
            detected_blindspots=blindspots,
        )
        try:
            store.save_readiness_attempt(student_id, attempt, unit_id=resolved_unit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ready = True if not quiz else score >= max(1, len(quiz) - 1)
        return {
            **attempt.model_dump(),
            "ready_for_capture": ready,
            "per_question_feedback": feedback,
        }

    @app.post("/api/ocr-scratchpad")
    def ocr_scratchpad(
        req: OCRScratchpadRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        problem = registry.get_problem(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        try:
            return transcribe_scratchpad_image(problem, req.image_data_url, active_llm, lang=resolved_lang)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Scratchpad OCR service unavailable: {exc}"
                    if resolved_lang == "en"
                    else f"上游视觉识图服务暂时不可用，请稍后重试或检查 .env 配置：{exc}"
                ),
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
    def submit_trace(
        student_id: str,
        req: SubmitTraceRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        problem = registry.get_problem(req.problem_id)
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
        try:
            recall_qs = generate_cued_recall_questions(
                problem,
                combined_draft,
                req.events,
                active_llm,
                req.crossed_out_notes,
                lang=resolved_lang,
            )
            micro_probes = generate_micro_probes(problem, combined_draft, active_llm, lang=resolved_lang)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Follow-up generation service unavailable (draft safely saved): {exc}"
                    if resolved_lang == "en"
                    else f"上游追问与探针生成服务暂时不可用，草稿已安全保存：{exc}"
                ),
            ) from exc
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
    def export_bundle(
        student_id: str,
        unit_id: str | None = Query(default=None),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> Response:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        scoped_unit = _normalize_unit_filter(unit_id)
        if scoped_unit is not None:
            scoped_unit = _validate_existing_unit(scoped_unit)
            scoped_traces = [
                t for t in traces if _resolve_problem_unit(t.problem_id) == scoped_unit
            ]
            snapshot: list[ProofProblem] | None = (
                _collect_problems_with_variants([t.problem_id for t in scoped_traces])
                if scoped_traces
                else registry.list_problems(scoped_unit)
            )
            readiness_unit = scoped_unit
        else:
            scoped_traces = traces
            base_ids = [p.problem_id for p in registry.list_problems(BUILTIN_SERIES_UNIT_ID)]
            trace_ids = [t.problem_id for t in traces]
            snapshot = _collect_problems_with_variants([*base_ids, *trace_ids]) or None
            readiness_unit = BUILTIN_SERIES_UNIT_ID

        try:
            readiness = store.load_readiness_attempt(student_id, unit_id=readiness_unit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Graceful degradation: never lose student drafts if upstream LLM is down
        try:
            profile = distill_student_profile(
                student_id, scoped_traces, active_llm, readiness=readiness, lang=resolved_lang
            )
        except Exception:  # noqa: BLE001
            profile = store.load_profile(student_id) or StudentProfile(
                student_id=student_id,
                common_blindspots=list(readiness.detected_blindspots) if readiness else [],
                summary=(
                    "(Upstream model temporarily unavailable; exported raw traces and readiness baseline.)"
                    if resolved_lang == "en"
                    else "(上游模型暂不可用，已导出原始采集数据与热身盲区基线)"
                ),
                sample_count=len(scoped_traces),
            )
        store.save_profile(student_id, profile)

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / f"{student_id}_student_bundle.zip"
            store.export_student_bundle(
                student_id,
                out_zip,
                problems_snapshot=snapshot,
                unit_id=scoped_unit,
            )
            zip_bytes = out_zip.read_bytes()

        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{student_id}_student_bundle.zip"'
            },
        )

    @app.post("/api/students/{student_id}/dry-run-generate")
    def dry_run_generate(
        student_id: str,
        unit_id: str | None = Query(default=None),
        max_problems: int = Query(default=4, ge=1, le=24),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        """Local zero-GPU demo shortcut: simulates Colab pipeline and auto-imports teaching bundle."""
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        scoped_unit = _normalize_unit_filter(unit_id)
        if scoped_unit is not None:
            scoped_unit = _validate_existing_unit(scoped_unit)
            snapshot = registry.list_problems(scoped_unit)
            if not snapshot:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unit {scoped_unit} currently has no problems. Please add or import problems first."
                        if resolved_lang == "en"
                        else f"单元 {scoped_unit} 暂无题目，请先录入或导入题目。"
                    ),
                )
            scoped_traces = [
                t for t in traces if _resolve_problem_unit(t.problem_id) == scoped_unit
            ]
            readiness_unit = scoped_unit
        else:
            base_ids = [p.problem_id for p in registry.list_problems(BUILTIN_SERIES_UNIT_ID)]
            trace_ids = [t.problem_id for t in traces]
            snapshot = _collect_problems_with_variants([*base_ids, *trace_ids])
            scoped_traces = traces
            readiness_unit = BUILTIN_SERIES_UNIT_ID

        try:
            readiness = store.load_readiness_attempt(student_id, unit_id=readiness_unit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            profile = distill_student_profile(
                student_id, scoped_traces, active_llm, readiness=readiness, lang=resolved_lang
            )
            store.save_profile(student_id, profile)

            with tempfile.TemporaryDirectory() as tmp:
                s_zip = Path(tmp) / "student_bundle.zip"
                t_zip = Path(tmp) / "teaching_bundle.zip"
                store.export_student_bundle(
                    student_id,
                    s_zip,
                    problems_snapshot=snapshot,
                    unit_id=scoped_unit,
                )
                run_colab_pipeline_dry_run(
                    student_bundle_zip=s_zip,
                    bank_path=None,
                    out_teaching_zip=t_zip,
                    llm=active_llm,
                    max_problems=max_problems,
                    teaching_item_builder=build_teaching_item,
                    lang=resolved_lang,
                )
                items = store.import_teaching_bundle(student_id, t_zip)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Failed to generate teaching bundle (upstream model unavailable): {exc}"
                    if resolved_lang == "en"
                    else f"生成教学包失败（上游模型服务异常或不可用）：{exc}"
                ),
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
    def byo_profile_prompt(
        student_id: str,
        unit_id: str | None = Query(default=None),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            traces = store.list_traces(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        scoped_unit = _normalize_unit_filter(unit_id)
        if scoped_unit is not None:
            scoped_unit = _validate_existing_unit(scoped_unit)
            traces = [t for t in traces if _resolve_problem_unit(t.problem_id) == scoped_unit]
            readiness_unit = scoped_unit
        else:
            readiness_unit = BUILTIN_SERIES_UNIT_ID

        try:
            readiness = store.load_readiness_attempt(student_id, unit_id=readiness_unit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        domains: list[str] = []
        for t in traces:
            prob = registry.get_problem(t.problem_id)
            if prob is not None and prob.domain and prob.domain not in domains:
                domains.append(prob.domain)

        return {
            "prompt": build_byo_profile_prompt(
                student_id,
                traces,
                readiness=readiness,
                domains=domains or None,
                lang=resolved_lang,
            ),
            "trace_count": len(traces),
        }

    @app.post("/api/students/{student_id}/byo/import-profile")
    def byo_import_profile(student_id: str, req: ByoImportProfileRequest) -> dict:
        try:
            traces = store.list_traces(student_id)
            profile = import_byo_profile_json(student_id, req.raw_json, sample_count=len(traces))
            store.save_profile(student_id, profile)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Profile JSON parse error: {exc}") from exc
        return profile.model_dump()

    @app.post("/api/students/{student_id}/byo/teaching-prompt")
    def byo_teaching_prompt(
        student_id: str,
        req: ByoTeachingPromptRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        problem = registry.get_problem(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        variant = registry.get_variant_for_core(problem.problem_id) or problem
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
        return {"prompt": build_byo_teaching_prompt(problem, variant, draft, profile, lang=resolved_lang)}

    @app.post("/api/students/{student_id}/byo/import-teaching")
    def byo_import_teaching(
        student_id: str,
        req: ByoImportTeachingRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        problem = registry.get_problem(req.problem_id)
        if problem is None:
            raise HTTPException(status_code=404, detail=f"Unknown problem_id: {req.problem_id}")
        variant = registry.get_variant_for_core(problem.problem_id) or problem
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
            item = import_byo_teaching_json(req.raw_json, problem, variant, draft, lang=resolved_lang)
            store.upsert_teaching_item(student_id, item)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Teaching JSON parse error: {exc}"
                    if resolved_lang == "en"
                    else f"教学 JSON 解析失败: {exc}"
                ),
            ) from exc
        return {"saved": True, "item_id": item.item_id}

    # --- Audit Endpoints ---
    @app.get("/api/students/{student_id}/audit")
    def list_audit_items(
        student_id: str,
        unit_id: str | None = Query(default=None),
    ) -> list[dict]:
        try:
            items = store.list_teaching_items(student_id)
            decisions = store.get_audit_decisions(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target_unit = _normalize_unit_filter(unit_id)
        rows: list[dict] = []
        for item in items:
            prob = registry.get_problem(item.problem_id)
            var_prob = registry.get_problem(item.variant_problem_id)
            item_unit = prob.unit_id if prob is not None else (item.unit_id or BUILTIN_SERIES_UNIT_ID)
            if target_unit is not None and item_unit != target_unit:
                continue
            rows.append(
                {
                    "item": item.model_dump(),
                    "problem": prob.model_dump() if prob is not None else None,
                    "variant_problem": var_prob.model_dump() if var_prob is not None else None,
                    "decision": decisions.get(
                        item.item_id, AuditDecision(item_id=item.item_id)
                    ).model_dump(),
                }
            )
        return rows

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
    def list_teaching_item_summaries(
        student_id: str,
        unit_id: str | None = Query(default=None),
    ) -> list[dict]:
        """Lightweight summary list for Tab 3 (includes audit_status, zero diff/patch leak)."""
        try:
            items = store.list_teaching_items(student_id)
            decisions = store.get_audit_decisions(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target_unit = _normalize_unit_filter(unit_id)
        rows: list[dict] = []
        for item in items:
            prob = registry.get_problem(item.problem_id)
            item_unit = prob.unit_id if prob is not None else (item.unit_id or BUILTIN_SERIES_UNIT_ID)
            if target_unit is not None and item_unit != target_unit:
                continue
            rows.append(
                {
                    "item_id": item.item_id,
                    "problem_id": item.problem_id,
                    "variant_problem_id": item.variant_problem_id,
                    "problem_title": prob.title if prob is not None else item.problem_id,
                    "audit_status": decisions[item.item_id].status if item.item_id in decisions else "pending",
                    "unit_id": item_unit,
                    "domain": prob.domain if prob is not None else item.domain,
                    "reference_status": prob.reference_status if prob is not None else item.reference_status,
                }
            )
        return rows

    @app.get("/api/students/{student_id}/teaching/{item_id}")
    def get_teaching_view(
        student_id: str,
        item_id: str,
        mode: Literal["treatment", "control"] = Query(default="treatment"),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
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
                detail=(
                    "This teaching item was rejected for a mathematical fallacy during audit and is blocked from student view. Regenerate or repair it via BYO-Chat before re-approving."
                    if resolved_lang == "en"
                    else "该题项已被主导者抽检标记为存在伪证，已拦截不向学生展示。请重新生成或通过 BYO-Chat 修正后再审。"
                ),
            )

        prob = registry.get_problem(item.problem_id)
        var_prob = registry.get_problem(item.variant_problem_id)
        effective_item = item
        if prob is not None and (
            prob.reference_status in ("user_provided", "ai_verified_by_human", "curated")
            or not item.formal_proof.strip()
        ):
            effective_item = item.model_copy(update={"formal_proof": prob.reference_proof})

        payload = render_teaching_view(effective_item, mode=mode)
        if mode == "control":
            payload["formal_proof"] = effective_item.formal_proof
        payload["audit_status"] = audit_status
        payload["reference_status"] = prob.reference_status if prob is not None else item.reference_status
        merged_warnings: list[str] = []
        for src in (prob, var_prob):
            if src is None:
                continue
            for warning in src.critic_warnings:
                if warning not in merged_warnings:
                    merged_warnings.append(warning)
        payload["critic_warnings"] = merged_warnings
        payload["variant_critic_warnings"] = list(var_prob.critic_warnings) if var_prob else []
        payload["variant_reference_status"] = var_prob.reference_status if var_prob is not None else "curated"
        payload["domain"] = prob.domain if prob is not None else item.domain
        payload["unit_id"] = prob.unit_id if prob is not None else (item.unit_id or BUILTIN_SERIES_UNIT_ID)
        if prob is not None:
            payload["problem"] = {
                "problem_id": prob.problem_id,
                "title": prob.title,
                "latex_statement": prob.latex_statement,
                "domain": prob.domain,
                "unit_id": prob.unit_id,
                "assumptions": list(prob.assumptions),
                "goal": prob.goal,
                "mandatory_checks": list(prob.mandatory_checks),
                "prerequisite_cards": [card.model_dump() for card in prob.prerequisite_cards],
                "reference_status": prob.reference_status,
                "critic_warnings": list(prob.critic_warnings),
            }
        if var_prob is not None:
            payload["variant_problem"] = {
                "problem_id": var_prob.problem_id,
                "title": var_prob.title,
                "latex_statement": var_prob.latex_statement,
                "domain": var_prob.domain,
                "unit_id": var_prob.unit_id,
                "assumptions": list(var_prob.assumptions),
                "goal": var_prob.goal,
                "reference_status": var_prob.reference_status,
            }
        return payload

    @app.post("/api/students/{student_id}/teaching/{item_id}/cloze")
    def submit_cloze(
        student_id: str,
        item_id: str,
        req: ClozeSubmitRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")
        try:
            return evaluate_cloze_and_hint(item, req.student_fill, active_llm, lang=resolved_lang)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Grading service temporarily unavailable: {exc}"
                    if resolved_lang == "en"
                    else f"上游判分服务暂时不可用，请稍后重试：{exc}"
                ),
            ) from exc

    @app.post("/api/students/{student_id}/teaching/{item_id}/variant-submit")
    def submit_variant_proof(
        student_id: str,
        item_id: str,
        req: VariantSubmitRequest,
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> dict:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        item = next((i for i in items if i.item_id == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail=f"TeachingItem not found: {item_id}")
        var_prob = registry.get_problem(item.variant_problem_id) or registry.get_problem(item.problem_id)
        if var_prob is None:
            raise HTTPException(status_code=404, detail="Variant problem not found")

        try:
            result = evaluate_variant_submission(
                var_prob, item, req.student_proof, mode=req.mode, llm=active_llm, lang=resolved_lang
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Variant proof verifier unavailable: {exc}"
                    if resolved_lang == "en"
                    else f"变体证明判题服务暂不可用，请稍后重试：{exc}"
                ),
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
    def get_patchbook(
        student_id: str,
        unit_id: str | None = Query(default=None),
        skill_category: str | None = Query(default=None),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> list[dict]:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        try:
            items = store.list_teaching_items(student_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return build_patchbook(
            items, unit_id=unit_id, skill_category=skill_category, lang=resolved_lang
        )

    # --- Experiment Analytics & Export Endpoints ---
    @app.get("/api/analytics/metrics")
    def get_analytics_metrics(unit_id: str | None = Query(default=None)) -> dict:
        return compute_experiment_metrics(
            store,
            unit_id=unit_id,
            problem_unit_map=_problem_unit_map(),
        )

    @app.get("/api/analytics/export.csv")
    def download_analytics_csv(unit_id: str | None = Query(default=None)) -> Response:
        csv_text = export_experiment_csv(
            store,
            unit_id=unit_id,
            problem_meta_map=_problem_meta_map(),
        )
        return Response(
            content=csv_text.encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mat139_experiment_data.csv"'},
        )

    @app.get("/api/analytics/export.md", response_class=PlainTextResponse)
    def download_analytics_md(
        unit_id: str | None = Query(default=None),
        lang: str | None = Query(default=None),
        x_app_lang: str | None = Header(default=None, alias="X-App-Lang"),
    ) -> Response:
        resolved_lang = _resolve_lang(lang, x_app_lang)
        md_text = export_experiment_markdown(
            store,
            unit_id=unit_id,
            problem_unit_map=_problem_unit_map(),
            lang=resolved_lang,
        )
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
