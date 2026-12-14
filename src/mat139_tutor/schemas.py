from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProofProblem(BaseModel):
    problem_id: str
    title: str
    role: Literal["core", "variant"]
    paired_core_id: str | None = None
    latex_statement: str
    answer_type: Literal["converges", "diverges", "conditional", "absolute"]
    valid_strategies: list[str] = Field(min_length=1)
    reference_proof: str
    common_misconceptions: list[str] = Field(default_factory=list)
    patch_family: str = ""


class TraceEvent(BaseModel):
    timestamp_ms: int = Field(ge=0)
    kind: Literal["input", "pause", "delete", "revisit_prompt", "canvas_erase", "theorem_peek"]
    payload: str = ""
    snapshot_b64: str | None = None


class ReadinessAttempt(BaseModel):
    student_id: str
    answers: dict[str, int] = Field(default_factory=dict)
    score: int = Field(ge=0)
    total: int = Field(ge=0)
    detected_blindspots: list[str] = Field(default_factory=list)
    completed_at: str = Field(default_factory=_utc_now_iso)


class CuedRecallQA(BaseModel):
    hotspot_summary: str
    question: str
    student_answer: str = ""


class MicroProbeQA(BaseModel):
    probe_id: str
    question: str
    options: list[str] = Field(default_factory=list)
    student_answer: str = ""


class RawTrace(BaseModel):
    trace_id: str
    student_id: str
    problem_id: str
    draft_text: str = ""
    scratchpad_image_b64: str | None = None
    ocr_transcription: str | None = None
    crossed_out_notes: list[str] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)
    cued_recall: list[CuedRecallQA] = Field(default_factory=list)
    micro_probes: list[MicroProbeQA] = Field(default_factory=list)
    submitted_at: str = Field(default_factory=_utc_now_iso)


class StudentProfile(BaseModel):
    student_id: str
    dominant_intuitions: list[str] = Field(default_factory=list)
    common_blindspots: list[str] = Field(default_factory=list)
    preferred_tone: str = "step-by-step"
    summary: str = ""
    sample_count: int = 0


class JudgeResult(BaseModel):
    passed_fast_screen: bool
    is_rigorous: bool
    first_error_step: int | None = None
    error_reason: str = ""
    style_alignment_score: float = Field(default=0.0, ge=0.0, le=1.0)
    edit_distance_score: float = Field(default=1.0, ge=0.0, le=1.0)


class PreferencePair(BaseModel):
    problem_id: str
    prompt: str
    chosen: str
    rejected: str
    source: Literal["dpo_sampling", "cold_start_repair"] = "dpo_sampling"
    kl_score: float | None = None


class ThinkingDiffStep(BaseModel):
    step_index: int
    kind: Literal["keep", "minimal_edit", "continuation"]
    student_segment: str
    master_segment: str
    rationale: str = ""


class IfThenPatch(BaseModel):
    patch_id: str
    trigger_when: str
    avoid_habit: str
    do_instead: str


class TeachingItem(BaseModel):
    item_id: str
    problem_id: str
    variant_problem_id: str
    student_draft: str
    master_cot: str
    thinking_diff: list[ThinkingDiffStep] = Field(default_factory=list)
    if_then_patch: IfThenPatch
    think_column: list[str] = Field(default_factory=list)
    formal_column: list[str] = Field(default_factory=list)
    formal_proof: str
    cloze_prompt: str
    cloze_expected_concept: str
    kl_score: float | None = None


class AuditDecision(BaseModel):
    item_id: str
    status: Literal["pending", "approved", "rejected_fallacy", "rejected_off_style"] = "pending"
    reviewer_note: str = ""
    reviewed_at: str = Field(default_factory=_utc_now_iso)


class StudentBundleManifest(BaseModel):
    bundle_version: str = "1.0"
    student_id: str
    trace_count: int = Field(ge=0)
    created_at: str = Field(default_factory=_utc_now_iso)


class TeachingBundleManifest(BaseModel):
    bundle_version: str = "1.0"
    student_id: str
    item_count: int = Field(ge=0)
    base_model_id: str = ""
    final_beta: float | None = None
    created_at: str = Field(default_factory=_utc_now_iso)


class VariantSubmission(BaseModel):
    submission_id: str
    student_id: str
    item_id: str
    variant_problem_id: str
    mode: Literal["treatment", "control"]
    student_proof: str
    is_rigorous: bool
    first_error_step: int | None = None
    feedback: str = ""
    used_patch_hint: bool = False
    time_spent_sec: int | None = Field(default=None, ge=0)
    submitted_at: str = Field(default_factory=_utc_now_iso)


class AlignmentRating(BaseModel):
    student_id: str
    item_id: str
    mode: Literal["treatment", "control"]
    feels_like_my_thinking: int = Field(ge=1, le=5)
    clarity_score: int = Field(ge=1, le=5)
    comment: str = ""
    rated_at: str = Field(default_factory=_utc_now_iso)


class StudentConfig(BaseModel):
    student_id: str
    experiment_group: Literal["treatment", "control"] = "treatment"
    updated_at: str = Field(default_factory=_utc_now_iso)
