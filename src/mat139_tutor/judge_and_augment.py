from __future__ import annotations

import json
import math

from mat139_tutor.i18n import lang_prompt_instruction, normalize_lang
from mat139_tutor.llm_client import LLMClient, parse_bool_strict
from mat139_tutor.schemas import (
    JudgeResult,
    PreferencePair,
    ProofProblem,
    RawTrace,
    StudentProfile,
)


def _count_steps(cot_text: str) -> int:
    lines = [line.strip() for line in (cot_text or "").splitlines() if line.strip()]
    return max(1, len(lines))


def _clamp_unit(value: object, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num) or math.isinf(num):
        return default
    return max(0.0, min(1.0, num))


def evaluate_proof_two_stage(
    problem: ProofProblem,
    candidate_cot: str,
    student_draft: str,
    llm: LLMClient,
) -> JudgeResult:
    """Two-stage cost-saving step-level judge: cheap fast screener -> strong strict verifier."""
    if not (candidate_cot or "").strip():
        return JudgeResult(
            passed_fast_screen=False,
            is_rigorous=False,
            first_error_step=1,
            error_reason="Empty candidate proof",
        )

    fast_system = (
        f"You are a fast screen filter for university mathematics proofs in {problem.domain}. "
        "Reject clearly incomplete, empty, off-topic, or non-proof responses. "
        'Return JSON: {"passed": bool, "reason": str}.'
    )
    fast_user = json.dumps(
        {
            "domain": problem.domain,
            "title": problem.title,
            "problem": problem.latex_statement,
            "assumptions": problem.assumptions,
            "goal": problem.goal,
            "valid_strategies": problem.valid_strategies,
            "mandatory_checks": problem.mandatory_checks,
            "common_misconceptions": problem.common_misconceptions,
            "skill_category": problem.skill_category,
            "candidate_cot": candidate_cot,
        },
        ensure_ascii=False,
    )
    try:
        fast_raw = llm.complete_json("fast", fast_system, fast_user)
        passed_fast = parse_bool_strict(fast_raw.get("passed"), default=False)
        fast_reason = str(fast_raw.get("reason", ""))
    except Exception as exc:  # noqa: BLE001
        return JudgeResult(
            passed_fast_screen=False,
            is_rigorous=False,
            first_error_step=1,
            error_reason=f"fast_screen_error: {exc}",
        )

    if not passed_fast:
        return JudgeResult(
            passed_fast_screen=False,
            is_rigorous=False,
            first_error_step=1,
            error_reason=fast_reason or "Rejected by fast screener",
        )

    step_count = _count_steps(candidate_cot)
    checks_desc = (
        "; ".join(problem.mandatory_checks)
        if problem.mandatory_checks
        else "explicit verification of all definitions, theorem hypotheses, and boundary cases"
    )
    misconceptions_desc = (
        "; ".join(problem.common_misconceptions)
        if problem.common_misconceptions
        else "none specified"
    )
    strong_system = (
        f"You are a strict step-level math proof verifier for {problem.domain}. "
        "Accept any mathematically equivalent proof path whose every step is rigorous and justified. "
        "Check every logical step for skipped steps, circular reasoning, quantifier misplacement, "
        "converse fallacies, and missing hypotheses. "
        f"Verify every mandatory check: [{checks_desc}]. "
        f"Watch specifically for these common misconceptions: [{misconceptions_desc}]. "
        "Reject any plausible-sounding fallacy or skipped hypothesis. "
        'Return JSON: {"is_rigorous": bool, "first_error_step": int|null, '
        '"error_reason": str, "style_alignment_score": float, "edit_distance_score": float}.'
    )
    strong_user = json.dumps(
        {
            "domain": problem.domain,
            "title": problem.title,
            "problem": problem.latex_statement,
            "assumptions": problem.assumptions,
            "goal": problem.goal,
            "proof_methods": problem.proof_methods or problem.valid_strategies,
            "valid_strategies": problem.valid_strategies,
            "mandatory_checks": problem.mandatory_checks,
            "reference_proof": problem.reference_proof,
            "common_misconceptions": problem.common_misconceptions,
            "skill_category": problem.skill_category,
            "student_draft": student_draft,
            "candidate_cot": candidate_cot,
            "step_count": step_count,
        },
        ensure_ascii=False,
    )
    try:
        strong_raw = llm.complete_json("strong", strong_system, strong_user)
    except Exception as exc:  # noqa: BLE001
        # Fail closed: never pass an unverified candidate as rigorous
        return JudgeResult(
            passed_fast_screen=True,
            is_rigorous=False,
            first_error_step=None,
            error_reason=f"judge_error: {exc}",
        )

    is_rigorous = parse_bool_strict(strong_raw.get("is_rigorous"), default=False)
    raw_step = strong_raw.get("first_error_step")
    error_reason = str(strong_raw.get("error_reason") or "").strip()

    first_error_step: int | None = None
    if isinstance(raw_step, int) and not isinstance(raw_step, bool) and 1 <= raw_step <= step_count:
        first_error_step = raw_step

    # Fail closed if the verifier contradicts itself by reporting an error while setting is_rigorous=True
    if is_rigorous and (first_error_step is not None or bool(error_reason)):
        is_rigorous = False

    if is_rigorous:
        first_error_step = None
        error_reason = ""
    elif not error_reason:
        error_reason = "Logical gap detected"

    return JudgeResult(
        passed_fast_screen=True,
        is_rigorous=is_rigorous,
        first_error_step=first_error_step,
        error_reason=error_reason,
        style_alignment_score=_clamp_unit(strong_raw.get("style_alignment_score"), 0.0),
        edit_distance_score=_clamp_unit(strong_raw.get("edit_distance_score"), 1.0),
    )


def generate_minimal_edit_repair(
    problem: ProofProblem,
    student_draft: str,
    profile: StudentProfile,
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> PreferencePair:
    """Generate a minimal-edit master CoT from a stuck student draft for cold-start DPO."""
    resolved_lang = normalize_lang(lang, default="zh")
    system_prompt = (
        f"You are a minimal-edit repair specialist for {problem.domain} proofs. "
        "Multiple valid master proof paths exist. Starting from the student's draft and cognitive profile, "
        "find the rigorous proof path that modifies the student's thinking the LEAST, unfolding every "
        "implicit expert leap into transparent steps and explicitly satisfying every mandatory check. "
        f"{lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"repaired_cot": str, "formal_proof": str}.'
    )
    user_prompt = json.dumps(
        {
            "lang": resolved_lang,
            "domain": problem.domain,
            "title": problem.title,
            "problem": problem.latex_statement,
            "assumptions": problem.assumptions,
            "goal": problem.goal,
            "proof_methods": problem.proof_methods or problem.valid_strategies,
            "valid_strategies": problem.valid_strategies,
            "mandatory_checks": problem.mandatory_checks,
            "common_misconceptions": problem.common_misconceptions,
            "skill_category": problem.skill_category,
            "reference_proof": problem.reference_proof,
            "student_profile": profile.model_dump(),
            "student_draft": student_draft,
        },
        ensure_ascii=False,
    )
    raw = llm.complete_json("strong", system_prompt, user_prompt)
    repaired_cot = str(raw.get("repaired_cot", "")).strip() or problem.reference_proof
    return PreferencePair(
        problem_id=problem.problem_id,
        prompt=f"Prove ({problem.domain}): {problem.latex_statement}",
        chosen=repaired_cot,
        rejected=student_draft.strip() or "(student got stuck with empty draft)",
        source="cold_start_repair",
        kl_score=0.0,
    )


def build_sft_dataset(
    profile: StudentProfile,
    traces: list[RawTrace],
    bank: list[ProofProblem],
    llm: LLMClient,
    target_size: int = 80,
    min_correct_ratio: float = 0.5,
    *,
    lang: str = "zh",
) -> list[dict]:
    """Build style-preserving SFT dataset with anti-degradation ratio (>=50% correct aligned)."""
    resolved_lang = normalize_lang(lang, default="zh")
    if target_size <= 0 or not bank:
        return []
    effective_ratio = max(0.5, min(0.9, min_correct_ratio))
    target_correct = math.ceil(target_size * effective_ratio)
    target_student_style = target_size - target_correct

    bank_by_id = {p.problem_id: p for p in bank}
    student_samples: list[dict] = []
    correct_samples: list[dict] = []

    # 1. Include genuine student traces matching the target problem bank
    for trace in traces:
        if len(student_samples) >= target_student_style:
            break
        prob = bank_by_id.get(trace.problem_id)
        if prob is None:
            continue
        draft = (trace.draft_text or trace.ocr_transcription or "").strip()
        if draft:
            student_samples.append(
                {
                    "problem_id": prob.problem_id,
                    "prompt": f"Prove ({prob.domain}): {prob.latex_statement}",
                    "completion": draft,
                    "sample_type": "student_real_trace",
                }
            )

    # 2. Augment remaining student-style and aligned-correct samples via fast LLM
    aug_system = (
        "You augment university mathematics proof training data matching a student's cognitive style "
        "while preserving strict logical rigor and verifying mandatory checks. "
        f"{lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"draft_cot": str, "aligned_correct_cot": str}.'
    )
    idx = 0
    while len(student_samples) < target_student_style or len(correct_samples) < target_correct:
        prob = bank[idx % len(bank)]
        idx += 1
        raw = llm.complete_json(
            "fast",
            aug_system,
            json.dumps(
                {
                    "lang": resolved_lang,
                    "domain": prob.domain,
                    "title": prob.title,
                    "problem": prob.latex_statement,
                    "valid_strategies": prob.valid_strategies,
                    "mandatory_checks": prob.mandatory_checks,
                    "common_misconceptions": prob.common_misconceptions,
                    "skill_category": prob.skill_category,
                    "reference_proof": prob.reference_proof,
                    "student_profile": profile.model_dump(),
                    "variant_index": idx,
                },
                ensure_ascii=False,
            ),
        )
        if len(student_samples) < target_student_style:
            draft_cot = str(raw.get("draft_cot", "")).strip() or "Initial student-style attempt."
            student_samples.append(
                {
                    "problem_id": prob.problem_id,
                    "prompt": f"Prove ({prob.domain}): {prob.latex_statement}",
                    "completion": draft_cot,
                    "sample_type": "student_augmented",
                }
            )
        if len(correct_samples) < target_correct:
            aligned_cot = str(raw.get("aligned_correct_cot", "")).strip() or prob.reference_proof
            correct_samples.append(
                {
                    "problem_id": prob.problem_id,
                    "prompt": f"Prove ({prob.domain}): {prob.latex_statement}",
                    "completion": aligned_cot,
                    "sample_type": "correct_aligned",
                }
            )

    combined = student_samples[:target_student_style] + correct_samples[:target_correct]
    return combined[:target_size]
