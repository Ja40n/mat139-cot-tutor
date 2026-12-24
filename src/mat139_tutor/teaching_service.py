from __future__ import annotations

import json
import re
from typing import Literal

from mat139_tutor.i18n import get_meta_skill_categories, lang_prompt_instruction, normalize_lang
from mat139_tutor.llm_client import LLMClient, parse_bool_strict
from mat139_tutor.schemas import (
    IfThenPatch,
    META_SKILL_CATEGORIES,
    ProofProblem,
    StudentProfile,
    TeachingItem,
    ThinkingDiffStep,
)


def _resolve_skill_category(raw_category: object, problem: ProofProblem) -> str:
    candidate = str(raw_category or "").strip()
    if candidate in META_SKILL_CATEGORIES:
        return candidate
    return problem.skill_category.strip() or "general_proof_strategy"


def _parse_step_index(value: object, fallback: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            parsed = int(match.group(0))
            if parsed >= 1:
                return parsed
    return fallback


def _normalize_diff_steps(
    raw_steps: object, student_draft: str, master_cot: str
) -> list[ThinkingDiffStep]:
    """Ensure 1 to 2 minimal_edit pivots; convert excess minimal_edit entries to continuation."""
    steps: list[ThinkingDiffStep] = []
    minimal_edit_count = 0
    iterable = raw_steps if isinstance(raw_steps, list) else []
    for idx, entry in enumerate(iterable, start=1):
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("kind", "continuation"))
        if kind not in ("keep", "minimal_edit", "continuation"):
            kind = "continuation"
        if kind == "minimal_edit":
            minimal_edit_count += 1
            if minimal_edit_count > 2:
                kind = "continuation"
        steps.append(
            ThinkingDiffStep(
                step_index=_parse_step_index(entry.get("step_index"), idx),
                kind=kind,
                student_segment=str(entry.get("student_segment", "")),
                master_segment=str(entry.get("master_segment", "")),
                rationale=str(entry.get("rationale", "")),
            )
        )

    if not steps:
        steps = [
            ThinkingDiffStep(
                step_index=1,
                kind="keep",
                student_segment=student_draft.strip() or "Initial intuition",
                master_segment="Retain your initial structural observation.",
                rationale="Valid opening intuition.",
            ),
            ThinkingDiffStep(
                step_index=2,
                kind="minimal_edit",
                student_segment="Stuck point",
                master_segment=master_cot,
                rationale="Minimal pivot to complete proof rigorously.",
            ),
        ]
    elif minimal_edit_count == 0:
        steps[-1].kind = "minimal_edit"
    return steps


def build_teaching_item(
    problem: ProofProblem,
    variant_problem: ProofProblem,
    student_draft: str,
    master_cot: str,
    profile: StudentProfile,
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> TeachingItem:
    """Convert a trained minimal-edit master CoT into a complete patch-based TeachingItem."""
    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    allowed_skills = ", ".join(META_SKILL_CATEGORIES.keys())
    system_prompt = (
        f"You build a Thinking Diff and If-Then cognitive patch for a {problem.domain} proof. "
        "Align the student's draft against the minimal-edit master CoT, highlighting ONLY 1 to 2 "
        "'minimal_edit' pivots while marking valid intuition as 'keep'. Also provide a two-column "
        "Think-to-Formal breakdown and a short cloze verification prompt. "
        f"Optionally tag if_then_patch.skill_category using one of: [{allowed_skills}]. "
        f"{lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"thinking_diff": [{"step_index": int, "kind": "keep"|"minimal_edit"|"continuation", '
        '"student_segment": str, "master_segment": str, "rationale": str}], '
        '"if_then_patch": {"patch_id": str, "trigger_when": str, "avoid_habit": str, "do_instead": str, '
        '"skill_category": str}, '
        '"think_column": [str], "formal_column": [str], "cloze_prompt": str, "cloze_expected_concept": str}.'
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
            "patch_family": problem.patch_family,
            "reference_proof": problem.reference_proof,
            "student_profile": profile.model_dump(),
            "student_draft": student_draft,
            "master_cot": master_cot,
        },
        ensure_ascii=False,
    )
    raw = llm.complete_json("strong", system_prompt, user_prompt)
    diff_steps = _normalize_diff_steps(raw.get("thinking_diff", []), student_draft, master_cot)

    raw_patch = raw.get("if_then_patch")
    if not isinstance(raw_patch, dict):
        raw_patch = {}
    default_trigger = (
        f"When encountering {problem.domain} proofs similar to {problem.title}"
        if is_en
        else f"遇到 {problem.domain} 中类似 {problem.title} 的证明题时"
    )
    default_avoid = (
        "Skipping definition unfolding, omitting mandatory hypotheses, or invoking an unproven converse"
        if is_en
        else "跳过定义展开、遗漏关键前提核验或引入未证明的逆命题"
    )
    default_do = (
        f"Switch to {', '.join(problem.valid_strategies)} and verify every mandatory hypothesis explicitly"
        if is_en
        else f"改用 {', '.join(problem.valid_strategies)} 并显式核验必检前提"
    )
    default_cloze = (
        "Fill in the single most critical pivot step in your own words:"
        if is_en
        else "请用你自己的话补全刚才最关键的那一步转折："
    )
    patch = IfThenPatch(
        patch_id=str(raw_patch.get("patch_id") or f"patch_{problem.patch_family or problem.problem_id}"),
        trigger_when=str(raw_patch.get("trigger_when") or default_trigger),
        avoid_habit=str(raw_patch.get("avoid_habit") or default_avoid),
        do_instead=str(raw_patch.get("do_instead") or default_do),
        skill_category=_resolve_skill_category(raw_patch.get("skill_category"), problem),
        unit_id=problem.unit_id,
    )
    think_col = [str(x) for x in raw.get("think_column", []) if str(x).strip()] or [
        line for line in master_cot.splitlines() if line.strip()
    ]
    formal_col = [str(x) for x in raw.get("formal_column", []) if str(x).strip()] or [
        problem.reference_proof
    ]
    return TeachingItem(
        item_id=f"item_{problem.problem_id}",
        problem_id=problem.problem_id,
        variant_problem_id=variant_problem.problem_id,
        student_draft=student_draft,
        master_cot=master_cot,
        thinking_diff=diff_steps,
        if_then_patch=patch,
        think_column=think_col,
        formal_column=formal_col,
        formal_proof=problem.reference_proof,
        cloze_prompt=str(raw.get("cloze_prompt") or default_cloze),
        cloze_expected_concept=str(
            raw.get("cloze_expected_concept") or ", ".join(problem.valid_strategies)
        ),
        unit_id=problem.unit_id,
        domain=problem.domain,
        reference_status=problem.reference_status,
    )


def render_teaching_view(
    item: TeachingItem, mode: Literal["treatment", "control"] = "treatment"
) -> dict:
    """Render either treatment (Thinking Diff + Patch + Two-Column) or strict control view."""
    if mode == "control":
        return {
            "mode": "control",
            "item_id": item.item_id,
            "problem_id": item.problem_id,
            "variant_problem_id": item.variant_problem_id,
            "reference_proof": item.formal_proof,
        }

    return {
        "mode": "treatment",
        "item_id": item.item_id,
        "problem_id": item.problem_id,
        "variant_problem_id": item.variant_problem_id,
        "student_draft": item.student_draft,
        "thinking_diff": [step.model_dump() for step in item.thinking_diff],
        "if_then_patch": item.if_then_patch.model_dump(),
        "think_column": list(item.think_column),
        "formal_column": list(item.formal_column),
        "cloze_prompt": item.cloze_prompt,
        "kl_score": item.kl_score,
    }


def evaluate_cloze_and_hint(
    item: TeachingItem,
    student_fill: str,
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> dict:
    """Evaluate student cloze/variant attempt; on slip-back return If-Then patch without spoiling proof."""
    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    cleaned = (student_fill or "").strip()
    if not cleaned:
        return {
            "is_correct": False,
            "feedback": (
                "Try writing 1–2 sentences for the key pivot in your own words before submitting."
                if is_en
                else "先试着用自己的话写一两句关键转折，再提交检查。"
            ),
            "patch_hint": item.if_then_patch.model_dump(),
        }

    domain_label = item.domain.strip() or "university mathematics"
    system_prompt = (
        f"You grade a student's cloze fill-in for a {domain_label} proof pivot. "
        "Do NOT reveal the full formal proof if incorrect; give a brief encouraging hint. "
        f"{lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"is_correct": bool, "feedback": str}.'
    )
    user_prompt = json.dumps(
        {
            "lang": resolved_lang,
            "domain": item.domain,
            "cloze_prompt": item.cloze_prompt,
            "expected_concept": item.cloze_expected_concept,
            "cloze_expected_concept": item.cloze_expected_concept,
            "student_fill": cleaned,
        },
        ensure_ascii=False,
    )
    raw = llm.complete_json("fast", system_prompt, user_prompt)
    is_correct = parse_bool_strict(raw.get("is_correct"), default=False)
    feedback = str(raw.get("feedback", "")).strip()
    if not feedback:
        if is_en:
            feedback = (
                "Key pivot verified!"
                if is_correct
                else "Almost there—review the If-Then patch hint below and try once more."
            )
        else:
            feedback = "关键转折准确！" if is_correct else "思路还差一步转折，请看下方补丁提示再试一次。"

    result: dict = {
        "is_correct": is_correct,
        "feedback": feedback,
    }
    if not is_correct:
        result["patch_hint"] = item.if_then_patch.model_dump()
    return result


def evaluate_variant_submission(
    variant_problem: ProofProblem,
    item: TeachingItem,
    student_proof: str,
    mode: Literal["treatment", "control"],
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> dict:
    """Strictly verify a student's independent proof attempt on the paired variant problem."""
    from mat139_tutor.judge_and_augment import evaluate_proof_two_stage

    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    cleaned = (student_proof or "").strip()
    if not cleaned:
        resp: dict = {
            "is_rigorous": False,
            "first_error_step": 1,
            "feedback": (
                "Write out your complete proof attempt before submitting for verification."
                if is_en
                else "请先尝试写出你的完整证明步骤，再提交检查。"
            ),
        }
        if mode == "treatment":
            resp["patch_hint"] = item.if_then_patch.model_dump()
        return resp

    judge = evaluate_proof_two_stage(variant_problem, cleaned, student_draft="", llm=llm)
    if judge.is_rigorous:
        return {
            "is_rigorous": True,
            "first_error_step": None,
            "feedback": (
                "Excellent! Your independent proof on the transfer variant is completely rigorous—you have mastered this proof pattern."
                if is_en
                else "太棒了！你在变体迁移题上写出了严谨的证明，说明真正掌握了这一类题的思路。"
            ),
        }

    if is_en:
        step_msg = f" (around Step {judge.first_error_step})" if judge.first_error_step else ""
        reason = judge.error_reason or "Logical gap or missing mandatory hypothesis detected"
        safe_reason = reason.replace(variant_problem.reference_proof, "[reference proof hidden]")
        if mode == "treatment":
            return {
                "is_rigorous": False,
                "first_error_step": judge.first_error_step,
                "feedback": f"Needs one more rigor refinement{step_msg}: {safe_reason}. Revise using the If-Then patch below (no full solution spoiler).",
                "patch_hint": item.if_then_patch.model_dump(),
            }
        return {
            "is_rigorous": False,
            "first_error_step": judge.first_error_step,
            "feedback": f"Proof is not fully rigorous yet{step_msg}: {safe_reason}. Re-check all required hypotheses and proof steps.",
        }

    step_msg = f"（第 {judge.first_error_step} 步附近）" if judge.first_error_step else ""
    reason = judge.error_reason or "推导中存在逻辑缺口或遗漏关键前提"
    # Never spoil variant_problem.reference_proof inside feedback
    safe_reason = reason.replace(variant_problem.reference_proof, "[已隐藏参考证明]")
    if mode == "treatment":
        return {
            "is_rigorous": False,
            "first_error_step": judge.first_error_step,
            "feedback": f"还差一步严谨完善{step_msg}：{safe_reason}。先按下方补丁再改一下，不直接给答案。",
            "patch_hint": item.if_then_patch.model_dump(),
        }
    return {
        "is_rigorous": False,
        "first_error_step": judge.first_error_step,
        "feedback": f"证明尚未完全严谨{step_msg}：{safe_reason}。请重新核对所用前提条件与推导方向。",
    }


def build_patchbook(
    items: list[TeachingItem],
    *,
    unit_id: str | None = None,
    skill_category: str | None = None,
    lang: str = "zh",
) -> list[dict]:
    """Deduplicate personal If-Then patches into a printable cheat-sheet sorted by frequency."""
    skill_labels = get_meta_skill_categories(lang)
    filter_unit = (
        unit_id.strip()
        if isinstance(unit_id, str) and unit_id.strip() and unit_id.strip() != "all"
        else None
    )
    filter_skill = (
        skill_category.strip()
        if isinstance(skill_category, str)
        and skill_category.strip()
        and skill_category.strip() != "all"
        else None
    )
    grouped: dict[str, dict] = {}
    for item in items:
        p = item.if_then_patch
        item_unit = (item.unit_id or p.unit_id or "mat139_series").strip() or "mat139_series"
        item_skill = (p.skill_category or "general_proof_strategy").strip() or "general_proof_strategy"
        if filter_unit is not None and item_unit != filter_unit:
            continue
        if filter_skill is not None and item_skill != filter_skill:
            continue
        entry = grouped.get(p.patch_id)
        if entry is None:
            grouped[p.patch_id] = {
                "patch_id": p.patch_id,
                "trigger_when": p.trigger_when,
                "avoid_habit": p.avoid_habit,
                "do_instead": p.do_instead,
                "problem_ids": [item.problem_id],
                "count": 1,
                "skill_category": item_skill,
                "skill_label": skill_labels.get(item_skill, item_skill),
                "unit_ids": [item_unit],
            }
        else:
            if item.problem_id not in entry["problem_ids"]:
                entry["problem_ids"].append(item.problem_id)
            if item_unit not in entry["unit_ids"]:
                entry["unit_ids"].append(item_unit)
            entry["count"] += 1
    return sorted(grouped.values(), key=lambda x: (-x["count"], x["patch_id"]))
