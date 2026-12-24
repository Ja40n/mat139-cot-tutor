from __future__ import annotations

import json

from mat139_tutor.capture_service import extract_hotspots
from mat139_tutor.i18n import normalize_lang
from mat139_tutor.llm_client import parse_json_payload
from mat139_tutor.schemas import (
    IfThenPatch,
    META_SKILL_CATEGORIES,
    ProofProblem,
    RawTrace,
    ReadinessAttempt,
    StudentProfile,
    TeachingItem,
)
from mat139_tutor.teaching_service import _normalize_diff_steps, _resolve_skill_category


def build_byo_profile_prompt(
    student_id: str,
    traces: list[RawTrace],
    readiness: ReadinessAttempt | None = None,
    *,
    domains: list[str] | None = None,
    lang: str = "zh",
) -> str:
    """Build a copy-pasteable prompt for ChatGPT/Gemini web apps to distill a StudentProfile JSON."""
    is_en = normalize_lang(lang, default="zh") == "en"
    condensed = [
        {
            "problem_id": t.problem_id,
            "draft": "\n".join(
                p for p in [t.draft_text.strip(), (t.ocr_transcription or "").strip()] if p
            ),
            "crossed_out_notes": t.crossed_out_notes,
            "hotspots": extract_hotspots(t.events),
            "cued_recall": [qa.model_dump() for qa in t.cued_recall],
            "micro_probes": [mp.model_dump() for mp in t.micro_probes],
        }
        for t in traces
    ]
    data_block: dict = {"traces": condensed}
    if readiness is not None:
        data_block["readiness_baseline"] = readiness.model_dump()
    clean_domains = [d.strip() for d in (domains or []) if d and d.strip()]
    if is_en:
        domain_note = f" (covering: {', '.join(clean_domains)})" if clean_domains else ""
        return (
            f"You are a cognitive modeler specializing in university mathematics proofs{domain_note}.\n"
            "From this small sample of student drafts, pause/deletion/theorem-peek hotspots, readiness blindspots, "
            "cued recall answers, and micro-probes, distill their genuine thinking habits and hidden blindspots, and "
            "**return ONLY one valid JSON object**:\n\n"
            "Output JSON format:\n"
            '{\n'
            '  "dominant_intuitions": ["opening intuition 1", "opening intuition 2"],\n'
            '  "common_blindspots": ["recurring blindspot 1", "recurring blindspot 2"],\n'
            '  "preferred_tone": "concise_intuitive",\n'
            '  "summary": "2-3 sentences summarizing how this student typically approaches math proofs"\n'
            '}\n\n'
            f"Student ID: {student_id}\n"
            "Raw Captured Data:\n"
            + json.dumps(data_block, ensure_ascii=False, indent=2)
        )
    domain_note = f"（涉及分支：{', '.join(clean_domains)}）" if clean_domains else ""
    return (
        f"你是一位大学数学证明认知分析专家{domain_note}。\n"
        "请根据下面这位学生极小样本的做题草稿、停顿/涂改/翻定理卡热点、热身诊断盲区、卡点追问和诊断微探针，"
        "提炼他最真实的思考习惯与隐性盲区，并**仅返回一个合法的 JSON 对象**：\n\n"
        "输出 JSON 格式：\n"
        '{\n'
        '  "dominant_intuitions": ["常用起手直觉1", "常用起手直觉2"],\n'
        '  "common_blindspots": ["常见思维盲区1", "常见思维盲区2"],\n'
        '  "preferred_tone": "concise_intuitive",\n'
        '  "summary": "两三句话概括这个学生做数学证明的典型思考路径"\n'
        '}\n\n'
        f"学生 ID: {student_id}\n"
        "原始采集数据：\n"
        + json.dumps(data_block, ensure_ascii=False, indent=2)
    )


def _coerce_str_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    return []


def import_byo_profile_json(student_id: str, raw_json_text: str, sample_count: int) -> StudentProfile:
    raw = parse_json_payload(raw_json_text)
    return StudentProfile(
        student_id=student_id,
        dominant_intuitions=_coerce_str_list(raw.get("dominant_intuitions")),
        common_blindspots=_coerce_str_list(raw.get("common_blindspots")),
        preferred_tone=str(raw.get("preferred_tone") or "step-by-step").strip(),
        summary=str(raw.get("summary") or "").strip(),
        sample_count=sample_count,
    )


def build_byo_teaching_prompt(
    problem: ProofProblem,
    variant: ProofProblem,
    student_draft: str,
    profile: StudentProfile,
    *,
    lang: str = "zh",
) -> str:
    """Build a copy-pasteable prompt for ChatGPT/Gemini web apps to produce a minimal-edit TeachingItem JSON."""
    is_en = normalize_lang(lang, default="zh") == "en"
    payload = {
        "problem_id": problem.problem_id,
        "domain": problem.domain,
        "title": problem.title,
        "latex_statement": problem.latex_statement,
        "assumptions": problem.assumptions,
        "goal": problem.goal,
        "proof_methods": problem.proof_methods or problem.valid_strategies,
        "valid_strategies": problem.valid_strategies,
        "mandatory_checks": problem.mandatory_checks,
        "common_misconceptions": problem.common_misconceptions,
        "skill_category": problem.skill_category or "general_proof_strategy",
        "reference_proof": problem.reference_proof,
        "student_profile": profile.model_dump(),
        "student_draft": student_draft,
        "paired_variant_id": variant.problem_id,
    }
    allowed_skills = ", ".join(META_SKILL_CATEGORIES.keys())
    if is_en:
        return (
            f"You are a {problem.domain} university mathematics proof mentor. Multiple valid proof paths exist. "
            "Starting from the student's draft and cognitive profile, find the **minimal-edit** rigorous reasoning chain "
            "that preserves their opening intuition while explicitly verifying every mandatory check, quantifier order, "
            "and logical justification (zero fallacies). Highlight ONLY 1–2 `minimal_edit` pivots and **return ONLY one valid JSON object**:\n\n"
            "Output JSON format:\n"
            '{\n'
            '  "master_cot": "Rigorous chain of thought aligned to the student intuition",\n'
            '  "thinking_diff": [\n'
            '    {"step_index": 1, "kind": "keep", "student_segment": "...", "master_segment": "...", "rationale": "..."},\n'
            '    {"step_index": 2, "kind": "minimal_edit", "student_segment": "...", "master_segment": "...", "rationale": "..."}\n'
            '  ],\n'
            '  "if_then_patch": {\n'
            '    "patch_id": "patch_xxx",\n'
            '    "trigger_when": "When encountering...",\n'
            '    "avoid_habit": "Do not rush into...",\n'
            '    "do_instead": "Instead...",\n'
            f'    "skill_category": "optional, one of {allowed_skills}"\n'
            '  },\n'
            '  "think_column": ["Intuition step 1", "Intuition step 2"],\n'
            '  "formal_column": ["Formal exam-ready step 1", "Formal exam-ready step 2"],\n'
            '  "cloze_prompt": "Short cloze question masking the key pivot step",\n'
            '  "cloze_expected_concept": "Expected strategy and mandatory hypothesis"\n'
            '}\n\n'
            "Problem & Student Context:\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )
    return (
        f"你是一位 {problem.domain} 大学数学证明导师。同一道证明题存在多种高手思路，"
        "请从该学生的原草稿和思维画像出发，找到**改动他原有思考方式幅度最小**、"
        "同时**每一步都严格严谨无伪证（必须显式核验题目全部必检前提、量词顺序与推导依据）**的完整思维链，"
        "并仅高亮 1–2 个关键最小改动转折步。请**仅返回一个合法 JSON 对象**：\n\n"
        "输出 JSON 格式：\n"
        '{\n'
        '  "master_cot": "顺着学生原直觉展开的完整严谨思考链",\n'
        '  "thinking_diff": [\n'
        '    {"step_index": 1, "kind": "keep", "student_segment": "...", "master_segment": "...", "rationale": "..."},\n'
        '    {"step_index": 2, "kind": "minimal_edit", "student_segment": "...", "master_segment": "...", "rationale": "..."}\n'
        '  ],\n'
        '  "if_then_patch": {\n'
        '    "patch_id": "patch_xxx",\n'
        '    "trigger_when": "当遇到……时",\n'
        '    "avoid_habit": "别急着……",\n'
        '    "do_instead": "改为……",\n'
        f'    "skill_category": "可选，取值自 {allowed_skills}"\n'
        '  },\n'
        '  "think_column": ["思考步1", "思考步2"],\n'
        '  "formal_column": ["考场规范书写步1", "考场规范书写步2"],\n'
        '  "cloze_prompt": "遮罩关键转折步的反问",\n'
        '  "cloze_expected_concept": "期望命中的关键证明方法与前提"\n'
        '}\n\n'
        "题目与学生上下文：\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def import_byo_teaching_json(
    raw_json_text: str,
    problem: ProofProblem,
    variant: ProofProblem,
    student_draft: str,
    *,
    lang: str = "zh",
) -> TeachingItem:
    """Parse pasted JSON from external ChatGPT/Gemini web apps into a validated TeachingItem."""
    is_en = normalize_lang(lang, default="zh") == "en"
    raw = parse_json_payload(raw_json_text)
    master_cot = str(raw.get("master_cot") or "").strip() or problem.reference_proof
    diff_steps = _normalize_diff_steps(raw.get("thinking_diff"), student_draft, master_cot)

    raw_patch = raw.get("if_then_patch")
    if not isinstance(raw_patch, dict):
        raw_patch = {}
    patch = IfThenPatch(
        patch_id=str(raw_patch.get("patch_id") or f"patch_{problem.patch_family or problem.problem_id}"),
        trigger_when=str(
            raw_patch.get("trigger_when")
            or (
                f"When solving {problem.domain} proofs similar to {problem.title}"
                if is_en
                else f"遇到 {problem.domain} 中类似 {problem.title} 的证明题时"
            )
        ),
        avoid_habit=str(
            raw_patch.get("avoid_habit")
            or (
                "Skipping definition unfolding, omitting hypotheses, or invoking an unproven converse"
                if is_en
                else "跳过定义展开、遗漏关键前提核验或引入未证明的逆命题"
            )
        ),
        do_instead=str(
            raw_patch.get("do_instead")
            or (
                f"Use {', '.join(problem.valid_strategies)} and verify every mandatory hypothesis"
                if is_en
                else f"改用 {', '.join(problem.valid_strategies)} 并显式核验必检前提"
            )
        ),
        skill_category=_resolve_skill_category(raw_patch.get("skill_category"), problem),
        unit_id=problem.unit_id,
    )
    think_col = _coerce_str_list(raw.get("think_column")) or [
        line for line in master_cot.splitlines() if line.strip()
    ]
    formal_col = _coerce_str_list(raw.get("formal_column")) or [problem.reference_proof]
    return TeachingItem(
        item_id=f"item_{problem.problem_id}",
        problem_id=problem.problem_id,
        variant_problem_id=variant.problem_id,
        student_draft=student_draft,
        master_cot=master_cot,
        thinking_diff=diff_steps,
        if_then_patch=patch,
        think_column=think_col,
        formal_column=formal_col,
        formal_proof=problem.reference_proof,
        cloze_prompt=str(
            raw.get("cloze_prompt")
            or ("Fill in the key pivot step in your own words:" if is_en else "请用自己的话补全关键转折步：")
        ),
        cloze_expected_concept=str(
            raw.get("cloze_expected_concept") or ", ".join(problem.valid_strategies)
        ),
        unit_id=problem.unit_id,
        domain=problem.domain,
        reference_status=problem.reference_status,
    )
