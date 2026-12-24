from __future__ import annotations

import json
import re

from mat139_tutor.i18n import lang_prompt_instruction, normalize_lang
from mat139_tutor.llm_client import LLMClient
from mat139_tutor.schemas import (
    ProofProblem,
    RawTrace,
    ReadinessAttempt,
    StudentProfile,
    TraceEvent,
)


def _parse_duration_ms(payload: str) -> int:
    match = re.search(r"\d+", payload or "")
    return int(match.group(0)) if match else 0


def extract_hotspots(
    events: list[TraceEvent], pause_threshold_ms: int = 8000, max_hotspots: int = 3
) -> list[dict]:
    """Identify the most informative pauses, deletions, and canvas erasures."""
    scored: list[tuple[int, dict]] = []
    seen_peeks: set[str] = set()
    for ev in events:
        if ev.kind == "pause":
            duration = _parse_duration_ms(ev.payload)
            if duration >= pause_threshold_ms:
                scored.append(
                    (
                        duration,
                        {
                            "timestamp_ms": ev.timestamp_ms,
                            "kind": "pause",
                            "duration_ms": duration,
                            "summary": f"Paused for {duration / 1000:.1f}s at t={ev.timestamp_ms}ms",
                        },
                    )
                )
        elif ev.kind in ("delete", "canvas_erase"):
            text = ev.payload.strip()
            has_snapshot = bool(ev.snapshot_b64)
            weight = 15000 + len(text) * 200 + (3000 if has_snapshot else 0)
            scored.append(
                (
                    weight,
                    {
                        "timestamp_ms": ev.timestamp_ms,
                        "kind": ev.kind,
                        "deleted_text": text,
                        "has_snapshot": has_snapshot,
                        "summary": f"{ev.kind} at t={ev.timestamp_ms}ms: {text[:80]}",
                    },
                )
            )
        elif ev.kind == "theorem_peek":
            card_id = ev.payload.strip()
            if card_id and card_id not in seen_peeks:
                seen_peeks.add(card_id)
                scored.append(
                    (
                        12000,
                        {
                            "timestamp_ms": ev.timestamp_ms,
                            "kind": "theorem_peek",
                            "card_id": card_id,
                            "summary": f"Peeked at theorem card '{card_id}' at t={ev.timestamp_ms}ms",
                        },
                    )
                )
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:max_hotspots]]


def transcribe_scratchpad_image(
    problem: ProofProblem,
    image_data_url: str,
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> dict:
    """Use a vision-capable LLM to transcribe handwritten math drafts and crossed-out attempts."""
    resolved_lang = normalize_lang(lang, default="zh")
    checks_text = "; ".join(problem.mandatory_checks) if problem.mandatory_checks else "none specified"
    system_prompt = (
        f"You are a university mathematics proof scratchpad vision transcriber specializing in {problem.domain}. "
        "Transcribe handwritten equations, logical steps, and definitions into clean LaTeX/text, and explicitly list any "
        "crossed-out attempts, arrows, or erasures that reveal rejected thoughts. "
        f"{lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"transcription": str, "crossed_out_notes": [str], "hesitation_clues": [str]}.'
    )
    user_prompt = (
        f"Domain: {problem.domain}\n"
        f"Problem ({problem.problem_id} - {problem.title}): {problem.latex_statement}\n"
        f"Mandatory checks to watch for: {checks_text}\n"
        "Transcribe the student's scratchpad image faithfully, including crossed-out work."
    )
    raw = llm.complete_vision_json(image_data_url, system_prompt, user_prompt)
    return {
        "transcription": str(raw.get("transcription", "")).strip(),
        "crossed_out_notes": [str(x) for x in raw.get("crossed_out_notes", []) if str(x).strip()],
        "hesitation_clues": [str(x) for x in raw.get("hesitation_clues", []) if str(x).strip()],
    }


def generate_cued_recall_questions(
    problem: ProofProblem,
    draft: str,
    events: list[TraceEvent],
    llm: LLMClient,
    crossed_out_notes: list[str] | None = None,
    *,
    lang: str = "zh",
) -> list[str]:
    """Layer 2: Generate 1-3 cued recall questions from hotspots, with empty-draft fallback."""
    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    hotspots = extract_hotspots(events)
    cleaned_draft = (draft or "").strip()
    crossed = [c for c in (crossed_out_notes or []) if c.strip()]

    if not cleaned_draft and not hotspots and not crossed:
        if is_en:
            return [
                "When you first saw this proof problem, what intuition, definition, or opening step came to mind?",
                "What made it hardest to start writing (e.g., which definition to unfold, which proof method to choose, or checking a hypothesis)?",
            ]
        return [
            "看到这道证明题的第一眼，你脑子里最先闪过的直觉、定义或想试的第一步是什么？",
            "是什么地方让你觉得第一步下不去笔（比如不确定从哪条定义展开、如何选证明方法，还是卡在某个前提条件）？",
        ]

    system_prompt = (
        f"You are conducting retrospective cued recall for a university mathematics student working on a {problem.domain} proof. "
        "Ask 1 to 3 concise, non-judgmental questions about their pauses, deletions, theorem peeks, or crossed-out work "
        f"to surface unspoken thoughts. {lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"questions": [str]}.'
    )
    user_prompt = json.dumps(
        {
            "lang": resolved_lang,
            "domain": problem.domain,
            "title": problem.title,
            "problem": problem.latex_statement,
            "assumptions": problem.assumptions,
            "goal": problem.goal,
            "valid_strategies": problem.valid_strategies,
            "mandatory_checks": problem.mandatory_checks,
            "common_misconceptions": problem.common_misconceptions,
            "skill_category": problem.skill_category,
            "draft": cleaned_draft,
            "hotspots": hotspots,
            "crossed_out_notes": crossed,
        },
        ensure_ascii=False,
    )
    try:
        raw = llm.complete_json("fast", system_prompt, user_prompt)
        questions = [str(q).strip() for q in raw.get("questions", []) if str(q).strip()]
    except Exception:  # noqa: BLE001
        questions = []
    if not questions:
        if is_en:
            return [
                "When you first read this proof problem, what definition, theorem, or opening step came to mind?",
                "Where you paused or edited, which logical step or hypothesis felt uncertain?",
            ]
        return [
            "看到这道证明题的第一眼，你脑子里最先闪过的直觉、定义或想试的第一步是什么？",
            "你刚才卡住或涂改的地方，当时是觉得哪一步推导或前提走不通？",
        ]
    return questions[:3]


def generate_micro_probes(
    problem: ProofProblem,
    draft: str,
    llm: LLMClient,
    *,
    lang: str = "zh",
) -> list[dict]:
    """Layer 3: Generate 1-2 diagnostic multiple-choice micro-probes to surface tacit assumptions."""
    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    cleaned_draft = (draft or "").strip()
    if not cleaned_draft:
        methods = problem.proof_methods or problem.valid_strategies
        if is_en:
            fourth_option = (
                f"Try candidate strategy first: {', '.join(methods[:2])}"
                if methods
                else "Test a concrete small example to build the proof skeleton"
            )
            return [
                {
                    "probe_id": f"{problem.problem_id}_init_probe",
                    "question": f"If you had to pick one opening move to test on this {problem.domain} proof, which would you try first?",
                    "options": [
                        "Unfold every given definition, variable domain, and target goal step by step",
                        "Look for a theorem to apply and explicitly verify all of its hypotheses first",
                        "Try a structured proof tactic such as contradiction, contrapositive, or induction",
                        fourth_option,
                    ],
                }
            ]
        fourth_option = (
            f"优先尝试候选思路：{', '.join(methods[:2])}"
            if methods
            else "先用具体小例子验证直觉并构造证明骨架"
        )
        return [
            {
                "probe_id": f"{problem.problem_id}_init_probe",
                "question": f"如果必须选一个起步方向来试探这道 {problem.domain} 证明题，你直觉上会先试哪一个？",
                "options": [
                    "先逐条展开已知定义、变量作用域和待证目标",
                    "寻找可直接套用的定理，并先核验它的全部前提条件",
                    "尝试反证法、逆否命题或数学归纳等结构化策略",
                    fourth_option,
                ],
            }
        ]

    system_prompt = (
        f"You are generating 1 to 2 short diagnostic micro-probe multiple-choice questions for a {problem.domain} proof attempt. "
        "Design counterfactual or next-step recognition probes that reveal hidden assumptions, quantifier confusion, "
        f"missing hypotheses, or preferred proof heuristics. {lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"probes": [{"probe_id": str, "question": str, "options": [str]}]}.'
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
            "student_draft": cleaned_draft,
        },
        ensure_ascii=False,
    )
    try:
        raw = llm.complete_json("fast", system_prompt, user_prompt)
        probes = raw.get("probes", [])
    except Exception:  # noqa: BLE001
        probes = []
    if not isinstance(probes, list):
        probes = []
    valid: list[dict] = []
    for idx, probe in enumerate(probes):
        if isinstance(probe, dict) and probe.get("question") and len(probe.get("options", [])) >= 2:
            valid.append(
                {
                    "probe_id": str(probe.get("probe_id") or f"probe_{idx + 1}"),
                    "question": str(probe["question"]),
                    "options": [str(o) for o in probe["options"]],
                }
            )
    if not valid:
        if is_en:
            return [
                {
                    "probe_id": f"{problem.problem_id}_fallback_probe",
                    "question": "Building on your current draft, which check would you rather inspect first?",
                    "options": [
                        "Verify the mandatory hypotheses, quantifier order, and edge cases of your definitions/theorems",
                        "Switch to an alternative proof method or decompose the target claim differently",
                    ],
                }
            ]
        return [
            {
                "probe_id": f"{problem.problem_id}_fallback_probe",
                "question": "在当前草稿基础上，你直觉上更愿意先检查哪一件事？",
                "options": [
                    "检查所用定义或定理的硬前提、量词顺序与边界情形",
                    "换一种证明方法或重新拆解待证目标",
                ],
            }
        ]
    return valid[:2]


def distill_student_profile(
    student_id: str,
    traces: list[RawTrace],
    llm: LLMClient,
    readiness: ReadinessAttempt | None = None,
    *,
    lang: str = "zh",
) -> StudentProfile:
    """Distill a structured StudentProfile from 3-10 rich student traces and readiness signals."""
    resolved_lang = normalize_lang(lang, default="zh")
    system_prompt = (
        "You are an expert cognitive modeler creating a Student Profile from a small sample (3-10 problems) "
        "of university mathematics proof attempts across domains, including pause/deletion/theorem_peek hotspots, "
        f"readiness diagnostic blindspots, cued recall, and micro-probes. {lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"dominant_intuitions": [str], "common_blindspots": [str], '
        '"preferred_tone": str, "summary": str}.'
    )
    condensed = [
        {
            "problem_id": t.problem_id,
            "draft": t.draft_text or t.ocr_transcription or "",
            "crossed_out": t.crossed_out_notes,
            "hotspots": extract_hotspots(t.events),
            "cued_recall": [qa.model_dump() for qa in t.cued_recall],
            "micro_probes": [mp.model_dump() for mp in t.micro_probes],
        }
        for t in traces
    ]
    payload: dict = {"lang": resolved_lang, "student_id": student_id, "traces": condensed}
    if readiness is not None:
        payload["readiness_baseline"] = readiness.model_dump()
    raw = llm.complete_json("strong", system_prompt, json.dumps(payload, ensure_ascii=False))
    blindspots = [str(x) for x in (raw.get("common_blindspots") or []) if str(x).strip()]
    if readiness is not None:
        for tag in readiness.detected_blindspots:
            if tag not in blindspots:
                blindspots.append(tag)
    return StudentProfile(
        student_id=student_id,
        dominant_intuitions=[str(x) for x in (raw.get("dominant_intuitions") or []) if str(x).strip()],
        common_blindspots=blindspots,
        preferred_tone=str(raw.get("preferred_tone") or "step-by-step"),
        summary=str(raw.get("summary") or ""),
        sample_count=len(traces),
    )
