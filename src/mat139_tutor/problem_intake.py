from __future__ import annotations

import json
import re
import uuid

from mat139_tutor.i18n import lang_prompt_instruction, normalize_lang
from mat139_tutor.llm_client import LLMClient, parse_bool_strict, parse_json_payload
from mat139_tutor.schemas import META_SKILL_CATEGORIES, PrerequisiteCard, ProofProblem, WorkedExample

_VALID_CARD_KINDS = {"definition", "theorem", "technique", "benchmark"}
_ALPHA_OR_CJK_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")
_STRAY_AFTER_DOLLAR = set(" \t\r\n.,;:!?)]}。，；：！？、")


class InvalidProblemInputError(ValueError):
    """Raised when user-supplied problem intake input is empty or not a valid proof proposition."""


def sanitize_balanced_latex(text: str) -> str:
    """Ensure unescaped '$' count is even by removing a stray or trailing dangling '$'."""
    if not text:
        return ""
    value = str(text)
    unescaped_positions: list[int] = []
    backslashes = 0
    for idx, ch in enumerate(value):
        if ch == "\\":
            backslashes += 1
            continue
        if ch == "$" and backslashes % 2 == 0:
            unescaped_positions.append(idx)
        backslashes = 0
    if len(unescaped_positions) % 2 == 1:
        drop_idx = unescaped_positions[-1]
        for pair_start in range(0, len(unescaped_positions), 2):
            pos = unescaped_positions[pair_start]
            next_ch = value[pos + 1] if pos + 1 < len(value) else ""
            if not next_ch or next_ch in _STRAY_AFTER_DOLLAR:
                drop_idx = pos
                break
        return value[:drop_idx] + value[drop_idx + 1 :]
    return value


def _validate_latex_statement(latex_statement: str) -> str:
    cleaned = (latex_statement or "").strip()
    if len(cleaned) < 6:
        raise InvalidProblemInputError("题目内容过短，请输入至少 6 个字符的完整数学证明命题。")
    if not _ALPHA_OR_CJK_RE.search(cleaned):
        raise InvalidProblemInputError("未检测到有效的数学命题文本（需包含字母或中文陈述）。")
    compact = re.sub(r"\s+", "", cleaned).lower()
    if len(set(compact)) < 3:
        raise InvalidProblemInputError("输入内容缺乏有效的数学命题结构。")
    return sanitize_balanced_latex(cleaned)


def _coerce_clean_str(value: object, fallback: str = "") -> str:
    if value is None or isinstance(value, (bool, dict, list)):
        return fallback
    cleaned = str(value).strip()
    return cleaned if cleaned else fallback


def _coerce_latex_str(value: object, fallback: str = "") -> str:
    return sanitize_balanced_latex(_coerce_clean_str(value, fallback))


def _coerce_str_list(value: object, *, sanitize_latex: bool = False) -> list[str]:
    items: list[str] = []
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            items.append(sanitize_balanced_latex(cleaned) if sanitize_latex else cleaned)
        return items
    if isinstance(value, list):
        for entry in value:
            if entry is None or isinstance(entry, (bool, dict, list)):
                continue
            cleaned = str(entry).strip()
            if cleaned:
                items.append(sanitize_balanced_latex(cleaned) if sanitize_latex else cleaned)
    return items


def _normalize_skill_category(raw_category: object) -> str:
    candidate = _coerce_clean_str(raw_category)
    if candidate in META_SKILL_CATEGORIES:
        return candidate
    return "general_proof_strategy"


def _normalize_mandatory_checks(raw_checks: object, domain: str, *, lang: str = "zh") -> list[str]:
    is_en = normalize_lang(lang, default="zh") == "en"
    checks = _coerce_str_list(raw_checks, sanitize_latex=True)
    defaults = (
        [
            f"Explicitly list and verify every assumption and theorem hypothesis in {domain}",
            "Justify every step with a definition, theorem, or equivalence and conclude clearly",
        ]
        if is_en
        else [
            f"显式列出并核验 {domain} 题设与所用定义/定理的全部硬前提",
            "每一步推导均说明依据（定义、引理或等价变形），并完整收束到待证结论",
        ]
    )
    for fallback in defaults:
        if len(checks) >= 2:
            break
        if fallback not in checks:
            checks.append(fallback)
    return checks


def _normalize_prereq_cards(
    raw_cards: object,
    domain: str,
    title: str,
    assumptions: list[str],
    goal: str,
    *,
    lang: str = "zh",
) -> list[PrerequisiteCard]:
    is_en = normalize_lang(lang, default="zh") == "en"
    cards: list[PrerequisiteCard] = []
    seen_ids: set[str] = set()
    iterable = raw_cards if isinstance(raw_cards, list) else []
    for idx, entry in enumerate(iterable, start=1):
        if not isinstance(entry, dict):
            continue
        card_title = _coerce_clean_str(
            entry.get("title"),
            f"{domain} Prerequisite {idx}" if is_en else f"{domain} 前置概念 {idx}",
        )
        stmt = _coerce_latex_str(entry.get("statement_latex"))
        if not stmt:
            continue
        kind_raw = _coerce_clean_str(entry.get("kind"), "theorem").lower()
        kind = kind_raw if kind_raw in _VALID_CARD_KINDS else "theorem"
        base_id = _coerce_clean_str(entry.get("card_id"), f"prereq_{idx}")
        base_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", base_id).strip("_") or f"prereq_{idx}"
        card_id = base_id
        suffix = 2
        while card_id in seen_ids:
            card_id = f"{base_id}_{suffix}"
            suffix += 1
        seen_ids.add(card_id)
        cards.append(
            PrerequisiteCard(
                card_id=card_id,
                title=card_title,
                kind=kind,  # type: ignore[arg-type]
                statement_latex=stmt,
                when_to_use=_coerce_latex_str(entry.get("when_to_use")),
                mandatory_hypotheses=_coerce_str_list(entry.get("mandatory_hypotheses"), sanitize_latex=True),
                common_trap=_coerce_latex_str(entry.get("common_trap")),
            )
        )

    fallback_specs = (
        [
            PrerequisiteCard(
                card_id="prereq_core_definition",
                title=f"{title or domain} Core Definitions",
                kind="definition",
                statement_latex=sanitize_balanced_latex(
                    "; ".join(assumptions[:2])
                    if assumptions
                    else f"Explicitly unfold the core {domain} definitions and quantifier scopes."
                ),
                when_to_use="At the start of a proof when translating assumptions and the target goal",
                mandatory_hypotheses=["State the domain and quantifier order of every variable"],
                common_trap="Jumping to conclusions without unfolding key definitions",
            ),
            PrerequisiteCard(
                card_id="prereq_rigor_check",
                title=f"{domain} Hypothesis Verification",
                kind="technique",
                statement_latex=sanitize_balanced_latex(
                    f"Goal: {goal}"
                    if goal
                    else "Before citing any theorem or equivalence, check every hypothesis and edge case."
                ),
                when_to_use="When verifying critical logical steps before finishing a proof",
                mandatory_hypotheses=["Check for circular reasoning or unproven converses"],
                common_trap="Omitting boundary cases, variable domains, or theorem hypotheses",
            ),
        ]
        if is_en
        else [
            PrerequisiteCard(
                card_id="prereq_core_definition",
                title=f"{title or domain} 核心定义与对象",
                kind="definition",
                statement_latex=sanitize_balanced_latex(
                    "；".join(assumptions[:2]) if assumptions else f"明确展开 {domain} 中命题涉及的核心定义与量词范围。"
                ),
                when_to_use="起手翻译已知条件与待证目标时",
                mandatory_hypotheses=["先明确每个变量的取值集合与量词顺序"],
                common_trap="未展开定义就直接凭直觉跳结论",
            ),
            PrerequisiteCard(
                card_id="prereq_rigor_check",
                title=f"{domain} 证明前提核验",
                kind="technique",
                statement_latex=sanitize_balanced_latex(
                    f"证明目标：{goal}" if goal else "引用定理或等价转换前，逐条核对适用前提与边界情形。"
                ),
                when_to_use="完成关键推导步并检查严谨性时",
                mandatory_hypotheses=["确认不存在循环论证或隐含逆命题误用"],
                common_trap="遗漏边界情形、作用域或定理硬前提",
            ),
        ]
    )
    for fb in fallback_specs:
        if len(cards) >= 2:
            break
        cid = fb.card_id
        suffix = 2
        while cid in seen_ids:
            cid = f"{fb.card_id}_{suffix}"
            suffix += 1
        seen_ids.add(cid)
        cards.append(fb.model_copy(update={"card_id": cid}))
    return cards


def _slugify_id_part(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (value or "").lower()).strip("_")
    return slug[:48] or fallback


def _normalize_worked_examples(
    raw_examples: object,
    domain: str,
    title: str,
    proof_methods: list[str],
    mandatory_checks: list[str],
    *,
    lang: str = "zh",
) -> list[WorkedExample]:
    is_en = normalize_lang(lang, default="zh") == "en"
    examples: list[WorkedExample] = []
    iterable = raw_examples if isinstance(raw_examples, list) else []
    for idx, entry in enumerate(iterable, start=1):
        if not isinstance(entry, dict):
            continue
        ex_title = _coerce_clean_str(
            entry.get("title"),
            f"Worked Example {idx}" if is_en else f"例题 {idx}",
        )
        ex_stmt = _coerce_latex_str(entry.get("statement_latex"))
        ex_idea = _coerce_latex_str(entry.get("key_idea"))
        ex_proof = _coerce_latex_str(entry.get("short_proof"))
        if not ex_stmt or not ex_proof:
            continue
        default_idea = (
            f"Verify all hypotheses first, then develop the proof using {', '.join(proof_methods[:2])}."
            if is_en
            else f"先明确前提，再用 {', '.join(proof_methods[:2])} 展开推导。"
        )
        examples.append(
            WorkedExample(
                title=ex_title,
                title_en=ex_title if is_en else "",
                statement_latex=ex_stmt,
                key_idea=ex_idea or default_idea,
                key_idea_en=(ex_idea or default_idea) if is_en else "",
                short_proof=ex_proof,
            )
        )
        if len(examples) >= 3:
            break

    primary_method = proof_methods[0] if proof_methods else "direct_proof"
    primary_check = (
        mandatory_checks[0]
        if mandatory_checks
        else ("explicitly state and verify all hypotheses" if is_en else "先显式写出并验证题设前提")
    )
    fallbacks = (
        [
            WorkedExample(
                title=f"{domain} Starter Example 1 (Core Structure)",
                title_en=f"{domain} Starter Example 1 (Core Structure)",
                statement_latex=sanitize_balanced_latex(
                    f"Simplified prototype (matching {title}): prove the core claim under basic parameters using `{primary_method}`."
                ),
                key_idea=sanitize_balanced_latex(f"Unfold definitions first and explicitly verify: {primary_check}."),
                key_idea_en=sanitize_balanced_latex(f"Unfold definitions first and explicitly verify: {primary_check}."),
                short_proof=sanitize_balanced_latex(
                    f"Step 1: List the hypotheses and verify {primary_check}. "
                    f"Step 2: Apply `{primary_method}` to unfold the algebraic/logical structure. "
                    "Step 3: Conclude the target statement cleanly."
                ),
            ),
            WorkedExample(
                title=f"{domain} Follow-Up Example 2 (Edge-Case Guard)",
                title_en=f"{domain} Follow-Up Example 2 (Edge-Case Guard)",
                statement_latex=sanitize_balanced_latex(
                    f"Boundary-case analogue (matching {title}): prove the claim holds after checking variable domains and edge cases."
                ),
                key_idea="Check boundary cases (equality, zero, or starting index) separately to avoid logical gaps.",
                key_idea_en="Check boundary cases (equality, zero, or starting index) separately to avoid logical gaps.",
                short_proof=sanitize_balanced_latex(
                    "Step 1: Check variable domains and boundary cases against the theorem hypotheses. "
                    f"Step 2: Complete the general case using `{primary_method}`. "
                    "Step 3: Combine all cases to conclude rigorously."
                ),
            ),
        ]
        if is_en
        else [
            WorkedExample(
                title=f"{domain} 入门例题 1（核心结构）",
                statement_latex=sanitize_balanced_latex(
                    f"简化情形（对应《{title}》）：在基础参数下，按 `{primary_method}` 证明核心命题成立。"
                ),
                key_idea=sanitize_balanced_latex(f"先展开定义与题设，重点核验：{primary_check}。"),
                short_proof=sanitize_balanced_latex(
                    f"第一步：列出题设条件并核验 {primary_check}。"
                    f"第二步：运用 `{primary_method}` 逐步展开代数/逻辑关系。"
                    "第三步：收束到待证目标，完成基础情形证明。"
                ),
            ),
            WorkedExample(
                title=f"{domain} 进阶例题 2（边界与反例防坑）",
                statement_latex=sanitize_balanced_latex(
                    f"带边界条件的同类命题（对应《{title}》）：证明在显式补全作用域与边界情形后结论仍严格成立。"
                ),
                key_idea="把容易遗漏的边界情形（如等号、零元或起始下标）单独检查，避免跳步。",
                short_proof=sanitize_balanced_latex(
                    "第一步：先检查变量定义域与边界值是否满足定理前提。"
                    f"第二步：在一般情形下按 `{primary_method}` 完成主干推导。"
                    "第三步：合并边界与一般情形，严谨得出结论。"
                ),
            ),
        ]
    )
    for fb in fallbacks:
        if len(examples) >= 2:
            break
        examples.append(fb)
    return examples


def _assemble_core_and_variant(
    raw: dict,
    statement: str,
    *,
    final_reference_proof: str,
    reference_status: str,
    critic_warnings: list[str],
    domain_hint: str = "",
    title_hint: str = "",
    unit_id: str = "custom_intake",
    created_by_student_id: str | None = None,
    lang: str = "zh",
) -> tuple[ProofProblem, ProofProblem]:
    is_en = normalize_lang(lang, default="zh") == "en"
    clean_statement = sanitize_balanced_latex(statement)
    domain = _coerce_clean_str(raw.get("domain"), domain_hint.strip() or "General Mathematics")
    title = _coerce_clean_str(
        raw.get("title"),
        title_hint.strip() or (f"{domain} Custom Proof" if is_en else f"{domain} 自定义证明"),
    )
    answer_type = _coerce_clean_str(raw.get("answer_type"), "proof")
    assumptions = _coerce_str_list(raw.get("assumptions"), sanitize_latex=True)
    goal = _coerce_latex_str(raw.get("goal"))
    proof_methods = _coerce_str_list(raw.get("proof_methods"), sanitize_latex=True)
    valid_strategies = _coerce_str_list(raw.get("valid_strategies"), sanitize_latex=True)
    if not valid_strategies:
        valid_strategies = list(proof_methods) if proof_methods else ["direct_proof"]
    if not proof_methods:
        proof_methods = list(valid_strategies)
    mandatory_checks = _normalize_mandatory_checks(raw.get("mandatory_checks"), domain, lang=lang)
    common_misconceptions = _coerce_str_list(raw.get("common_misconceptions"), sanitize_latex=True)
    skill_category = _normalize_skill_category(raw.get("skill_category"))
    patch_family = _coerce_clean_str(raw.get("patch_family")) or _slugify_id_part(skill_category, "custom_proof")
    prereq_cards = _normalize_prereq_cards(
        raw.get("prerequisite_cards"), domain, title, assumptions, goal, lang=lang
    )
    worked_examples = _normalize_worked_examples(
        raw.get("worked_examples"), domain, title, proof_methods, mandatory_checks, lang=lang
    )
    core_ref = sanitize_balanced_latex(final_reference_proof)
    if not core_ref:
        core_ref = sanitize_balanced_latex(
            f"Draft reference proof: combine the given assumptions with {', '.join(proof_methods)} to conclude."
            if is_en
            else f"待核验参考证明：结合已知条件与 {', '.join(proof_methods)} 完成推导。"
        )
    safe_warnings = [sanitize_balanced_latex(w) for w in critic_warnings if str(w).strip()]

    slug = uuid.uuid4().hex[:8]
    core_id = f"custom_{slug}_core"
    var_id = f"custom_{slug}_var"

    raw_variant = raw.get("variant") if isinstance(raw.get("variant"), dict) else {}
    var_title = _coerce_clean_str(
        raw_variant.get("title"),
        f"{title} (Transfer Variant)" if is_en else f"{title}（配对变体）",
    )
    var_statement = _coerce_latex_str(
        raw_variant.get("latex_statement"),
        f"{clean_statement} (Prove an isomorphic transfer variant.)"
        if is_en
        else f"{clean_statement}（请尝试同类变体证明）",
    )
    var_assumptions = _coerce_str_list(raw_variant.get("assumptions"), sanitize_latex=True) or list(assumptions)
    var_goal = _coerce_latex_str(raw_variant.get("goal"), goal)
    var_ref = _coerce_latex_str(raw_variant.get("reference_proof"), core_ref)
    var_checks = _normalize_mandatory_checks(raw_variant.get("mandatory_checks") or mandatory_checks, domain, lang=lang)
    var_prereqs = (
        _normalize_prereq_cards(
            raw_variant.get("prerequisite_cards"), domain, var_title, var_assumptions, var_goal, lang=lang
        )
        if isinstance(raw_variant.get("prerequisite_cards"), list) and len(raw_variant.get("prerequisite_cards")) >= 2
        else [card.model_copy(deep=True) for card in prereq_cards]
    )

    core = ProofProblem(
        problem_id=core_id,
        title=title,
        role="core",
        paired_core_id=None,
        latex_statement=clean_statement,
        answer_type=answer_type,
        valid_strategies=valid_strategies,
        reference_proof=core_ref,
        common_misconceptions=common_misconceptions,
        patch_family=patch_family,
        unit_id=unit_id,
        domain=domain,
        proof_methods=proof_methods,
        assumptions=assumptions,
        goal=goal,
        mandatory_checks=mandatory_checks,
        prerequisite_cards=prereq_cards,
        worked_examples=worked_examples,
        reference_status=reference_status,  # type: ignore[arg-type]
        critic_warnings=list(safe_warnings),
        skill_category=skill_category,
        source="custom_intake",
        created_by_student_id=created_by_student_id,
    )
    variant = ProofProblem(
        problem_id=var_id,
        title=var_title,
        role="variant",
        paired_core_id=core_id,
        latex_statement=var_statement,
        answer_type=answer_type,
        valid_strategies=list(valid_strategies),
        reference_proof=var_ref,
        common_misconceptions=list(common_misconceptions),
        patch_family=patch_family,
        unit_id=unit_id,
        domain=domain,
        proof_methods=list(proof_methods),
        assumptions=var_assumptions,
        goal=var_goal,
        mandatory_checks=var_checks,
        prerequisite_cards=var_prereqs,
        reference_status=core.reference_status,
        critic_warnings=list(safe_warnings),
        skill_category=skill_category,
        source="custom_intake",
        created_by_student_id=created_by_student_id,
    )
    return core, variant


def ocr_problem_statement(image_data_url: str, llm: LLMClient) -> dict:
    """Extract a math proof statement (and optional solution) from a photographed problem."""
    cleaned_url = (image_data_url or "").strip()
    if not cleaned_url:
        raise InvalidProblemInputError("请上传有效的题目图片。")
    system_prompt = (
        "You are a universal problem statement OCR assistant for university mathematics proofs across any domain. "
        "Transcribe the printed or handwritten problem statement into clean LaTeX using balanced $...$ math delimiters, "
        "optionally extract any accompanying reference proof if present, and infer a concise domain hint. "
        'Return JSON: {"latex_statement": str, "extracted_reference_proof": str, "domain_hint": str}.'
    )
    user_prompt = "Extract the complete problem statement, any visible solution/reference proof, and the math domain."
    raw = llm.complete_vision_json(cleaned_url, system_prompt, user_prompt)
    return {
        "latex_statement": _coerce_latex_str(raw.get("latex_statement")),
        "extracted_reference_proof": _coerce_latex_str(raw.get("extracted_reference_proof")),
        "domain_hint": _coerce_latex_str(raw.get("domain_hint")),
    }


def synthesize_custom_problem(
    latex_statement: str,
    llm: LLMClient,
    *,
    reference_proof: str | None = None,
    domain_hint: str = "",
    title_hint: str = "",
    unit_id: str = "custom_intake",
    created_by_student_id: str | None = None,
    lang: str = "zh",
) -> tuple[ProofProblem, ProofProblem]:
    """Ingest an arbitrary math proof problem, run adversarial critic when unreferenced, and pair a variant."""
    resolved_lang = normalize_lang(lang, default="zh")
    clean_statement = _validate_latex_statement(latex_statement)
    user_ref = (reference_proof or "").strip()

    intake_system = (
        "You are a universal math proof problem intake architect for any mathematical domain. "
        "Parse the problem into structured metadata, at least 2 prerequisite cards, at least 2 mandatory checks, "
        "a rigorous AI reference proof (when no user reference proof is supplied), and a paired isomorphic transfer variant. "
        f"Keep all LaTeX delimiters $...$ strictly balanced. {lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"title": str, "domain": str, "answer_type": str, "assumptions": [str], "goal": str, '
        '"proof_methods": [str], "valid_strategies": [str], "mandatory_checks": [str], '
        '"common_misconceptions": [str], "skill_category": str, "patch_family": str, '
        '"prerequisite_cards": [{"card_id": str, "title": str, "kind": "definition"|"theorem"|"technique"|"benchmark", '
        '"statement_latex": str, "when_to_use": str, "mandatory_hypotheses": [str], "common_trap": str}], '
        '"worked_examples": [{"title": str, "statement_latex": str, "key_idea": str, "short_proof": str}], '
        '"ai_reference_proof": str, '
        '"variant": {"title": str, "latex_statement": str, "assumptions": [str], "goal": str, '
        '"reference_proof": str, "mandatory_checks": [str]}}.'
    )
    intake_user = json.dumps(
        {
            "lang": resolved_lang,
            "latex_statement": clean_statement,
            "domain_hint": domain_hint.strip(),
            "title_hint": title_hint.strip(),
            "reference_proof": sanitize_balanced_latex(user_ref) if user_ref else "",
            "allowed_skill_categories": list(META_SKILL_CATEGORIES.keys()),
        },
        ensure_ascii=False,
    )
    raw = llm.complete_json("strong", intake_system, intake_user)

    if user_ref:
        final_ref = sanitize_balanced_latex(user_ref)
        reference_status = "user_provided"
        critic_warnings: list[str] = []
    else:
        assumptions = _coerce_str_list(raw.get("assumptions"), sanitize_latex=True)
        goal = _coerce_latex_str(raw.get("goal"))
        domain = _coerce_clean_str(raw.get("domain"), domain_hint.strip() or "General Mathematics")
        checks = _normalize_mandatory_checks(raw.get("mandatory_checks"), domain, lang=resolved_lang)
        draft_ref = _coerce_latex_str(raw.get("ai_reference_proof") or raw.get("reference_proof"))

        critic_system = (
            "You are an independent adversarial critic reviewing a mathematical proof for hidden leaps, "
            "missing hypotheses, quantifier errors, edge-case gaps, or invalid equivalences. "
            f"{lang_prompt_instruction(resolved_lang)} "
            'Return JSON: {"has_issues": bool, "warnings": [str]}.'
        )
        critic_payload = {
            "lang": resolved_lang,
            "latex_statement": clean_statement,
            "assumptions": assumptions,
            "goal": goal,
            "mandatory_checks": checks,
            "candidate_proof": draft_ref,
        }
        critic_raw = llm.complete_json("strong", critic_system, json.dumps(critic_payload, ensure_ascii=False))
        has_issues = parse_bool_strict(critic_raw.get("has_issues"), False)
        warnings = _coerce_str_list(critic_raw.get("warnings"), sanitize_latex=True)

        final_ref = draft_ref
        if has_issues:
            rewrite_system = (
                "You rewrite proof drafts to resolve every flaw flagged during review while keeping "
                f"all math delimiters $...$ strictly balanced. {lang_prompt_instruction(resolved_lang)} "
                'Return JSON: {"revised_proof": str}.'
            )
            rewrite_user = json.dumps(
                {
                    "lang": resolved_lang,
                    "latex_statement": clean_statement,
                    "assumptions": assumptions,
                    "goal": goal,
                    "mandatory_checks": checks,
                    "previous_proof": draft_ref,
                    "critic_warnings": warnings,
                },
                ensure_ascii=False,
            )
            rewrite_raw = llm.complete_json("strong", rewrite_system, rewrite_user)
            revised = _coerce_latex_str(rewrite_raw.get("revised_proof") or rewrite_raw.get("reference_proof"))
            if revised:
                final_ref = revised

            recheck_payload = dict(critic_payload)
            recheck_payload["candidate_proof"] = final_ref
            recheck_raw = llm.complete_json("strong", critic_system, json.dumps(recheck_payload, ensure_ascii=False))
            warnings = _coerce_str_list(recheck_raw.get("warnings"), sanitize_latex=True)

        critic_warnings = warnings
        reference_status = "ai_generated_unverified"

    return _assemble_core_and_variant(
        raw,
        clean_statement,
        final_reference_proof=final_ref,
        reference_status=reference_status,
        critic_warnings=critic_warnings,
        domain_hint=domain_hint,
        title_hint=title_hint,
        unit_id=unit_id,
        created_by_student_id=created_by_student_id,
        lang=resolved_lang,
    )


def build_byo_intake_prompt(
    latex_statement: str,
    *,
    reference_proof: str | None = None,
    domain_hint: str = "",
    lang: str = "zh",
) -> str:
    """Build a copy-pasteable prompt for web ChatGPT/Gemini to synthesize a custom core+variant problem JSON."""
    is_en = normalize_lang(lang, default="zh") == "en"
    clean_statement = _validate_latex_statement(latex_statement)
    clean_ref = sanitize_balanced_latex((reference_proof or "").strip())
    skill_keys = list(META_SKILL_CATEGORIES.keys())
    context = {
        "latex_statement": clean_statement,
        "domain_hint": domain_hint.strip(),
        "reference_proof": clean_ref,
    }
    if is_en:
        schema_template = {
            "title": "Short proof title",
            "domain": domain_hint.strip()
            or "Math branch (e.g., MAT139 Integral Calculus / MAT137 Differential Calculus / Linear Algebra / Number Theory)",
            "answer_type": "proof",
            "assumptions": ["Given hypothesis 1 (with balanced $...$)"],
            "goal": "Target statement to prove (with balanced $...$)",
            "proof_methods": ["Primary proof method"],
            "valid_strategies": ["valid_strategy_1", "valid_strategy_2"],
            "mandatory_checks": ["Mandatory rigor check 1 (at least 2)", "Mandatory rigor check 2"],
            "common_misconceptions": ["Common pitfall 1"],
            "skill_category": skill_keys[0],
            "patch_family": "snake_case_family",
            "prerequisite_cards": [
                {
                    "card_id": "card_1",
                    "title": "Core definition or theorem name",
                    "kind": "definition",
                    "statement_latex": "Rigorous statement with balanced $...$",
                    "when_to_use": "When to invoke it",
                    "mandatory_hypotheses": ["Required hypothesis"],
                    "common_trap": "Common mistake to avoid",
                },
                {
                    "card_id": "card_2",
                    "title": "Key theorem or technique",
                    "kind": "theorem",
                    "statement_latex": "Rigorous statement with balanced $...$",
                    "when_to_use": "When to invoke it",
                    "mandatory_hypotheses": ["Required hypothesis"],
                    "common_trap": "Common mistake to avoid",
                },
            ],
            "ai_reference_proof": "Complete rigorous reference proof (leave empty if user already provided one)",
            "variant": {
                "title": "Isomorphic transfer variant title",
                "latex_statement": "Transfer variant statement (balanced $...$)",
                "assumptions": ["Variant assumptions"],
                "goal": "Variant goal",
                "reference_proof": "Variant reference proof (balanced $...$)",
                "mandatory_checks": ["Variant check 1", "Variant check 2"],
            },
        }
        return (
            "You are a university mathematics proof curriculum designer. Convert the proof problem below into a complete, rigorous JSON containing "
            "'core problem + isomorphic transfer variant + prerequisite_cards + mandatory_checks'.\n"
            "Requirements:\n"
            "1. **Return ONLY one valid JSON object** (optionally inside a ```json fence, with no extra commentary).\n"
            "2. Keep every math delimiter `$...$` strictly balanced with zero dangling `$`.\n"
            f"3. Choose `skill_category` from: {', '.join(skill_keys)}.\n"
            "4. Provide at least 2 `prerequisite_cards` and at least 2 `mandatory_checks`.\n\n"
            "Output JSON Schema Example:\n"
            + json.dumps(schema_template, ensure_ascii=False, indent=2)
            + "\n\nInput Problem Context:\n"
            + json.dumps(context, ensure_ascii=False, indent=2)
        )
    schema_template = {
        "title": "简短标题",
        "domain": domain_hint.strip()
        or "所属数学分支（如 MAT139 Integral Calculus / MAT137 Differential Calculus / Linear Algebra / Number Theory）",
        "answer_type": "proof",
        "assumptions": ["已知条件 1（含平衡 $...$）"],
        "goal": "待证结论（含平衡 $...$）",
        "proof_methods": ["核心证明方法"],
        "valid_strategies": ["合法策略1", "合法策略2"],
        "mandatory_checks": ["硬核验步骤1（至少2条）", "硬核验步骤2"],
        "common_misconceptions": ["常见误区1"],
        "skill_category": skill_keys[0],
        "patch_family": "snake_case_family",
        "prerequisite_cards": [
            {
                "card_id": "card_1",
                "title": "前置定义或定理名称",
                "kind": "definition",
                "statement_latex": "严谨表述（确保 $...$ 成对平衡）",
                "when_to_use": "适用场景",
                "mandatory_hypotheses": ["必检前提"],
                "common_trap": "常见陷阱",
            },
            {
                "card_id": "card_2",
                "title": "关键定理或技巧名称",
                "kind": "theorem",
                "statement_latex": "严谨表述（确保 $...$ 成对平衡）",
                "when_to_use": "适用场景",
                "mandatory_hypotheses": ["必检前提"],
                "common_trap": "常见陷阱",
            },
        ],
        "ai_reference_proof": "完整严谨参考证明（若用户已提供参考证明可留空）",
        "variant": {
            "title": "同构变体迁移题标题",
            "latex_statement": "同构变体题干（含平衡 $...$）",
            "assumptions": ["变体已知条件"],
            "goal": "变体待证结论",
            "reference_proof": "变体参考证明（含平衡 $...$）",
            "mandatory_checks": ["变体核验1", "变体核验2"],
        },
    }
    return (
        "你是一位大学数学证明教研专家。请将下方任意领域的证明题整理为一个完整、严谨的"
        "「核心题 core + 同构变体题 variant + 前置知识卡 prerequisite_cards + 必检清单 mandatory_checks」JSON。\n"
        "要求：\n"
        "1. **仅返回一个合法的 JSON 对象**（可用 ```json 代码块包裹，不要附带额外解释）。\n"
        "2. 所有公式必须使用严格成对平衡的 `$...$`，不要留悬空的单个 `$`。\n"
        f"3. `skill_category` 请从以下枚举中选择：{', '.join(skill_keys)}。\n"
        "4. `prerequisite_cards` 至少提供 2 张，`mandatory_checks` 至少提供 2 条。\n\n"
        "输出 JSON Schema 示例：\n"
        + json.dumps(schema_template, ensure_ascii=False, indent=2)
        + "\n\n输入题目信息：\n"
        + json.dumps(context, ensure_ascii=False, indent=2)
    )


def import_byo_intake_json(
    raw_json: str,
    latex_statement: str,
    *,
    reference_proof: str | None = None,
    unit_id: str = "custom_intake",
    created_by_student_id: str | None = None,
    lang: str = "zh",
) -> tuple[ProofProblem, ProofProblem]:
    """Parse pasted external-LLM JSON into a validated paired (core, variant) ProofProblem tuple."""
    raw = parse_json_payload(raw_json)
    statement_source = latex_statement if (latex_statement or "").strip() else _coerce_clean_str(raw.get("latex_statement"))
    clean_statement = _validate_latex_statement(statement_source)

    user_ref = (reference_proof or "").strip()
    if user_ref:
        final_ref = sanitize_balanced_latex(user_ref)
        reference_status = "user_provided"
        critic_warnings: list[str] = []
    else:
        final_ref = _coerce_latex_str(raw.get("ai_reference_proof") or raw.get("reference_proof"))
        reference_status = "ai_generated_unverified"
        critic_warnings = _coerce_str_list(raw.get("critic_warnings"), sanitize_latex=True)

    return _assemble_core_and_variant(
        raw,
        clean_statement,
        final_reference_proof=final_ref,
        reference_status=reference_status,
        critic_warnings=critic_warnings,
        unit_id=unit_id,
        created_by_student_id=created_by_student_id,
        lang=lang,
    )


def generate_similar_problem(
    problem: ProofProblem,
    llm: LLMClient,
    *,
    existing_statements: list[str] | None = None,
    unit_id: str = "custom_intake",
    created_by_student_id: str | None = None,
    lang: str = "zh",
) -> tuple[ProofProblem, ProofProblem]:
    """Generate a fresh isomorphic transfer problem (core + paired variant) from any existing proof problem."""
    resolved_lang = normalize_lang(lang, default="zh")
    is_en = resolved_lang == "en"
    system_prompt = (
        "You are a universal math proof educator generating a fresh 'similar problem' "
        "that preserves the exact core proof idea and mandatory logical checks of the source problem, "
        "while changing constants, functions, sets, or surface structure so it is genuinely new. "
        f"Keep all LaTeX delimiters $...$ strictly balanced. {lang_prompt_instruction(resolved_lang)} "
        'Return JSON: {"title": str, "domain": str, "latex_statement": str, "assumptions": [str], "goal": str, '
        '"proof_methods": [str], "valid_strategies": [str], "mandatory_checks": [str], '
        '"common_misconceptions": [str], "skill_category": str, "ai_reference_proof": str, '
        '"worked_examples": [{"title": str, "statement_latex": str, "key_idea": str, "short_proof": str}], '
        '"variant": {"title": str, "latex_statement": str, "assumptions": [str], "goal": str, '
        '"reference_proof": str, "mandatory_checks": [str]}}.'
    )
    user_prompt = json.dumps(
        {
            "lang": resolved_lang,
            "source_problem_id": problem.problem_id,
            "title": problem.title,
            "domain": problem.domain,
            "latex_statement": problem.latex_statement,
            "assumptions": problem.assumptions,
            "goal": problem.goal,
            "proof_methods": problem.proof_methods or problem.valid_strategies,
            "valid_strategies": problem.valid_strategies,
            "mandatory_checks": problem.mandatory_checks,
            "common_misconceptions": problem.common_misconceptions,
            "skill_category": problem.skill_category or "general_proof_strategy",
            "existing_statements": (existing_statements or [])[:8],
        },
        ensure_ascii=False,
    )
    raw = llm.complete_json("strong", system_prompt, user_prompt)
    new_stmt = _coerce_latex_str(raw.get("latex_statement"))
    if not new_stmt or new_stmt.strip() == problem.latex_statement.strip():
        new_stmt = sanitize_balanced_latex(
            f"[Similar Problem] Adapting the proof structure of '{problem.title}' with rescaled parameters, prove: {problem.latex_statement}"
            if is_en
            else f"[举一反三] 仿照《{problem.title}》的核心证明思路，在变换参数后的同类情形下证明：{problem.latex_statement}"
        )
    merged_raw = dict(raw)
    merged_raw.setdefault("domain", problem.domain)
    merged_raw.setdefault("proof_methods", problem.proof_methods or problem.valid_strategies)
    merged_raw.setdefault("valid_strategies", problem.valid_strategies)
    merged_raw.setdefault("mandatory_checks", problem.mandatory_checks)
    merged_raw.setdefault("common_misconceptions", problem.common_misconceptions)
    merged_raw.setdefault("skill_category", problem.skill_category or "general_proof_strategy")
    if not merged_raw.get("prerequisite_cards") and problem.prerequisite_cards:
        merged_raw["prerequisite_cards"] = [c.model_dump() for c in problem.prerequisite_cards]

    final_ref = _coerce_latex_str(raw.get("ai_reference_proof") or raw.get("reference_proof"))
    return _assemble_core_and_variant(
        merged_raw,
        new_stmt,
        final_reference_proof=final_ref,
        reference_status="ai_generated_unverified",
        critic_warnings=[],
        domain_hint=problem.domain,
        title_hint=_coerce_clean_str(
            raw.get("title"),
            f"Similar: {problem.title}" if is_en else f"举一反三：{problem.title}",
        ),
        unit_id=unit_id,
        created_by_student_id=created_by_student_id,
        lang=resolved_lang,
    )

