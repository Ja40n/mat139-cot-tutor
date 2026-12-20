from __future__ import annotations

import json
import os
import re
from typing import Literal, Protocol

from openai import OpenAI

_FENCE_ALL_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*(.*?)\s*```", re.DOTALL)
_UNSET_API_KEYS = {"", "your-api-key-here", "replace_with_your_api_key"}
# Double-escape single backslashes before explicit LaTeX commands starting with JSON control letters (b,f,n,r,t)
_LATEX_CONTROL_CMD_RE = re.compile(
    r"(?<!\\)\\(?=(?:"
    r"bar|begin|beta|bf|big|Big|bigg|Bigg|binom|bmod|bot|boxed|bullet|"
    r"fbox|flat|forall|frac|"
    r"nabla|natural|neg|neq|newline|ni|nu|"
    r"rangle|rceil|rfloor|rho|right|rightarrow|Rightarrow|rm|root|"
    r"tan|tau|text|textbf|textit|textrm|tfrac|theta|Theta|tilde|times|to|top|triangle"
    r")\b|not(?=[^A-Za-z]))"
)
_INVALID_JSON_ESCAPE_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _repair_unescaped_latex(text: str) -> str:
    """Double-escape single backslashes before LaTeX commands inside LLM JSON output."""
    fixed = _LATEX_CONTROL_CMD_RE.sub(r"\\\\", text)
    fixed = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", fixed)
    return fixed


def _extract_balanced_json_objects(text: str) -> list[str]:
    """Scan balanced top-level {...} slices outside JSON strings."""
    objects: list[str] = []
    depth = 0
    in_string = False
    escaped = False
    start = -1
    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    objects.append(text[start : idx + 1])
                    start = -1
    return objects


def parse_bool_strict(value: object, default: bool = False) -> bool:
    """Strictly parse boolean JSON fields; never coerce string 'false' to True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 1
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0", ""}:
            return False
    return default


def parse_json_payload(raw_text: str) -> dict:
    """Parse JSON object from LLM text: supports multi-fences, prose braces, and unescaped LaTeX."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    candidates: list[str] = []
    fences = _FENCE_ALL_RE.findall(text)
    if fences:
        # Prioritize explicit ```json blocks first, then other code blocks
        json_blocks = [body.strip() for lang, body in fences if lang.lower() == "json"]
        other_blocks = [body.strip() for lang, body in fences if lang.lower() != "json"]
        candidates.extend(json_blocks + other_blocks)
    candidates.append(text)

    last_err: Exception | None = None
    for cand in candidates:
        for variant in (_repair_unescaped_latex(cand), cand):
            try:
                parsed = json.loads(variant)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                last_err = exc
            for obj_slice in reversed(_extract_balanced_json_objects(variant)):
                try:
                    parsed = json.loads(obj_slice)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError as exc:
                    last_err = exc

    if last_err is not None:
        raise last_err
    raise ValueError("No valid JSON object found in LLM response")


class LLMClient(Protocol):
    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict: ...

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict: ...


class OpenAICompatLLMClient:
    """OpenAI-compatible dual-tier + vision client (works with Gemini, OpenAI, OpenRouter, Ollama)."""

    def __init__(
        self,
        api_key: str,
        fast_model: str = "gemini-2.5-flash",
        strong_model: str = "gemini-2.5-pro",
        vision_model: str = "gemini-2.5-flash",
        base_url: str | None = None,
        max_retries: int = 2,
    ) -> None:
        self.fast_model = fast_model
        self.strong_model = strong_model
        self.vision_model = vision_model
        self.max_retries = max_retries
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    @classmethod
    def from_env(cls) -> OpenAICompatLLMClient | None:
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if api_key.lower() in _UNSET_API_KEYS:
            return None
        return cls(
            api_key=api_key,
            fast_model=os.getenv("LLM_FAST_MODEL", "gemini-2.5-flash"),
            strong_model=os.getenv("LLM_STRONG_MODEL", "gemini-2.5-pro"),
            vision_model=os.getenv("LLM_VISION_MODEL", "gemini-2.5-flash"),
            base_url=os.getenv("LLM_BASE_URL") or None,
        )

    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict:
        model = self.fast_model if tier == "fast" else self.strong_model
        last_err: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": system_prompt + "\nReturn valid JSON only."},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content or ""
                return parse_json_payload(content)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"LLM JSON completion failed after retries: {last_err}") from last_err

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        last_err: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.vision_model,
                    temperature=0.1,
                    messages=[
                        {"role": "system", "content": system_prompt + "\nReturn valid JSON only."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {"type": "image_url", "image_url": {"url": image_data_url}},
                            ],
                        },
                    ],
                )
                content = response.choices[0].message.content or ""
                return parse_json_payload(content)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"LLM vision completion failed after retries: {last_err}") from last_err


_UNIVERSAL_CLOZE_KEYWORDS = (
    "归纳",
    "反证",
    "逆否",
    "定义",
    "前提",
    "假设",
    "量词",
    "唯一",
    "存在",
    "线性",
    "正交",
    "上确界",
    "epsilon",
    "delta",
    "induction",
    "contradiction",
    "contrapositive",
    "definition",
    "hypothesis",
    "bijection",
    "injective",
    "surjective",
    "subspace",
    "linear",
    "supremum",
    "rolle",
    "mvt",
)
_CLOZE_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "use",
    "using",
    "check",
    "verify",
    "show",
    "prove",
    "are",
    "was",
    "were",
    "not",
    "but",
    "can",
    "will",
    "all",
    "any",
    "its",
    "has",
    "have",
    "then",
    "when",
    "than",
}


def _parse_json_dict_safe(text: str) -> dict | None:
    try:
        parsed = json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_non_series_context(user_prompt: str) -> dict | None:
    data = _parse_json_dict_safe(user_prompt)
    if data is None:
        return None
    domain = str(data.get("domain") or "").strip()
    if not domain or "series" in domain.lower():
        return None
    problem_text = str(data.get("problem") or data.get("latex_statement") or "")
    if "\\sum" in problem_text:
        return None
    return data


def _mock_str_list(value: object) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    return []


def _infer_mock_domain_and_skill(statement: str, domain_hint: str) -> tuple[str, str]:
    low = f"{domain_hint} {statement}".lower()
    if domain_hint.strip():
        domain = domain_hint.strip()
    elif any(k in low for k in ("subspace", "linear", "matrix", "vector", "eigen", "kernel", "线性", "子空间")):
        domain = "Linear Algebra"
    elif any(k in low for k in ("even", "odd", "prime", "divid", "integer", "mod", "偶数", "奇数", "素数", "整除")):
        domain = "Number Theory"
    elif any(k in low for k in ("induction", "recursive", "fibonacci", "归纳", "递推")):
        domain = "Discrete Mathematics"
    elif any(k in low for k in ("epsilon", "delta", "continuous", "supremum", "rolle", "mvt", "连续", "上确界")):
        domain = "Real Analysis"
    elif any(k in low for k in ("group", "ring", "field", "homomorphism", "bijection", "群", "环", "双射")):
        domain = "Abstract Algebra"
    else:
        domain = "General Mathematics"

    if any(k in low for k in ("induction", "归纳", "递推")):
        skill = "induction_and_recursion"
    elif any(k in low for k in ("even", "odd", "contradiction", "contrapositive", "反证", "逆否", "irrational")):
        skill = "contradiction_and_contrapositive"
    elif any(k in low for k in ("unique", "exists", "唯一", "存在")):
        skill = "existence_and_uniqueness"
    elif any(k in low for k in ("epsilon", "delta", "quantifier", "量词")):
        skill = "quantifier_and_order"
    elif any(k in low for k in ("rolle", "mvt", "continuous", "hypothesis", "前提", "定理")):
        skill = "hypothesis_verification"
    elif any(k in low for k in ("inequal", "bound", "supremum", "放缩", "不等", "上确界")):
        skill = "inequality_and_bounds"
    elif any(k in low for k in ("subspace", "linear", "group", "ring", "definition", "子空间", "定义")):
        skill = "structure_and_definitions"
    else:
        skill = "general_proof_strategy"
    return domain, skill


def _build_mock_intake_payload(user_prompt: str) -> dict:
    req = _parse_json_dict_safe(user_prompt) or {}
    statement = str(req.get("latex_statement") or user_prompt).strip()
    domain_hint = str(req.get("domain_hint") or "").strip()
    title_hint = str(req.get("title_hint") or "").strip()
    domain, skill = _infer_mock_domain_and_skill(statement, domain_hint)
    title = title_hint or f"{domain} Proof Exercise"
    low = statement.lower()
    if "even" in low and "n^2" in low:
        return {
            "title": title,
            "domain": domain,
            "answer_type": "proof",
            "assumptions": ["$n \\in \\mathbb{Z}$", "$n^2$ is even"],
            "goal": "$n$ is even",
            "proof_methods": ["contrapositive"],
            "valid_strategies": ["contrapositive", "contradiction"],
            "mandatory_checks": [
                "State the contrapositive explicitly: if $n$ is odd, then $n^2$ is odd",
                "Show $2k^2 + 2k \\in \\mathbb{Z}$ before concluding $n^2$ is odd",
            ],
            "common_misconceptions": [
                "Proving the converse (if $n$ is even then $n^2$ is even) instead of the target implication",
                "Omitting the closure step that $2k^2 + 2k$ is an integer",
            ],
            "skill_category": "contradiction_and_contrapositive",
            "patch_family": "contrapositive_parity",
            "prerequisite_cards": [
                {
                    "card_id": "def_parity",
                    "title": "Definition of Even and Odd Integers",
                    "kind": "definition",
                    "statement_latex": "An integer $n$ is even if $n = 2k$ and odd if $n = 2k+1$ for some $k \\in \\mathbb{Z}$.",
                    "when_to_use": "Translating parity statements into algebraic form",
                    "mandatory_hypotheses": ["Specify $k \\in \\mathbb{Z}$"],
                    "common_trap": "Reusing the same symbol for two independent integers",
                },
                {
                    "card_id": "thm_contrapositive",
                    "title": "Logical Equivalence of Contrapositive",
                    "kind": "theorem",
                    "statement_latex": "$P \\implies Q$ is logically equivalent to $\\neg Q \\implies \\neg P$.",
                    "when_to_use": "When the conclusion $Q$ is simpler to negate than $P$",
                    "mandatory_hypotheses": ["Verify negation flips both hypothesis and conclusion accurately"],
                    "common_trap": "Confusing the contrapositive with the converse $Q \\implies P$",
                },
            ],
            "ai_reference_proof": (
                "We prove the contrapositive: assume $n$ is odd. By definition, there exists $k \\in \\mathbb{Z}$ "
                "such that $n = 2k + 1$. Then $n^2 = (2k+1)^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1$. "
                "Since $k \\in \\mathbb{Z}$, we have $2k^2 + 2k \\in \\mathbb{Z}$, so $n^2$ is odd. "
                "By contraposition, if $n^2$ is even then $n$ is even."
            ),
            "variant": {
                "title": f"{title} (Variant: Odd Parity)",
                "latex_statement": "Prove that for every integer $m$, if $m^2$ is odd then $m$ is odd.",
                "assumptions": ["$m \\in \\mathbb{Z}$", "$m^2$ is odd"],
                "goal": "$m$ is odd",
                "reference_proof": (
                    "Proof by contrapositive: assume $m$ is even, so $m = 2k$ for some $k \\in \\mathbb{Z}$. "
                    "Then $m^2 = 4k^2 = 2(2k^2)$, where $2k^2 \\in \\mathbb{Z}$, so $m^2$ is even. "
                    "Thus if $m^2$ is odd then $m$ is odd."
                ),
                "mandatory_checks": [
                    "State the contrapositive: if $m$ is even then $m^2$ is even",
                    "Verify $2k^2 \\in \\mathbb{Z}$",
                ],
            },
        }
    return {
        "title": title,
        "domain": domain,
        "answer_type": "proof",
        "assumptions": [f"Given hypotheses in statement: {statement}"],
        "goal": "Establish the stated conclusion rigorously from the definitions and hypotheses.",
        "proof_methods": ["direct_proof"],
        "valid_strategies": ["direct_proof", "definition_unfolding"],
        "mandatory_checks": [
            f"Explicitly list and verify every hypothesis required in {domain}",
            "Justify each logical transition using definitions, lemmas, or algebraic identities",
        ],
        "common_misconceptions": [
            "Skipping explicit definition unfolding or quantifier verification",
            "Assuming the conclusion or invoking a converse implication without proof",
        ],
        "skill_category": skill,
        "patch_family": f"{skill}_mock",
        "prerequisite_cards": [
            {
                "card_id": "prereq_def_unfold",
                "title": f"{domain} Core Definitions",
                "kind": "definition",
                "statement_latex": "Expand every key object, domain, and quantifier in the statement before manipulating expressions.",
                "when_to_use": "Starting a formal proof from given assumptions",
                "mandatory_hypotheses": ["Check the domain and quantifier order of every variable"],
                "common_trap": "Working informally without specifying sets or scopes",
            },
            {
                "card_id": "prereq_logic_check",
                "title": f"{domain} Justification Protocol",
                "kind": "technique",
                "statement_latex": "Each implication $P \\implies Q$ must cite its definition, theorem hypothesis, or valid algebraic step.",
                "when_to_use": "Checking proof completeness before finalizing",
                "mandatory_hypotheses": ["All hypotheses of any cited theorem must be verified"],
                "common_trap": "Leaving implicit leaps or edge cases unchecked",
            },
        ],
        "ai_reference_proof": (
            f"Step 1: Unfold the definitions and hypotheses in {domain}. "
            "Step 2: Apply valid logical and algebraic transformations while verifying each required assumption. "
            "Step 3: Conclude the target statement directly from the verified chain of implications."
        ),
        "variant": {
            "title": f"{title} (Transfer Variant)",
            "latex_statement": f"Variant in {domain}: adapt the same proof strategy to verify an analogous claim based on {statement}",
            "assumptions": [f"Analogous hypotheses in {domain}"],
            "goal": "Establish the analogous conclusion rigorously.",
            "reference_proof": (
                f"Step 1: State the analogous hypotheses in {domain}. "
                "Step 2: Reuse the same proof strategy and explicitly check all prerequisites. "
                "Step 3: Conclude the variant claim."
            ),
            "mandatory_checks": [
                "State and verify every hypothesis for the variant",
                "Justify each step cleanly without circular reasoning",
            ],
        },
        "worked_examples": [
            {
                "title": f"{domain} 例题 1：最小原型示范",
                "statement_latex": f"先看基础原型（{domain}）：在简单参数下证明核心结论成立。",
                "key_idea": "第一步先写清定义与前提，避免直接跳结论。",
                "short_proof": f"设题设条件成立。按 {domain} 核心定义展开并核验边界条件，逐步推导出目标结论，证毕。",
            },
            {
                "title": f"{domain} 例题 2：常见陷阱对照",
                "statement_latex": f"再看进阶示例（{domain}）：当条件带有额外约束时证明命题成立。",
                "key_idea": "注意量词顺序或前提约束不可省略。",
                "short_proof": "先显式验证全部前提条件与变量作用域，再复用同一主干策略完成推导，证毕。",
            },
        ],
    }


def _build_mock_similar_payload(user_prompt: str) -> dict:
    payload = _parse_json_dict_safe(user_prompt) or {}
    title = str(payload.get("title") or "数学证明").strip()
    domain = str(payload.get("domain") or "General Mathematics").strip()
    stmt = str(payload.get("latex_statement") or "").strip()
    existing_count = len(payload.get("existing_statements") or [])
    idx = existing_count + 1
    strategies = _mock_str_list(payload.get("valid_strategies")) or ["direct_proof"]
    checks = _mock_str_list(payload.get("mandatory_checks")) or [
        "显式核验所有题设前提与变量定义域",
        "每步推导均给出明确数学依据",
    ]
    skill = str(payload.get("skill_category") or "general_proof_strategy")
    return {
        "title": f"举一反三 #{idx}：{title}",
        "domain": domain,
        "latex_statement": f"（举一反三 #{idx} · {domain}）调整参数后证明同类命题：设系数放大为 $k = {idx + 1}$，结合原题结构完成严谨证明（参考原题干：{stmt}）。",
        "assumptions": _mock_str_list(payload.get("assumptions")) or [f"参数 $k = {idx + 1} > 0$ 且满足原题设前提"],
        "goal": str(payload.get("goal") or "严谨证明变体结论成立"),
        "proof_methods": strategies,
        "valid_strategies": strategies,
        "mandatory_checks": checks,
        "common_misconceptions": _mock_str_list(payload.get("common_misconceptions")) or ["忽略参数变化后的前提条件"],
        "skill_category": skill,
        "ai_reference_proof": (
            f"第一步：写出全部已知前提并检查 $k = {idx + 1}$ 时的边界与正性/作用域条件。"
            f"第二步：沿用 `{strategies[0]}` 展开核心推导。"
            "第三步：完整收束至待证目标，证毕。"
        ),
        "variant": {
            "title": f"举一反三 #{idx} · 进阶迁移",
            "latex_statement": f"（进阶迁移 #{idx} · {domain}）将常数替换为一般正整数 $m \\ge 2$，用同一证明框架完成证明。",
            "assumptions": ["$m \\ge 2$ 为整数且满足题设"],
            "goal": "证明一般参数 $m$ 下结论依然成立",
            "reference_proof": f"先验证 $m \\ge 2$ 满足全部硬前提，再按 `{strategies[0]}` 逐步推导得证。",
            "mandatory_checks": checks,
        },
    }


def _cloze_matches_expected_concept(student_fill: str, expected_concept: str) -> bool:
    if not expected_concept:
        return False
    low_fill = student_fill.lower()
    for word in re.findall(r"[a-z]{3,}", expected_concept.lower()):
        if word not in _CLOZE_STOPWORDS and word in low_fill:
            return True
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", expected_concept):
        if chunk in student_fill:
            return True
    return False


def _detect_mock_strategy(user_prompt: str) -> str:
    low = user_prompt.lower()
    if "\\sin(n)" in low or "\\cos^2(n)" in low:
        return "dct_oscillation"
    if "\\sqrt{n^2 - 1}" in low or ("direct comparison" in low and "diverges" in low and "limit comparison" not in low):
        return "dct_lower_bound"
    if "(-1)" in low or "alternating series" in low:
        return "ast"
    if "n!" in low or "ratio test" in low:
        return "ratio"
    if "\\ln(n)" in low or "(\\ln n)^2" in low or "integral test" in low:
        return "integral"
    if "divergence test" in low or "(1 + \\frac{1}{n})^n" in low:
        return "divergence"
    if "root test" in low or "(\\ln n)^n" in low:
        return "root"
    return "lct"


class OfflineMockLLMClient:
    """Strategy-aware deterministic local fallback when no API key is configured."""

    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict:
        sp = system_prompt.lower()
        if "similar problem" in sp:
            return _build_mock_similar_payload(user_prompt)
        if "problem intake" in sp:
            return _build_mock_intake_payload(user_prompt)
        if "rewrite proof" in sp:
            payload = _parse_json_dict_safe(user_prompt) or {}
            prev = str(payload.get("previous_proof") or "").strip()
            revised = (
                f"{prev}\nAll hypotheses, variable domains, and boundary cases have been verified explicitly."
                if prev
                else "Verified revised proof with explicit hypotheses and complete logical justifications."
            )
            return {"revised_proof": revised}
        if "adversarial critic" in sp:
            return {"has_issues": False, "warnings": []}
        if "student profile" in sp:
            return {
                "dominant_intuitions": ["prefers_direct_algebraic_bound", "checks_dominant_term"],
                "common_blindspots": ["forgets_positivity_hypothesis", "inequality_direction_flip"],
                "preferred_tone": "intuitive_step_by_step",
                "summary": "倾向先直接放缩或看主导项，但容易忽略正项/单调性前提及分母减项后的不等号方向。",
            }
        non_series = _extract_non_series_context(user_prompt)
        if "cued recall" in sp:
            if non_series is not None:
                domain = str(non_series.get("domain") or "General Mathematics")
                title = str(non_series.get("title") or domain)
                return {
                    "questions": [
                        f"在解这道 {domain} 题（{title}）时，你刚才停顿或修改的地方原本想用哪一条定义或策略？",
                        "删掉或犹豫那一步，是因为不确定某个前提条件是否满足，还是推导方向卡住了？",
                    ]
                }
            return {
                "questions": [
                    "你刚才在草稿里停顿/涂改的地方，当时脑子里原本想试哪一种判别法？",
                    "删掉那一步是因为你觉得放缩方向反了，还是不确定条件是否满足？",
                ]
            }
        if "micro-probe" in sp:
            if non_series is not None:
                domain = str(non_series.get("domain") or "General Mathematics")
                strategies = _mock_str_list(non_series.get("valid_strategies")) or ["展开定义直接推导"]
                checks = _mock_str_list(non_series.get("mandatory_checks")) or ["显式核验题设前提"]
                misconceptions = _mock_str_list(non_series.get("common_misconceptions"))
                trap = misconceptions[0] if misconceptions else "直接跳步，暂不专门核验前提"
                return {
                    "probes": [
                        {
                            "probe_id": "probe_strategy",
                            "question": f"面对这道 {domain} 证明题，你第一直觉更倾向哪一步？",
                            "options": [
                                f"优先尝试：{strategies[0]}",
                                "先逐条展开已知定义和待证目标",
                                "尝试反证法或逆否命题",
                            ],
                        },
                        {
                            "probe_id": "probe_condition",
                            "question": f"在 {domain} 推导收尾前，你平时会先确认什么？",
                            "options": [
                                checks[0],
                                trap,
                                "先补全变量作用域与边界情形",
                            ],
                        },
                    ]
                }
            return {
                "probes": [
                    {
                        "probe_id": "probe_strategy",
                        "question": "看到这道级数题，你第一直觉更倾向于哪一步？",
                        "options": [
                            "看分子分母最高次项，用极限比较判别法 (LCT)",
                            "直接构造不等式做直接比较判别法 (DCT)",
                            "先算通项极限或比值判别法",
                        ],
                    },
                    {
                        "probe_id": "probe_condition",
                        "question": "在套用比较判别法前，你平时会先确认什么前提？",
                        "options": [
                            "先确认各项最终严格大于 0",
                            "直接放缩，一般不会专门写正项条件",
                            "先确认数列是否单调递减",
                        ],
                    },
                ]
            }
        if "fast screen" in sp:
            try:
                cand = str(json.loads(user_prompt).get("candidate_cot", "")).lower()
            except Exception:  # noqa: BLE001
                cand = user_prompt.lower()
            is_stuck = any(w in cand for w in ("stuck", "paused", "attempted initial"))
            passed = len(cand.strip()) >= 15 and not is_stuck
            return {
                "passed": passed,
                "reason": "Format and proof structure present." if passed else "Incomplete or stuck draft.",
            }
        if "strict step-level" in sp:
            try:
                cand = str(json.loads(user_prompt).get("candidate_cot", "")).lower()
            except Exception:  # noqa: BLE001
                cand = user_prompt.lower()
            is_stuck = any(w in cand for w in ("stuck", "paused", "attempted initial"))
            has_proof_steps = any(
                k in cand
                for k in (
                    "step",
                    "lct",
                    "dct",
                    "ast",
                    "limit",
                    "comparison",
                    "ratio",
                    "root",
                    "integral",
                    "converg",
                    "diverg",
                    "判别法",
                    "极限",
                    "比较",
                )
            )
            rigorous = has_proof_steps and not is_stuck
            return {
                "is_rigorous": rigorous,
                "first_error_step": None if rigorous else 1,
                "error_reason": "" if rigorous else "Incomplete or stuck proof draft.",
                "style_alignment_score": 0.85 if rigorous else 0.3,
                "edit_distance_score": 0.2 if rigorous else 0.9,
            }
        if "minimal-edit repair" in sp:
            if non_series is not None:
                domain = str(non_series.get("domain") or "General Mathematics")
                title = str(non_series.get("title") or domain)
                strategies = _mock_str_list(non_series.get("valid_strategies")) or ["direct proof"]
                checks = _mock_str_list(non_series.get("mandatory_checks")) or ["显式核验题设前提与定义作用域"]
                ref_proof = str(non_series.get("reference_proof") or "Verified formal proof.").strip()
                check_line = "；".join(checks[:2])
                return {
                    "repaired_cot": (
                        f"Step 1 (保留原直觉): 你已抓住了 {domain}（{title}）的核心结构。\n"
                        f"Step 2 (最小改动): 按「{strategies[0]}」补齐必检前提：{check_line}。\n"
                        "Step 3: 逐条写明依据并收束到待证结论。"
                    ),
                    "formal_proof": ref_proof or "Verified formal proof.",
                }
            strat = _detect_mock_strategy(user_prompt)
            repairs = {
                "dct_oscillation": (
                    "Step 1 (保留原直觉): 你注意到了分母类似 $p$-级数。\n"
                    "Step 2 (最小改动): 分子含震荡项（如 $\\sin n$ 或 $\\cos^2 n$），极限不存在不能用 LCT；改用直接比较判别法 (DCT)，先写非负性与上界不等式 $0 < a_n \\le c/n^p$。\n"
                    "Step 3: 由收敛的 $p$-级数与 DCT 得出原级数收敛。"
                ),
                "dct_lower_bound": (
                    "Step 1 (保留原直觉): 你看出了通项在 $n$ 很大时表现像调和级数 $1/n$。\n"
                    "Step 2 (最小改动): 证明发散时要用直接比较判别法 (DCT) 构造下界（大夹小）：对 $n \\ge 2$，由 $0 < \\sqrt{n^2-1} < n$ 得 $a_n > 1/n > 0$。\n"
                    "Step 3: 由调和级数 $\\sum 1/n$ 发散与 DCT 得出原级数发散。"
                ),
                "ratio": (
                    "Step 1 (保留原直觉): 看到阶乘/指数增长竞争。\n"
                    "Step 2 (最小改动): 用比值判别法 (Ratio Test) 显式计算 $L = \\lim |a_{n+1}/a_n|$。\n"
                    "Step 3: 判定 $L < 1$（收敛）或 $L > 1$（发散）。"
                ),
                "integral": (
                    "Step 1 (保留原直觉): 联想到换成函数 $f(x)$ 求积分。\n"
                    "Step 2 (最小改动): 补齐积分判别法三件套前提：在 $[2, \\infty)$ 上连续、正值、求导证 $f'(x)<0$ 单调递减。\n"
                    "Step 3: 用换元法计算反常积分，由积分判别法得出结论。"
                ),
                "ast": (
                    "Step 1 (保留原直觉): 识别出 $(-1)^n$ 交错结构并验证 $\\lim b_n = 0$。\n"
                    "Step 2 (最小改动): 补齐交错级数判别法 (AST) 必写的单调递减证明（如求导证 $f'(x) < 0$ 最终递减）。\n"
                    "Step 3: 三前提满足，由 AST 得原级数收敛。"
                ),
                "divergence": (
                    "Step 1 (保留原直觉): 先看通项在 $n \\to \\infty$ 时的极限行为。\n"
                    "Step 2 (最小改动): 发现 $\\lim a_n \\neq 0$，无需套其他判别法，直接引用发散判别法 (Divergence Test) 即可证毕。"
                ),
                "root": (
                    "Step 1 (保留原直觉): 观察到整体带有 $n$ 次幂结构。\n"
                    "Step 2 (最小改动): 直接开 $n$ 次方使用根值判别法 (Root Test)，算 $L = \\lim |a_n|^{1/n} < 1$ 证毕。"
                ),
                "lct": (
                    "Step 1 (保留原直觉): 你注意到了主导项行为类似 $p$-级数。\n"
                    "Step 2 (最小改动): 不要强行写直接不等式，改用极限比较判别法 (LCT)，先验证 $a_n > 0, b_n > 0$。\n"
                    "Step 3: 计算极限 $\\lim a_n / b_n$ 为有限正数，由已知 $p$-级数敛散性得出结论。"
                ),
            }
            return {
                "repaired_cot": repairs[strat],
                "formal_proof": "Verified formal proof.",
            }
        if "augment" in sp:
            return {
                "draft_cot": "先看最高次项猜测收敛，试着直接放缩但卡在前提或方向上。",
                "aligned_correct_cot": "保留起手直觉，补齐判别法硬前提后严谨证毕。",
            }
        if "thinking diff" in sp:
            if non_series is not None:
                domain = str(non_series.get("domain") or "General Mathematics")
                title = str(non_series.get("title") or domain)
                strategies = _mock_str_list(non_series.get("valid_strategies")) or ["direct_proof"]
                checks = _mock_str_list(non_series.get("mandatory_checks")) or ["显式核验题设前提"]
                misconceptions = _mock_str_list(non_series.get("common_misconceptions"))
                skill = str(non_series.get("skill_category") or "general_proof_strategy").strip()
                patch_family = str(non_series.get("patch_family") or skill).strip()
                patch_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", patch_family.lower()).strip("_") or "general_proof"
                avoid = misconceptions[0] if misconceptions else "跳过定义展开或遗漏关键前提核验"
                do_instead = f"沿用「{strategies[0]}」并先核验：{'；'.join(checks[:2])}"
                return {
                    "thinking_diff": [
                        {
                            "step_index": 1,
                            "kind": "keep",
                            "student_segment": f"观察到 {title} 的核心对象与结构",
                            "master_segment": "保留你的起手直觉，它已锁定正确的证明入口",
                            "rationale": "起手方向合理，无需推翻重来",
                        },
                        {
                            "step_index": 2,
                            "kind": "minimal_edit",
                            "student_segment": avoid,
                            "master_segment": do_instead,
                            "rationale": f"在 {domain} 证明中显式补齐必检前提才能消除逻辑跳步",
                        },
                    ],
                    "if_then_patch": {
                        "patch_id": f"patch_{patch_slug}",
                        "trigger_when": f"遇到 {domain} 中的「{title}」类证明题时",
                        "avoid_habit": avoid,
                        "do_instead": do_instead,
                    },
                    "think_column": [
                        f"草稿直觉：识别 {domain} 题设与待证结构",
                        f"最小转折：{do_instead}",
                        "确认所有量词、作用域与结论衔接无缺口",
                    ],
                    "formal_column": [
                        f"写出 {domain} 已知条件与所用定义。",
                        f"逐条验证：{'；'.join(checks[:2])}。",
                        "完成严谨推导并明确陈述待证结论。",
                    ],
                    "cloze_prompt": f"在完成这道 {domain} 证明时，必须显式补齐哪一步前提核验？",
                    "cloze_expected_concept": f"{strategies[0]}；{checks[0]}",
                }
            strat = _detect_mock_strategy(user_prompt)
            templates = {
                "dct_oscillation": {
                    "patch_id": "patch_dct_oscillation",
                    "trigger_when": "分子出现 $\\sin n$ 或 $\\cos^2 n$ 等有界震荡项时",
                    "avoid_habit": "套用极限比较判别法（极限不存在会失效）",
                    "do_instead": "改用直接比较判别法 (DCT)：先说明 $a_n > 0$，再用有界性写出 $0 < a_n \\le C/n^p$",
                    "student_seg": "试图算 $\\lim (2+\\sin n)$ 或省略非负性直接放缩",
                    "master_seg": "用 $-1 \\le \\sin n \\le 1$ 给出正项上界，套用直接比较判别法 (DCT)",
                    "rationale": "震荡项极限不存在，必须靠有界上下界走 DCT",
                    "cloze": "遇到含 $\\sin n$ 的正项级数时，为什么不能用 LCT，应该改用什么判别法？",
                    "concept": "直接比较判别法 (DCT) 与正项有界放缩",
                },
                "dct_lower_bound": {
                    "patch_id": "patch_dct_lower_bound",
                    "trigger_when": "正项级数疑似像调和级数 $1/n$ 或发散 $p$-级数一样发散，且分母变小使通项更大时",
                    "avoid_habit": "找上界或只口头写“分母像 $n$ 所以发散”",
                    "do_instead": "改用直接比较判别法 (DCT) 证发散：写出明确下界 $a_n > 1/n > 0$ 并引用调和级数发散",
                    "student_seg": "只凭直觉写分母约等于 $n$，或写错比较不等号方向",
                    "master_seg": "利用 $0 < \\sqrt{n^2-1} < n$ 严格推出下界 $a_n > 1/n > 0$，由 DCT 证发散",
                    "rationale": "证发散必须比一个发散级数更大（下界），且要写清正项前提",
                    "cloze": "用直接比较判别法 (DCT) 证明正项级数发散时，不等号方向应该构造上界还是下界？",
                    "concept": "直接比较判别法 (DCT) 构造下界 a_n >= b_n > 0 证发散",
                },
                "ratio": {
                    "patch_id": "patch_ratio_factorial",
                    "trigger_when": "通项同时出现阶乘 $n!$ 或指数 $c^n$ 时",
                    "avoid_habit": "硬和 $p$-级数做比较或只靠口头直觉比增长速度",
                    "do_instead": "显式验证 $a_n \\neq 0$ 并计算比值极限 $L = \\lim |a_{n+1}/a_n|$，和 $1$ 比较",
                    "student_seg": "口头写阶乘/指数增长更快，未套用判别法",
                    "master_seg": "改用比值判别法 (Ratio Test) 约分 $(n+1)!/n! = n+1$ 并算极限 $L$",
                    "rationale": "阶乘与指数在相邻项比值中会大幅约分",
                    "cloze": "遇到含 $n!$ 或指数项的级数时，应该用什么判别法并计算什么极限？",
                    "concept": "比值判别法 (Ratio Test) 计算 lim |a_{n+1}/a_n|",
                },
                "integral": {
                    "patch_id": "patch_integral_hypotheses",
                    "trigger_when": "通项像 $\\frac{1}{n(\\ln n)^p}$ 适合换成函数求积分时",
                    "avoid_habit": "直接开始算反常积分而漏写前提",
                    "do_instead": "先验齐连续、正值、求导证 $f'(x) < 0$ 递减三件套，再算反常积分",
                    "student_seg": "直接写反常积分，忽略验证单调递减",
                    "master_seg": "先证明 $f(x)$ 连续、正值且 $f'(x) < 0$ 递减，再套积分判别法",
                    "rationale": "MAT139 对积分判别法三前提严格给分",
                    "cloze": "套用积分判别法前，必须验证 $f(x)$ 的哪三个前提？",
                    "concept": "连续、正值、单调递减 (Integral Test)",
                },
                "ast": {
                    "patch_id": "patch_ast_monotonicity",
                    "trigger_when": "通项带 $(-1)^n$ 或 $(-1)^{n-1}$ 交错符号时",
                    "avoid_habit": "只算了 $\\lim b_n = 0$ 就直接宣布收敛",
                    "do_instead": "补写 $b_n > 0$ 并用导数证明 $b_n$ 最终单调递减（注意起始下标 $N$）",
                    "student_seg": "只验证了 $\\lim b_n = 0$，漏证单调递减",
                    "master_seg": "令 $f(x)$ 求导证明 $f'(x) < 0$（从充分大的 $N$ 起递减），补齐 AST 三件套",
                    "rationale": "缺少单调递减证明时 AST 不成立",
                    "cloze": "用交错级数判别法 (AST) 除 $b_n > 0$ 和 $\\lim b_n = 0$ 外还必须补证什么？",
                    "concept": "单调递减 (AST)",
                },
                "divergence": {
                    "patch_id": "patch_check_nth_term",
                    "trigger_when": "分子分母同阶或通项极限明显不为 0 时",
                    "avoid_habit": "直接套比值法（$L=1$ 失效）或复杂比较",
                    "do_instead": "第一步先算 $\\lim a_n$，若 $\\neq 0$ 直接由发散判别法秒杀",
                    "student_seg": "尝试比值法算得 $L=1$ 卡住",
                    "master_seg": "先算通项极限 $\\lim a_n \\neq 0$，由发散判别法直接得发散",
                    "rationale": "通项不趋于 0 是最快、最严谨的发散判据",
                    "cloze": "当通项极限不为 0 时，最快应使用哪条判别法？",
                    "concept": "发散判别法 (Divergence Test)",
                },
                "root": {
                    "patch_id": "patch_root_nth_power",
                    "trigger_when": "整个通项带有 $n$ 次方结构 $(\\cdot)^n$ 时",
                    "avoid_habit": "硬套比值法导致代数展开极乱",
                    "do_instead": "直接开 $n$ 次方走根值判别法 (Root Test)，判断 $L = \\lim |a_n|^{1/n} < 1$",
                    "student_seg": "套用比值法展开受阻",
                    "master_seg": "改用根值判别法 (Root Test) 消去 $n$ 次幂并判断 $L < 1$",
                    "rationale": "整体 $n$ 次幂开 $n$ 次方最简洁",
                    "cloze": "面对整体带 $n$ 次幂的级数，换用什么判别法最直接？",
                    "concept": "根值判别法 (Root Test)",
                },
                "lct": {
                    "patch_id": "patch_lct_pivot",
                    "trigger_when": "分母出现减号或低阶扰动项，直接放缩不等号方向老是反掉时",
                    "avoid_habit": "硬凑直接比较不等式",
                    "do_instead": "保留你的主导项基准 $b_n$，验证正项后直接做极限比较 $\\lim(a_n/b_n)$",
                    "student_seg": "试图直接丢掉低阶项写 $\\le$ 不等式，结果方向卡住",
                    "master_seg": "改用极限比较判别法 (LCT)：先说明 $a_n > 0, b_n > 0$，再算 $\\lim (a_n / b_n)$",
                    "rationale": "LCT 完美绕开减项导致的不等号反转",
                    "cloze": "当分母有减项导致直接放缩方向反了时，你只需要把这一步换成什么判别法，并补上什么前提？",
                    "concept": "极限比较判别法 (LCT) 且先验证 a_n > 0, b_n > 0",
                },
            }
            tpl = templates[strat]
            return {
                "thinking_diff": [
                    {
                        "step_index": 1,
                        "kind": "keep",
                        "student_segment": "先观察通项主导结构与收敛趋势",
                        "master_segment": "保留这个直觉：它帮你锁定了核心比较对象",
                        "rationale": "起手方向准确，无需推翻重来",
                    },
                    {
                        "step_index": 2,
                        "kind": "minimal_edit",
                        "student_segment": tpl["student_seg"],
                        "master_segment": tpl["master_seg"],
                        "rationale": tpl["rationale"],
                    },
                ],
                "if_then_patch": {
                    "patch_id": tpl["patch_id"],
                    "trigger_when": tpl["trigger_when"],
                    "avoid_habit": tpl["avoid_habit"],
                    "do_instead": tpl["do_instead"],
                },
                "think_column": [
                    "草稿直觉：先识别主导结构或符号特征",
                    f"最小转折：{tpl['master_seg']}",
                    "补齐前提并收尾写出结论",
                ],
                "formal_column": [
                    "显式验证所选判别法的全部前提条件。",
                    "计算所需极限/不等式/积分，并明确与临界值比较。",
                    "引用定理名称写出最终敛散结论。",
                ],
                "cloze_prompt": tpl["cloze"],
                "cloze_expected_concept": tpl["concept"],
            }
        if "cloze" in sp:
            payload = _parse_json_dict_safe(user_prompt)
            if payload is not None:
                raw_fill = str(payload.get("student_fill") or "")
                expected_concept = str(
                    payload.get("expected_concept") or payload.get("cloze_expected_concept") or ""
                ).strip()
            else:
                raw_fill = user_prompt
                expected_concept = ""
            student_fill = raw_fill.lower()
            keywords = (
                "lct",
                "dct",
                "ast",
                "极限比较",
                "直接比较",
                "limit comparison",
                "direct comparison",
                "ratio",
                "root",
                "比值",
                "根值",
                "integral",
                "积分",
                "divergence",
                "发散",
                "单调",
                "正项",
                *_UNIVERSAL_CLOZE_KEYWORDS,
            )
            ok = any(k in student_fill for k in keywords) or _cloze_matches_expected_concept(
                raw_fill, expected_concept
            )
            fail_label = "关键策略与前提" if non_series is not None else "关键判别法与前提"
            return {
                "is_correct": ok,
                "feedback": "回答命中关键转折点！" if ok else f"还差一点点：请对照下方补丁再补一次{fail_label}。",
            }
        return {}

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        if "problem statement ocr" in system_prompt.lower():
            return {
                "latex_statement": "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
                "extracted_reference_proof": "",
                "domain_hint": "Number Theory",
            }
        return {
            "transcription": "[离线模拟草稿识别] 试着直接比较 1/n^2，但在分母减项处卡住。",
            "crossed_out_notes": ["(n+1)/(n^3-n) <= (n+1)/n^3 (划掉)"],
            "hesitation_clues": ["在不等号处有明显涂改"],
        }
