from __future__ import annotations

import json
import os
import re
from typing import Literal, Protocol

from openai import OpenAI

from mat139_tutor.mock_en_templates import EN_DIFF_TEMPLATES, EN_REPAIRS, EN_STRATEGY_LABELS

_FENCE_ALL_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*(.*?)\s*```", re.DOTALL)
_UNSET_API_KEYS = {"", "your-api-key-here", "replace_with_your_api_key"}
# Double-escape single backslashes before explicit LaTeX commands starting with JSON control letters (b,f,n,r,t)
_LATEX_CONTROL_CMD_RE = re.compile(
    r"(?<!\\)\\(?=(?:"
    r"bar|begin|beta|binom|bmod|bot|boxed|bullet|boldsymbol|bigg?[lrm]?|Bigg?[lrm]?|"
    r"fbox|flat|forall|frac|"
    r"nabla|natural|neg|neq|newline|nexists|nleq|ngeq|nmid|notin|"
    r"rangle|rceil|rfloor|rho|right|rightarrow|Rightarrow|rvert|rVert|rbrace|root|"
    r"tau|text[a-z]*|tfrac|theta|Theta|tilde|times|top|triangle[a-z]*"
    r")(?![A-Za-z])"
    r"|(?:bf|rm|nu|to|tan|ne)(?=\s*[\\{(_^0-9]|\s*[a-z]\b\s*[=<>)])"
    r"|not(?=[^A-Za-z]))"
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
    "分划",
    "上下和",
    "可积",
    "反常积分",
    "余项",
    "连续",
    "一致连续",
    "中值定理",
    "夹逼",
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
    "darboux",
    "partition",
    "upper sum",
    "lower sum",
    "ftc",
    "fundamental theorem",
    "improper",
    "taylor",
    "remainder",
    "lagrange",
    "continuity",
    "continuous",
    "ivt",
    "evt",
    "uniform",
    "lipschitz",
    "fermat",
    "squeeze",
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


_CALCULUS_DOMAIN_MARKERS = (
    "mat139",
    "mat137",
    "calculus",
    "series",
    "darboux",
    "ftc",
    "improper",
    "taylor",
    "limits",
    "continuity",
    "derivatives",
    "mvt",
)


def _is_calculus_context(user_prompt: str) -> bool:
    data = _parse_json_dict_safe(user_prompt)
    if data is None:
        return True
    domain = str(data.get("domain") or "").strip().lower()
    if not domain:
        return True
    if any(marker in domain for marker in _CALCULUS_DOMAIN_MARKERS):
        return True
    problem_text = str(data.get("problem") or data.get("latex_statement") or "")
    return "\\sum" in problem_text or "\\int" in problem_text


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


def _extract_non_calculus_context(user_prompt: str) -> dict | None:
    if _is_calculus_context(user_prompt):
        return None
    return _extract_non_series_context(user_prompt)


def _extract_mock_lang(system_prompt: str, user_prompt: str) -> str:
    data = _parse_json_dict_safe(user_prompt)
    if data is not None:
        raw_lang = str(data.get("lang") or "").strip().lower()
        if raw_lang.startswith("en"):
            return "en"
        if raw_lang.startswith("zh"):
            return "zh"
    sp_low = (system_prompt or "").lower()
    if "respond in english" in sp_low or "output in english" in sp_low:
        return "en"
    return "zh"


def _humanize_strategy_label(raw: str, lang: str = "zh") -> str:
    cleaned = (raw or "").strip()
    is_en = (lang or "").lower().startswith("en")
    if not cleaned:
        return "Unfold definitions step by step" if is_en else "按定义逐步展开推导"
    if is_en:
        if cleaned.lower() in EN_STRATEGY_LABELS:
            return EN_STRATEGY_LABELS[cleaned.lower()]
        if "_" in cleaned and cleaned.isascii():
            return cleaned.replace("_", " ").title()
        return cleaned
    mapping = {
        "single_point_refinement_induction": "单点加细与归纳构造 (Partition Refinement)",
        "darboux_criterion": "Darboux ε-可积准则 (U(f,P) - L(f,P) < ε)",
        "darboux_integrability": "Darboux 上/下和与可积准则",
        "ftc_part1": "微积分基本定理 Part 1 + 链式法则",
        "ftc_part2": "微积分基本定理 Part 2（分段连续核验）",
        "ftc_antiderivative": "微积分基本定理 (FTC I / II)",
        "mvt_for_integrals": "积分中值定理 (EVT + IVT)",
        "integral_inequality": "积分单调性与不等式估计",
        "improper_limit_def": "反常积分极限定义与奇点拆分",
        "improper_dct_lct": "反常积分比较判别法 (DCT / LCT)",
        "taylor_error_bound": "Taylor Lagrange 余项误差估计",
        "power_series_endpoints": "幂级数收敛半径与两端点独立检验",
        "epsilon_delta": "ε-δ 定义与量词控界",
        "sequential_dne": "双序列判别法证极限不存在",
        "squeeze_theorem": "夹逼定理 (Squeeze Theorem)",
        "mct_and_induction": "数学归纳法与单调有界定理 (MCT)",
        "continuity_ivt_evt": "连续性、IVT/EVT 与一致连续",
        "mvt_rolle": "Rolle 定理与拉格朗日中值定理 (MVT)",
        "ivt_plus_rolle": "IVT（存在性）+ Rolle（唯一性）两步法",
        "diff_implies_cont": "导数差商定义与可微必连续",
        "fermat_and_lhopital_guard": "Fermat 局部极值与 L'Hôpital 前提核验",
        "supremum_card": "上确界两步证法（上界 + ε-最小上界）",
    }
    if cleaned.lower() in mapping:
        return mapping[cleaned.lower()]
    if "_" in cleaned and cleaned.isascii():
        return cleaned.replace("_", " ").title()
    return cleaned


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
    elif any(
        k in low
        for k in (
            "darboux",
            "riemann",
            "upper sum",
            "lower sum",
            "partition",
            "ftc",
            "fundamental theorem",
            "improper",
            "taylor",
            "lagrange",
            "\\int",
            "积分",
            "分划",
            "余项",
        )
    ):
        domain = "MAT139H5 · Integral Calculus"
    elif any(k in low for k in ("\\sum", "infinite series", "p-series", "级数")):
        domain = "MAT139H5 · Infinite Series"
    elif any(k in low for k in ("subspace", "linear", "matrix", "vector", "eigen", "kernel", "线性", "子空间")):
        domain = "Linear Algebra"
    elif any(k in low for k in ("even", "odd", "prime", "divid", "integer", "mod", "偶数", "奇数", "素数", "整除")):
        domain = "Number Theory"
    elif any(
        k in low
        for k in (
            "epsilon",
            "delta",
            "continuous",
            "continuity",
            "supremum",
            "rolle",
            "mvt",
            "ivt",
            "evt",
            "differentiable",
            "derivative",
            "uniformly",
            "lipschitz",
            "l'hopital",
            "连续",
            "上确界",
            "中值定理",
            "可微",
        )
    ):
        domain = "MAT137H5 · Differential Calculus"
    elif any(k in low for k in ("induction", "recursive", "fibonacci", "归纳", "递推")):
        domain = "MAT137H5 · Logic, Induction & Limits"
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


def _build_mock_intake_payload(user_prompt: str, *, is_en: bool = False) -> dict:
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
        "worked_examples": (
            [
                {
                    "title": f"{domain} Worked Example 1: Minimal Prototype",
                    "statement_latex": f"Warm-up prototype ({domain}): prove the core claim under simplified parameters.",
                    "key_idea": "State all definitions and hypotheses explicitly before manipulating expressions.",
                    "short_proof": f"Assume the given hypotheses hold. Unfold the core {domain} definitions, verify boundary conditions, and deduce the target claim step by step.",
                },
                {
                    "title": f"{domain} Worked Example 2: Common Trap Contrast",
                    "statement_latex": f"Follow-up example ({domain}): prove the claim when an extra domain or boundary constraint is present.",
                    "key_idea": "Do not omit quantifier order or boundary-case checks.",
                    "short_proof": "Explicitly verify every hypothesis and variable domain, then reuse the same main proof structure to conclude rigorously.",
                },
            ]
            if is_en
            else [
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
            ]
        ),
    }


def _build_mock_similar_payload(user_prompt: str, *, is_en: bool = False) -> dict:
    payload = _parse_json_dict_safe(user_prompt) or {}
    title = str(payload.get("title") or ("Math Proof" if is_en else "数学证明")).strip()
    domain = str(payload.get("domain") or "General Mathematics").strip()
    stmt = str(payload.get("latex_statement") or "").strip()
    existing_count = len(payload.get("existing_statements") or [])
    idx = existing_count + 1
    strategies = _mock_str_list(payload.get("valid_strategies")) or ["direct_proof"]
    checks = _mock_str_list(payload.get("mandatory_checks")) or (
        [
            "Explicitly verify all given hypotheses and variable domains",
            "Justify every step with a clear mathematical reason",
        ]
        if is_en
        else [
            "显式核验所有题设前提与变量定义域",
            "每步推导均给出明确数学依据",
        ]
    )
    skill = str(payload.get("skill_category") or "general_proof_strategy")
    if is_en:
        return {
            "title": f"Similar Problem #{idx}: {title}",
            "domain": domain,
            "latex_statement": f"(Similar Practice #{idx} · {domain}) Prove the analogous statement after rescaling the parameter to $k = {idx + 1}$ while preserving the structure of: {stmt}",
            "assumptions": _mock_str_list(payload.get("assumptions")) or [f"Parameter $k = {idx + 1} > 0$ satisfies all original hypotheses"],
            "goal": str(payload.get("goal") or "Prove the analogous conclusion rigorously"),
            "proof_methods": strategies,
            "valid_strategies": strategies,
            "mandatory_checks": checks,
            "common_misconceptions": _mock_str_list(payload.get("common_misconceptions")) or ["Overlooking hypothesis checks after rescaling parameters"],
            "skill_category": skill,
            "ai_reference_proof": (
                f"Step 1: State all hypotheses and verify domain/boundary conditions for $k = {idx + 1}$. "
                f"Step 2: Apply `{strategies[0]}` to develop the core proof chain. "
                "Step 3: Conclude the target statement rigorously."
            ),
            "variant": {
                "title": f"Similar Problem #{idx} · Transfer Variant",
                "latex_statement": f"(Transfer Variant #{idx} · {domain}) Replace the constant by a general integer $m \\ge 2$ and prove the analogous result using the same framework.",
                "assumptions": ["$m \\ge 2$ is an integer satisfying the stated hypotheses"],
                "goal": "Prove the statement holds for general $m \\ge 2$",
                "reference_proof": f"Verify all mandatory hypotheses for $m \\ge 2$, then apply `{strategies[0]}` step by step to conclude.",
                "mandatory_checks": checks,
            },
        }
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


def _build_strategy_signal_text(user_prompt: str) -> tuple[str, list[str], str]:
    """Extract ONLY problem-defining text (ignoring student_draft / master_cot) for draft-immune routing."""
    data = _parse_json_dict_safe(user_prompt)
    if data is None:
        return user_prompt.lower(), [], ""
    domain = str(data.get("domain") or "").lower()
    strategies = [s.lower() for s in _mock_str_list(data.get("valid_strategies"))]
    methods = [m.lower() for m in _mock_str_list(data.get("proof_methods"))]
    parts = [
        str(data.get("title") or ""),
        str(data.get("problem") or data.get("latex_statement") or ""),
        str(data.get("reference_proof") or ""),
        str(data.get("patch_family") or ""),
        str(data.get("goal") or ""),
        " ".join(_mock_str_list(data.get("assumptions"))),
        " ".join(strategies),
        " ".join(methods),
    ]
    return "\n".join(parts).lower(), strategies + methods, domain


def _detect_mock_strategy(user_prompt: str) -> str:
    low, strat_tags, domain = _build_strategy_signal_text(user_prompt)
    strat_set = set(strat_tags)
    primary_strat = strat_tags[0] if strat_tags else ""

    def _route_series() -> str:
        if "\\sin(n)" in low or "\\cos^2(n)" in low or "dct_bounded_oscillation" in low:
            return "dct_oscillation"
        if "(-1)" in low or primary_strat == "alternating_series" or "alternating_series" in strat_set or "alternating series" in low:
            return "ast"
        if primary_strat == "root_test" or "root_test_nth_power" in low or "(\\ln n)^n" in low:
            return "root"
        if primary_strat == "ratio_test" or "n!" in low or "ratio_test" in strat_set or "ratio test" in low:
            return "ratio"
        if "root_test" in strat_set or "root test" in low:
            return "root"
        if "\\ln(n)" in low or "(\\ln n)^2" in low or "integral_test" in strat_set or "integral test" in low:
            return "integral"
        if "divergence_test" in strat_set or "divergence test" in low or "(1 + \\frac{1}{n})^n" in low:
            return "divergence"
        if (
            "\\sqrt{n^2 - 1}" in low
            or "dct_lower_bound" in low
            or ("direct comparison" in low and "harmonic" in low and "limit comparison" not in low)
        ):
            return "dct_lower_bound"
        return "lct"

    # Domain-first fast lanes so cross-topic remarks (e.g. L'Hopital inside a series proof,
    # or "without circularly invoking FTC" inside Zero Derivative Theorem) never hijack routing.
    if "infinite series" in domain:
        return _route_series()
    if "darboux" in domain:
        return "darboux_integrability"
    if "derivatives" in domain:
        return "mvt_rolle"
    if "continuity" in domain or "supremum" in domain:
        return "continuity_ivt_evt"
    if "improper" in domain:
        if any(
            k in low
            for k in (
                "lagrange remainder",
                "taylor",
                "radius of convergence",
                "interval of convergence",
                "power series",
                "taylor_error_bound",
                "power_series_endpoints",
            )
        ):
            return "taylor_remainder"
        return "improper_integral"
    if "ftc" in domain or "integral inequalities" in domain:
        if (
            primary_strat in {"ftc_antiderivative", "ftc_part1", "ftc_part2"}
            or any(k in strat_set for k in ("ftc_antiderivative", "ftc_part1", "ftc_part2"))
            or ("fundamental theorem" in low and "mvt_for_integrals" not in strat_set and "integral_inequality" not in strat_set)
        ):
            return "ftc_antiderivative"
        return "integral_inequality"
    if "limits" in domain:
        if (
            "induction_and_sequence" in strat_set
            or "mct_and_induction" in strat_set
            or "induction" in strat_set
            or any(k in low for k in ("mathematical induction", "monotone convergence", "bernoulli", "recursively"))
        ):
            return "induction_and_sequence"
        return "epsilon_delta"

    # Generic fallback when domain is empty or custom-supplied
    if "darboux_integrability" in strat_set or any(
        k in low for k in ("darboux", "upper sum", "lower sum", "u(f, p)", "l(f, p)", "u(f,p)", "l(f,p)", "riemann integr", "dirichlet")
    ):
        return "darboux_integrability"

    if (
        "taylor_remainder" in strat_set
        or "taylor_error_bound" in strat_set
        or "power_series_endpoints" in strat_set
        or any(k in low for k in ("lagrange remainder", "taylor", "radius of convergence", "interval of convergence", "power series"))
    ):
        return "taylor_remainder"

    if (
        "improper_integral" in strat_set
        or "improper_limit_def" in strat_set
        or "improper_dct_lct" in strat_set
        or ("improper" in low and "integral_test" not in strat_set and "integral test" not in low and "\\sum" not in low)
    ):
        return "improper_integral"

    if (
        "ftc_antiderivative" in strat_set
        or "ftc_part1" in strat_set
        or "ftc_part2" in strat_set
        or ("fundamental theorem" in low and "integral_test" not in strat_set)
    ):
        return "ftc_antiderivative"

    if any(k in strat_set for k in ("integral_inequality", "mvt_for_integrals", "cauchy_schwarz", "symmetry_substitution", "ibp_reduction")):
        return "integral_inequality"

    if any(k in strat_set for k in ("induction_and_sequence", "mct_and_induction", "induction")) or any(
        k in low for k in ("mathematical induction", "monotone convergence", "bernoulli", "recursively")
    ):
        return "induction_and_sequence"

    if any(k in strat_set for k in ("mvt_rolle", "ivt_plus_rolle", "mvt_inequality_tool", "diff_implies_cont", "fermat_and_lhopital_guard")) or (
        "\\sum" not in low and any(k in low for k in ("rolle", "mean value theorem", "fermat", "zero derivative", "differentiable"))
    ):
        return "mvt_rolle"

    if any(k in strat_set for k in ("continuity_ivt_evt", "supremum_card", "ivt", "evt")) or any(
        k in low for k in ("uniformly continuous", "uniform continuity", "supremum", "\\sup", "intermediate value", "extreme value", "lipschitz")
    ):
        return "continuity_ivt_evt"

    if any(k in strat_set for k in ("epsilon_delta", "squeeze_theorem", "sequential_dne")) or (
        "\\varepsilon" in low and ("\\delta" in low or "epsilon-n" in low or "squeeze" in low)
    ):
        return "epsilon_delta"

    return _route_series()


class OfflineMockLLMClient:
    """Strategy-aware deterministic local fallback when no API key is configured."""

    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict:
        sp = system_prompt.lower()
        lang = _extract_mock_lang(system_prompt, user_prompt)
        is_en = lang == "en"
        if "similar problem" in sp:
            return _build_mock_similar_payload(user_prompt, is_en=is_en)
        if "problem intake" in sp:
            return _build_mock_intake_payload(user_prompt, is_en=is_en)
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
                "summary": (
                    "Tends to jump to direct algebraic estimates or dominant-term intuition, while occasionally skipping positivity/continuity hypotheses or reversing inequality directions."
                    if is_en
                    else "倾向先直接放缩或看主导项，但容易忽略正项/单调性前提及分母减项后的不等号方向。"
                ),
            }
        non_series = _extract_non_series_context(user_prompt)
        if "cued recall" in sp:
            if non_series is not None:
                domain = str(non_series.get("domain") or "General Mathematics")
                title = str(non_series.get("title") or domain)
                if is_en:
                    return {
                        "questions": [
                            f"While working on this {domain} proof ({title}), which definition or strategy were you planning to use where you paused or edited?",
                            "When you erased or hesitated on that step, were you unsure whether a hypothesis held or stuck on the next logical transition?",
                        ]
                    }
                return {
                    "questions": [
                        f"在解这道 {domain} 题（{title}）时，你刚才停顿或修改的地方原本想用哪一条定义或策略？",
                        "删掉或犹豫那一步，是因为不确定某个前提条件是否满足，还是推导方向卡住了？",
                    ]
                }
            if is_en:
                return {
                    "questions": [
                        "At the place where you paused or edited your draft, which convergence test were you considering first?",
                        "Did you erase that step because the inequality reversed direction, or because you were unsure about a hypothesis?",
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
                strategies = _mock_str_list(non_series.get("valid_strategies")) or (
                    ["Unfold definitions directly"] if is_en else ["展开定义直接推导"]
                )
                checks = _mock_str_list(non_series.get("mandatory_checks")) or (
                    ["Explicitly verify every hypothesis"] if is_en else ["显式核验题设前提"]
                )
                misconceptions = _mock_str_list(non_series.get("common_misconceptions"))
                trap = misconceptions[0] if misconceptions else (
                    "Jump ahead without explicitly verifying hypotheses" if is_en else "直接跳步，暂不专门核验前提"
                )
                if is_en:
                    return {
                        "probes": [
                            {
                                "probe_id": "probe_strategy",
                                "question": f"Facing this {domain} proof, which opening step matches your first instinct?",
                                "options": [
                                    f"Try first: {_humanize_strategy_label(strategies[0], 'en')}",
                                    "Unfold every given definition and the target goal line by line",
                                    "Try proof by contradiction or contrapositive",
                                ],
                            },
                            {
                                "probe_id": "probe_condition",
                                "question": f"Before finalizing a {domain} proof, what do you usually check first?",
                                "options": [
                                    checks[0],
                                    trap,
                                    "Verify variable domains, quantifier order, and edge cases",
                                ],
                            },
                        ]
                    }
                return {
                    "probes": [
                        {
                            "probe_id": "probe_strategy",
                            "question": f"面对这道 {domain} 证明题，你第一直觉更倾向哪一步？",
                            "options": [
                                f"优先尝试：{_humanize_strategy_label(strategies[0], 'zh')}",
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
            if is_en:
                return {
                    "probes": [
                        {
                            "probe_id": "probe_strategy",
                            "question": "Seeing this series proof, what is your natural first instinct?",
                            "options": [
                                "Inspect dominant powers and apply the Limit Comparison Test (LCT)",
                                "Construct an explicit inequality for the Direct Comparison Test (DCT)",
                                "Check the nth-term limit or apply the Ratio Test",
                            ],
                        },
                        {
                            "probe_id": "probe_condition",
                            "question": "Before invoking a comparison test, what do you usually verify first?",
                            "options": [
                                "Explicitly verify that all terms are eventually positive",
                                "Bound directly without writing positivity conditions",
                                "Check whether the terms are eventually decreasing",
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
                    "darboux",
                    "partition",
                    "upper sum",
                    "lower sum",
                    "ftc",
                    "fundamental theorem",
                    "improper",
                    "taylor",
                    "remainder",
                    "lagrange",
                    "continuity",
                    "continuous",
                    "ivt",
                    "evt",
                    "uniform",
                    "lipschitz",
                    "supremum",
                    "mvt",
                    "rolle",
                    "fermat",
                    "squeeze",
                    "induction",
                    "epsilon",
                    "delta",
                    "判别法",
                    "极限",
                    "比较",
                    "分划",
                    "上下和",
                    "可积",
                    "反常积分",
                    "余项",
                    "连续",
                    "一致连续",
                    "中值定理",
                    "夹逼",
                    "上确界",
                    "归纳",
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
            non_calc = _extract_non_calculus_context(user_prompt)
            if non_calc is not None:
                domain = str(non_calc.get("domain") or "General Mathematics")
                title = str(non_calc.get("title") or domain)
                strategies = _mock_str_list(non_calc.get("valid_strategies")) or ["direct proof"]
                checks = _mock_str_list(non_calc.get("mandatory_checks")) or (
                    ["Explicitly verify given hypotheses and variable domains"]
                    if is_en
                    else ["显式核验题设前提与定义作用域"]
                )
                ref_proof = str(non_calc.get("reference_proof") or "Verified formal proof.").strip()
                if is_en:
                    check_line = "; ".join(checks[:2])
                    return {
                        "repaired_cot": (
                            f"Step 1 (Keep Intuition): You already identified the core structure of {domain} ({title}).\n"
                            f"Step 2 (Minimal Edit): Follow '{strategies[0]}' and explicitly verify the mandatory checks: {check_line}.\n"
                            "Step 3: Justify each step clearly and conclude the target statement."
                        ),
                        "formal_proof": ref_proof or "Verified formal proof.",
                    }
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
                "darboux_integrability": (
                    "Step 1 (保留原直觉): 你已抓住了构造分划 $P$ 并比较上和 $U(f, P)$ 与下和 $L(f, P)$ 的核心方向。\n"
                    "Step 2 (最小改动): 先确认 $f$ 在闭区间 $[a, b]$ 上有界，再按 Darboux 准则对任意 $\\varepsilon > 0$ 构造显式分划 $P$ 使 $U(f, P) - L(f, P) < \\varepsilon$（或用分划加细/稠密性严格算出上下确界）。\n"
                    "Step 3: 由此严格推出 $f$ 的可积性（或不可积性）及积分值。"
                ),
                "ftc_antiderivative": (
                    "Step 1 (保留原直觉): 你识别出这是微积分基本定理 (FTC I / II) 的典型应用场景。\n"
                    "Step 2 (最小改动): 先显式验证被积函数在目标闭区间上连续（若有奇点或绝对值须分段拆分），使用 FTC I + 链式法则时不要遗漏外层导数因子。\n"
                    "Step 3: 写出完整严谨的导数或分段定积分推导并收束到结论。"
                ),
                "integral_inequality": (
                    "Step 1 (保留原直觉): 你注意到了利用被积函数大小关系、对称性或分部积分来建立积分不等式/恒等式。\n"
                    "Step 2 (最小改动): 补齐关键前提与桥梁：检查积分区间方向 $a < b$、被积函数连续性/非负性，以及辅助构造（如 EVT+IVT 推积分中值定理、判别式推 Cauchy-Schwarz 或换元 $u=a+b-x$）。\n"
                    "Step 3: 逐步完成不等式或递推关系的严谨证明。"
                ),
                "improper_integral": (
                    "Step 1 (保留原直觉): 你判断出了该反常积分的敛散趋势或奇点位置。\n"
                    "Step 2 (最小改动): 严格按极限定义改写为 $\\lim_{t\\to\\infty}$ 或单侧极限 $\\lim_{t\\to c^{\\pm}}$；遇内部奇点必须拆为两段各自独立检验，遇比较判别须先验证连续非负并单独隔离端点奇点。\n"
                    "Step 3: 计算极限或对接已知 $p$-积分标尺（无穷远 $p>1$、零点旁 $p<1$）得出严谨结论。"
                ),
                "taylor_remainder": (
                    "Step 1 (保留原直觉): 你抓住了用 Taylor 展开或幂级数比值/根值法估算误差或半径的方向。\n"
                    "Step 2 (最小改动): 写明 Lagrange 余项 $R_n(x) = \\frac{f^{(n+1)}(c)}{(n+1)!}(x-a)^{n+1}$ 中未知点 $c$ 所在区间并给出 $|f^{(n+1)}(c)|$ 的一致上界；若为幂级数收敛域，必须将左右两个端点分别代入原级数单独检验。\n"
                    "Step 3: 完整给出误差界证明或包含准确开闭端点的收敛区间。"
                ),
                "epsilon_delta": (
                    "Step 1 (保留原直觉): 你在草稿中已找到 $|f(x)-L|$ 与 $|x-a|$ 之间的缩放联系。\n"
                    "Step 2 (最小改动): 严格遵守量词顺序：先写“任取 $\\varepsilon > 0$”，再给出仅依赖 $\\varepsilon$（绝不依赖 $x$）的 $\\delta = \\min\\{1, \\dots\\}$ 或夹逼双边不等式（注意 $x \\neq a$ 与符号绝对值）。\n"
                    "Step 3: 从 $0 < |x - a| < \\delta$ 正向推导出 $|f(x) - L| < \\varepsilon$（或由夹逼/两列反例证毕）。"
                ),
                "continuity_ivt_evt": (
                    "Step 1 (保留原直觉): 你识别出本题核心在于连续性、IVT/EVT、一致连续或上确界刻画。\n"
                    "Step 2 (最小改动): 显式验证闭区间连续前提与端点边界情形；证明一致连续时 $\\delta$ 不可依赖 $x, y$（反证则给出显式 $\\varepsilon_0$ 与序列对）；证明 $\\sup$ 须同时完成“上界 + $\\varepsilon$-最小上界”两步。\n"
                    "Step 3: 逐条补齐逻辑衔接并完成严谨证明。"
                ),
                "mvt_rolle": (
                    "Step 1 (保留原直觉): 你联想到用导数与 Rolle / MVT 建立根的唯一性或函数不等式。\n"
                    "Step 2 (最小改动): 明确验证“闭区间连续、开区间可微”前提；唯一实根须拆成 IVT（存在）+ Rolle 反证（唯一）；MVT 不等式须单独交代退化情形 $x = y$；零导数定理须确认区间连通性。\n"
                    "Step 3: 补齐全部情形与前提后得出完整结论。"
                ),
                "induction_and_sequence": (
                    "Step 1 (保留原直觉): 你识别出本题需要数学归纳法或单调有界定理 (MCT)。\n"
                    "Step 2 (最小改动): 核验准确的起始基例 $n_0$，在归纳步固定任意 $k \\ge n_0$ 显式使用归纳假设与正性/下界条件；递推数列必须先证单调有界由 MCT 确保极限存在，再两边取极限并排除不合区间的根。\n"
                    "Step 3: 形成无循环论证的完整证明。"
                ),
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
            payload = _parse_json_dict_safe(user_prompt) or {}
            ref_proof = str(payload.get("reference_proof") or "Verified formal proof.").strip()
            chosen_repair = EN_REPAIRS[strat] if is_en else repairs[strat]
            return {
                "repaired_cot": chosen_repair,
                "formal_proof": ref_proof or "Verified formal proof.",
            }
        if "augment" in sp:
            if is_en:
                return {
                    "draft_cot": "Identified the dominant structure and attempted a direct bound, then got stuck on hypotheses or inequality direction.",
                    "aligned_correct_cot": "Retained the opening intuition, explicitly verified every required hypothesis, and completed the proof rigorously.",
                }
            return {
                "draft_cot": "先看最高次项猜测收敛，试着直接放缩但卡在前提或方向上。",
                "aligned_correct_cot": "保留起手直觉，补齐判别法硬前提后严谨证毕。",
            }
        if "thinking diff" in sp:
            non_calc = _extract_non_calculus_context(user_prompt)
            if non_calc is not None:
                domain = str(non_calc.get("domain") or "General Mathematics")
                title = str(non_calc.get("title") or domain)
                strategies = _mock_str_list(non_calc.get("valid_strategies")) or ["direct_proof"]
                checks = _mock_str_list(non_calc.get("mandatory_checks")) or (
                    ["Explicitly verify all hypotheses"] if is_en else ["显式核验题设前提"]
                )
                misconceptions = _mock_str_list(non_calc.get("common_misconceptions"))
                skill = str(non_calc.get("skill_category") or "general_proof_strategy").strip()
                patch_family = str(non_calc.get("patch_family") or skill).strip()
                patch_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", patch_family.lower()).strip("_") or "general_proof"
                if is_en:
                    avoid = misconceptions[0] if misconceptions else "Skipping definition unfolding or omitting mandatory hypotheses"
                    do_instead = f"Use '{strategies[0]}' and first verify: {'; '.join(checks[:2])}"
                    return {
                        "thinking_diff": [
                            {
                                "step_index": 1,
                                "kind": "keep",
                                "student_segment": f"Identified the core objects and structure in {title}",
                                "master_segment": "Keep your opening intuition: it already targets the right proof entry point",
                                "rationale": "Solid opening direction—no need to restart from scratch",
                            },
                            {
                                "step_index": 2,
                                "kind": "minimal_edit",
                                "student_segment": avoid,
                                "master_segment": do_instead,
                                "rationale": f"Explicitly verifying mandatory checks in {domain} closes the logical gap",
                            },
                        ],
                        "if_then_patch": {
                            "patch_id": f"patch_{patch_slug}",
                            "trigger_when": f"When solving {domain} proof problems like '{title}'",
                            "avoid_habit": avoid,
                            "do_instead": do_instead,
                        },
                        "think_column": [
                            f"Draft intuition: identify the hypotheses and target structure in {domain}",
                            f"Minimal pivot: {do_instead}",
                            "Check every quantifier, domain, and logical transition before concluding",
                        ],
                        "formal_column": [
                            f"State the given assumptions and core definitions in {domain}.",
                            f"Verify explicitly: {'; '.join(checks[:2])}.",
                            "Complete the rigorous chain of implications and state the final conclusion.",
                        ],
                        "cloze_prompt": f"When completing this {domain} proof, which mandatory hypothesis check must be stated explicitly?",
                        "cloze_expected_concept": f"{strategies[0]}; {checks[0]}",
                    }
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
                "darboux_integrability": {
                    "patch_id": "patch_darboux_criterion",
                    "trigger_when": "按 Darboux 定义证明函数可积性、不可积性或上/下和不等式时",
                    "avoid_habit": "直接跳用 FTC 或只用等距黎曼和极限代替任意分划的上/下和差",
                    "do_instead": "先确认 $f$ 在 $[a, b]$ 上有界，再构造显式分划 $P$ 使 $U(f, P) - L(f, P) < \\varepsilon$（或对任意分划算出上下确界）",
                    "student_seg": "跳过有界性与分划 $P$ 构造，直接凭直观面积或 FTC 下结论",
                    "master_seg": "按 Darboux $\\varepsilon$-准则显式给出分划 $P$ 并证明 $U(f, P) - L(f, P) < \\varepsilon$",
                    "rationale": "Darboux 可积性的证明必须落到显式分划的上/下和估计，绝不能循环引用 FTC",
                    "cloze": "用 Darboux 准则证明有界函数 $f$ 在 $[a, b]$ 上可积时，对任意 $\\varepsilon > 0$ 需要构造分划 $P$ 满足什么不等式？",
                    "concept": "Darboux 准则：存在分划 P 使得 U(f, P) - L(f, P) < epsilon",
                },
                "ftc_antiderivative": {
                    "patch_id": "patch_ftc_hypotheses",
                    "trigger_when": "使用微积分基本定理 FTC Part 1（变限积分求导）或 FTC Part 2（牛顿-莱布尼茨）时",
                    "avoid_habit": "不检查被积函数在区间上是否连续，或在变限积分求导时漏乘链式法则因子",
                    "do_instead": "先显式验证被积函数连续性（遇无穷间断点或绝对值先分段拆分），变限积分求导时严格套用 FTC I + 链式法则",
                    "student_seg": "跳过连续性检查或遗漏上下限求导的链式法则因子",
                    "master_seg": "先验明被积函数连续性，再套用 FTC I + 链式法则（或分段应用 FTC II）",
                    "rationale": "连续性是 FTC I/II 的硬前提，漏乘链式法则因子是变限积分求导最高频失误",
                    "cloze": "在套用 FTC Part 1 或 Part 2 之前，必须先核验被积函数的哪条核心前提？",
                    "concept": "被积函数在闭区间上连续 (FTC) 且变限求导乘链式法则因子",
                },
                "integral_inequality": {
                    "patch_id": "patch_integral_inequality_bridge",
                    "trigger_when": "证明积分中值定理、积分单调估计、对称换元或 Cauchy-Schwarz / 分部递推时",
                    "avoid_habit": "忽略区间方向 $a < b$、非负性前提或直接把 $|\\int f|$ 放缩过程跳步",
                    "do_instead": "显式验证连续性/非负性与 $a < b$，利用 EVT+IVT、$-|f| \\le f \\le |f|$ 或二次判别式建立桥梁",
                    "student_seg": "直接写不等式结论而未核验非负性或中间构造",
                    "master_seg": "补齐区间方向与连续/非负前提，并写出清晰的辅助构造（如 EVT+IVT 或二次非负多项式）",
                    "rationale": "积分不等式证明的严谨性取决于前提符号与中间桥梁是否完整",
                    "cloze": "证明积分不等式或积分中值定理时，通常依赖哪些核心前提与定理桥梁？",
                    "concept": "连续性、非负性、积分单调性及 EVT/IVT（或判别式）",
                },
                "improper_integral": {
                    "patch_id": "patch_improper_limit_and_split",
                    "trigger_when": "判断 Type I（无穷限）或 Type II（无界奇点）反常积分敛散性时",
                    "avoid_habit": "直接把 $\\infty$ 代入原函数、用对称抵消（柯西主值）代替双侧独立极限，或忽略 $0$ 处奇点直接比较",
                    "do_instead": "先改写为显式极限 $\\lim_{t\\to\\infty}$ 或 $\\lim_{t\\to c^{\\pm}}$；内部奇点须拆两段各自独立收敛；比较判别先验连续非负并拆开 $[0,1]$ 与 $[1,\\infty)$",
                    "student_seg": "漏写极限符号或对内部奇点直接套 FTC / 对称抵消",
                    "master_seg": "在奇点处拆分为两段独立单侧极限，或验证连续非负后与已知 $p$-积分比较",
                    "rationale": "反常积分收敛要求每一段奇点极限都各自有限存在，绝不能混同柯西主值",
                    "cloze": "遇到含内部奇点的反常积分时，为什么不能直接套 FTC 或对称抵消，应该怎么做？",
                    "concept": "在奇点处拆分为两段独立反常积分，用单侧极限分别检验收敛性",
                },
                "taylor_remainder": {
                    "patch_id": "patch_taylor_lagrange_and_endpoints",
                    "trigger_when": "用 Taylor Lagrange 余项证明误差界，或求幂级数收敛区间时",
                    "avoid_habit": "把 Lagrange 余项里的未知点 $c$ 误当成固定端点 $a$，或求出幂级数半径 $R$ 后漏检两个端点",
                    "do_instead": "明确指出 $c$ 介于 $a$ 与 $x$ 之间并在整段区间上界定 $|f^{(n+1)}(c)| \\le M$；幂级数则将 $x = a \\pm R$ 分别代入原级数用常规判别法逐一检验",
                    "student_seg": "漏写 $c$ 的范围或省略幂级数端点检验",
                    "master_seg": "界定区间上 $|f^{(n+1)}(c)|$ 的一致上界（或分别代入两端点独立判定敛散）",
                    "rationale": "Lagrange 余项中的 $c$ 位置未知，且比值法在幂级数两端点给出 $L = 1$ 必然失效",
                    "cloze": "用 Taylor Lagrange 余项估计误差时，如何处理未知点 $c$？（或求幂级数收敛区间时半径之后还必须做什么？）",
                    "concept": "对 c 所在区间求 |f^{(n+1)}(c)| 的一致上界；幂级数须逐一检验两个端点",
                },
                "epsilon_delta": {
                    "patch_id": "patch_epsilon_delta_quantifier",
                    "trigger_when": "按 $\\varepsilon$-$\\delta$ / $\\varepsilon$-$N$ 定义证明极限或用夹逼定理处理震荡乘积时",
                    "avoid_habit": "把倒推草稿当正式证明、让 $\\delta$ 依赖未知变量 $x$，或对无极限震荡因子非法拆乘积",
                    "do_instead": "严格按“任取 $\\varepsilon > 0$ $\\to$ 构造仅含 $\\varepsilon$ 的 $\\delta = \\min\\{1, \\dots\\}$ $\\to$ 正向推导”书写（震荡乘积改用夹逼定理并注意 $|x|$）",
                    "student_seg": "让 $\\delta$ 依赖 $x$ 或直接倒推书写",
                    "master_seg": "先用 $|x-a|<1$ 把多余因子换成常数 $M$，取 $\\delta = \\min\\{1, \\varepsilon/M\\}$ 正向推导",
                    "rationale": "量词顺序要求 $\\delta$ 在 $x$ 之前确定，只能依赖 $\\varepsilon$ 而不能含 $x$",
                    "cloze": "在非线性 $\\varepsilon$-$\\delta$ 证明中，为什么不能取 $\\delta = \\varepsilon/|x+3|$，应该用什么技巧？",
                    "concept": "delta 不能依赖 x，应先用 |x-a|<1 控界再取 delta = min{1, epsilon/M}",
                },
                "continuity_ivt_evt": {
                    "patch_id": "patch_continuity_ivt_evt_sup",
                    "trigger_when": "运用 IVT/EVT、证明一致连续（或不一致连续）或上确界 $\\varepsilon$-刻画时",
                    "avoid_habit": "漏验闭区间连续前提、在一致连续里让 $\\delta$ 依赖 $x$，或把 $\\sup A$ 误当成属于 $A$ 的最大元",
                    "do_instead": "明确写清闭区间连续与边界等号情形；一致连续取全局 $\\delta(\\varepsilon)$（反证构造序列对）；上确界走“上界 + $\\varepsilon$-最小上界”两步",
                    "student_seg": "跳过闭区间连续核验或误假设上确界属于集合",
                    "master_seg": "补齐闭区间连续与边界情形，并用全局 $\\delta(\\varepsilon)$ 或 $\\varepsilon$-刻画严格推导",
                    "rationale": "IVT/EVT 强依赖闭区间连续，一致连续与上确界强依赖准确量词",
                    "cloze": "应用 IVT/EVT、一致连续或上确界刻画时，最关键不可省略的前提或步骤是什么？",
                    "concept": "闭区间连续、全局 delta(epsilon) 不依赖 x、以及上确界的上界+最小上界两步",
                },
                "mvt_rolle": {
                    "patch_id": "patch_mvt_rolle_hypotheses",
                    "trigger_when": "用 Rolle/MVT 证明唯一实根、全局不等式或零导数常数恒等式时",
                    "avoid_habit": "证唯一根只用 $f'>0$ 忘了 IVT 证存在、MVT 漏处理 $x=y$，或跨不连通定义域套用零导数定理",
                    "do_instead": "先验闭区间连续、开区间可微；唯一根严格拆成 IVT（存在）+ Rolle 反证（唯一）；单独交代 $x=y$ 与连通区间分支",
                    "student_seg": "漏写闭连续开可微前提或遗漏存在性/退化情形",
                    "master_seg": "补齐闭连续开可微，明确拆分 IVT 存在性与 Rolle 唯一性（或分连通区间应用零导数定理）",
                    "rationale": "Rolle/MVT 与零导数定理都严格依赖区间连通性及端点秩序",
                    "cloze": "用 IVT + Rolle 证明方程有且仅有一个实根时，哪两步缺一不可？",
                    "concept": "IVT 证明至少存在一个根 + Rolle 反证证明至多一个根（并验闭连续开可微）",
                },
                "induction_and_sequence": {
                    "patch_id": "patch_induction_mct_order",
                    "trigger_when": "用数学归纳法证明 $n \\ge n_0$ 命题或用单调有界定理 (MCT) 求递推数列极限时",
                    "avoid_habit": "起错基例 $n_0$、把归纳假设写成“对所有 $k$ 成立”，或在证明极限存在前就先解 $L = f(L)$",
                    "do_instead": "精准验证 $n = n_0$ 基例并固定任意 $k \\ge n_0$ 完成归纳步；递推数列必须先证有界+单调，由 MCT 断言极限存在后再求解并舍根",
                    "student_seg": "未先证单调有界就假设极限存在（或基例起错）",
                    "master_seg": "先验基例 $n_0$ 与归纳步（或先证有界单调由 MCT 得极限存在），再完成收尾",
                    "rationale": "循环假设极限存在或跳漏基例起点都会导致整段证明失效",
                    "cloze": "求递推数列极限时，为什么必须先用单调有界定理 (MCT) 再对递推式两边取极限？",
                    "concept": "必须先证单调有界由 MCT 保证极限存在，才能避免循环论证并求解 L",
                },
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
            tpl = EN_DIFF_TEMPLATES[strat] if is_en else templates[strat]
            is_series_strat = strat in {
                "dct_oscillation",
                "dct_lower_bound",
                "ratio",
                "integral",
                "ast",
                "divergence",
                "root",
                "lct",
            }
            payload_obj = _parse_json_dict_safe(user_prompt) or {}
            checks = _mock_str_list(payload_obj.get("mandatory_checks"))
            if is_en:
                if is_series_strat:
                    keep_student = "Inspected the dominant term structure and convergence behavior"
                    keep_master = "Keep this intuition: it immediately identifies the right comparison benchmark"
                    think_open = "Draft intuition: identify dominant growth or sign structure"
                    think_close = "Verify all hypotheses and state the final convergence conclusion"
                    formal_col = [
                        "Explicitly verify every required hypothesis of the chosen test.",
                        "Compute the required limit, inequality, or improper integral and compare against the threshold.",
                        "Cite the theorem by name and state the final convergence/divergence conclusion.",
                    ]
                else:
                    domain_label = str(payload_obj.get("domain") or "Calculus Proof").strip()
                    keep_student = f"Identified the core objects, definitions, and target goal in {domain_label}"
                    keep_master = "Keep this opening intuition: it already locks onto the right proof entry point"
                    think_open = f"Draft intuition: unfold {domain_label} definitions and quantifiers"
                    think_close = "Verify all edge cases and theorem hypotheses, then close the argument"
                    formal_col = [
                        f"State the given assumptions and core definitions in {domain_label}.",
                        *(checks[:2] if checks else ["Verify every theorem hypothesis and complete the key bound/construction."]),
                        "Link each verified step clearly to the target conclusion.",
                    ]
                keep_rationale = "Your opening direction is solid and worth keeping"
                pivot_prefix = "Minimal pivot: "
            elif is_series_strat:
                keep_student = "先观察通项主导结构与收敛趋势"
                keep_master = "保留这个直觉：它帮你锁定了核心比较对象"
                think_open = "草稿直觉：先识别主导结构或符号特征"
                think_close = "补齐前提并收尾写出结论"
                formal_col = [
                    "显式验证所选判别法的全部前提条件。",
                    "计算所需极限/不等式/积分，并明确与临界值比较。",
                    "引用定理名称写出最终敛散结论。",
                ]
                keep_rationale = "起手方向准确，无需推翻重来"
                pivot_prefix = "最小转折："
            else:
                domain_label = str(payload_obj.get("domain") or "微积分证明").strip()
                keep_student = f"先识别 {domain_label} 中的核心对象、定义与待证目标结构"
                keep_master = "保留这个起手直觉：它已帮你锁定了正确的证明入口"
                think_open = f"草稿直觉：展开 {domain_label} 题设定义与关键量词"
                think_close = "核对所有边界条件与定理前提后收束到目标结论"
                formal_col = [
                    f"写出题设条件与 {domain_label} 核心定义。",
                    *(checks[:2] if checks else ["逐条验证所用定理的硬前提并完成关键放缩/构造。"]),
                    "将各步衔接起来，明确写出最终待证结论。",
                ]
                keep_rationale = "起手方向准确，无需推翻重来"
                pivot_prefix = "最小转折："
            return {
                "thinking_diff": [
                    {
                        "step_index": 1,
                        "kind": "keep",
                        "student_segment": keep_student,
                        "master_segment": keep_master,
                        "rationale": keep_rationale,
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
                    think_open,
                    f"{pivot_prefix}{tpl['master_seg']}",
                    think_close,
                ],
                "formal_column": formal_col,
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
            if is_en:
                return {
                    "is_correct": ok,
                    "feedback": (
                        "Spot on! You nailed the key proof pivot."
                        if ok
                        else "Almost there—review the If-Then patch below and fill in the key strategy and mandatory hypothesis."
                    ),
                }
            fail_label = "关键策略与前提" if non_series is not None else "关键判别法与前提"
            return {
                "is_correct": ok,
                "feedback": "回答命中关键转折点！" if ok else f"还差一点点：请对照下方补丁再补一次{fail_label}。",
            }
        return {}

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        sp_low = (system_prompt or "").lower()
        if "problem statement ocr" in sp_low:
            return {
                "latex_statement": "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
                "extracted_reference_proof": "",
                "domain_hint": "Number Theory",
            }
        if "respond in english" in sp_low or "output in english" in sp_low:
            return {
                "transcription": "[Offline mock OCR] Tried direct comparison with 1/n^2, then got stuck on the subtracted term in the denominator.",
                "crossed_out_notes": ["(n+1)/(n^3-n) <= (n+1)/n^3 (crossed out)"],
                "hesitation_clues": ["Visible erasure around the inequality sign"],
            }
        return {
            "transcription": "[离线模拟草稿识别] 试着直接比较 1/n^2，但在分母减项处卡住。",
            "crossed_out_notes": ["(n+1)/(n^3-n) <= (n+1)/n^3 (划掉)"],
            "hesitation_clues": ["在不等号处有明显涂改"],
        }
