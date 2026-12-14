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
        if "student profile" in sp:
            return {
                "dominant_intuitions": ["prefers_direct_algebraic_bound", "checks_dominant_term"],
                "common_blindspots": ["forgets_positivity_hypothesis", "inequality_direction_flip"],
                "preferred_tone": "intuitive_step_by_step",
                "summary": "倾向先直接放缩或看主导项，但容易忽略正项/单调性前提及分母减项后的不等号方向。",
            }
        if "cued recall" in sp:
            return {
                "questions": [
                    "你刚才在草稿里停顿/涂改的地方，当时脑子里原本想试哪一种判别法？",
                    "删掉那一步是因为你觉得放缩方向反了，还是不确定条件是否满足？",
                ]
            }
        if "micro-probe" in sp:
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
            try:
                student_fill = str(json.loads(user_prompt).get("student_fill", "")).lower()
            except Exception:  # noqa: BLE001
                student_fill = user_prompt.lower()
            ok = any(
                k in student_fill
                for k in (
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
                )
            )
            return {
                "is_correct": ok,
                "feedback": "回答命中关键转折点！" if ok else "还差一点点：请对照下方补丁再补一次关键判别法与前提。",
            }
        return {}

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        return {
            "transcription": "[离线模拟草稿识别] 试着直接比较 1/n^2，但在分母减项处卡住。",
            "crossed_out_notes": ["(n+1)/(n^3-n) <= (n+1)/n^3 (划掉)"],
            "hesitation_clues": ["在不等号处有明显涂改"],
        }
