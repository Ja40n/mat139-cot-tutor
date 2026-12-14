from __future__ import annotations

import json
import os
import re
from typing import Literal, Protocol

from openai import OpenAI

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_UNSET_API_KEYS = {"", "your-api-key-here", "replace_with_your_api_key"}
_LATEX_CONTROL_CMD_RE = re.compile(
    r"(?<!\\)\\(?=(?:frac|forall|beta|binom|big|bar|begin|rho|right|rightarrow|theta|times|to|tan|text|neq|nabla|nu|newline)\b)"
)
_INVALID_JSON_ESCAPE_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _repair_unescaped_latex(text: str) -> str:
    """Double-escape single backslashes before LaTeX commands inside LLM JSON output."""
    fixed = _LATEX_CONTROL_CMD_RE.sub(r"\\\\", text)
    fixed = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", fixed)
    return fixed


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
    """Parse JSON from raw LLM text, stripping Markdown fences and repairing unescaped LaTeX."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")
    match = _FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()

    def _loads_slice(candidate: str) -> object:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            return json.loads(candidate[start : end + 1])

    repaired = _repair_unescaped_latex(text)
    try:
        parsed = _loads_slice(repaired)
    except json.JSONDecodeError:
        parsed = _loads_slice(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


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


class OfflineMockLLMClient:
    """Deterministic local fallback when no API key is configured yet (for UI demo & dry runs)."""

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
                for k in ("step", "lct", "limit", "comparison", "ratio", "integral", "converg", "diverg", "判别法", "极限")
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
            return {
                "repaired_cot": (
                    "Step 1 (保留原直觉): 你注意到了主导项行为类似 p-级数。\n"
                    "Step 2 (最小改动): 不要强行写直接不等式，改用极限比较判别法 (LCT)，先验证 a_n > 0, b_n > 0。\n"
                    "Step 3: 计算极限 lim a_n / b_n 为有限正数，由已知 p-级数敛散性得出结论。"
                ),
                "formal_proof": "Verified formal proof based on Limit Comparison Test.",
            }
        if "augment" in sp:
            return {
                "draft_cot": "先看最高次项猜测收敛，试着直接放缩但卡在分母减项方向。",
                "aligned_correct_cot": "保留主导项直觉，验证正项后用极限比较判别法严谨证毕。",
            }
        if "thinking diff" in sp:
            return {
                "thinking_diff": [
                    {
                        "step_index": 1,
                        "kind": "keep",
                        "student_segment": "先观察分子分母的主导项阶数来猜敛散性",
                        "master_segment": "保留这个直觉：主导项决定该选哪个基准 p-级数 b_n",
                        "rationale": "找基准级数的直觉非常准确，无需改动",
                    },
                    {
                        "step_index": 2,
                        "kind": "minimal_edit",
                        "student_segment": "试图直接丢掉低阶项写 <= 不等式，结果方向卡住",
                        "master_segment": "改用极限比较判别法 (LCT)：先说明 a_n > 0, b_n > 0，再算 lim (a_n / b_n)",
                        "rationale": "LCT 完美绕开减项导致的不等号反转",
                    },
                ],
                "if_then_patch": {
                    "patch_id": "patch_lct_pivot",
                    "trigger_when": "分母出现减号或低阶扰动项，直接放缩不等号方向老是反掉时",
                    "avoid_habit": "硬凑直接比较不等式",
                    "do_instead": "保留你的主导项基准 b_n，验证正项后直接做极限比较 lim(a_n/b_n)",
                },
                "think_column": [
                    "草稿直觉：分子 ~ n，分母 ~ n^3，整体像 1/n^2（收敛）",
                    "卡点绕行：分母有减项导致直接放缩方向不对 -> 改走 LCT",
                    "补全前提：检查 n >= 2 时 a_n > 0, b_n > 0",
                ],
                "formal_column": [
                    "对所有 n >= 2，验证 a_n > 0 且取基准 b_n = 1/n^2 > 0。",
                    "计算 lim_{n->infty} (a_n / b_n) = L in (0, infty)。",
                    "因为 \\sum 1/n^2 (p=2>1) 收敛，由极限比较判别法知原级数收敛。",
                ],
                "cloze_prompt": "当分母有减项导致直接放缩方向反了时，你只需要把这一步换成什么判别法，并补上什么前提？",
                "cloze_expected_concept": "极限比较判别法 (LCT) 且先验证 a_n > 0, b_n > 0",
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
                    "极限比较",
                    "limit comparison",
                    "ratio",
                    "比值",
                    "integral",
                    "积分",
                    "单调",
                    "正项",
                )
            )
            return {
                "is_correct": ok,
                "feedback": "回答命中关键转折点！" if ok else "还差一点点：注意不要直接硬放缩，请对照下方补丁再补一次。",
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
