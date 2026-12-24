from __future__ import annotations

import os
from typing import Literal

SupportedLang = Literal["en", "zh"]
SUPPORTED_LANGS: tuple[SupportedLang, ...] = ("en", "zh")

META_SKILL_CATEGORIES_ZH: dict[str, str] = {
    "quantifier_and_order": "量词顺序与构造依赖",
    "hypothesis_verification": "定理硬前提显式核验",
    "inequality_and_bounds": "放缩构造与不等号方向",
    "induction_and_recursion": "数学归纳与递推边界",
    "contradiction_and_contrapositive": "反证法与逆否转换",
    "structure_and_definitions": "定义展开与代数结构",
    "existence_and_uniqueness": "存在性构造与唯一性拆分",
    "general_proof_strategy": "通用证明策略与直觉",
}

META_SKILL_CATEGORIES_EN: dict[str, str] = {
    "quantifier_and_order": "Quantifier Order & Dependency",
    "hypothesis_verification": "Explicit Theorem Hypotheses",
    "inequality_and_bounds": "Inequalities & Bounding Direction",
    "induction_and_recursion": "Induction & Recursion Base Cases",
    "contradiction_and_contrapositive": "Contradiction & Contrapositive",
    "structure_and_definitions": "Definition Unfolding & Structure",
    "existence_and_uniqueness": "Existence & Uniqueness Split",
    "general_proof_strategy": "General Proof Strategy & Intuition",
}


def get_default_lang() -> SupportedLang:
    raw = os.getenv("DEFAULT_LANG", "en").strip().lower()
    if raw.startswith("zh"):
        return "zh"
    return "en"


def normalize_lang(lang: str | None, default: SupportedLang | None = None) -> SupportedLang:
    if isinstance(lang, str) and lang.strip():
        low = lang.strip().lower()
        if low.startswith("zh"):
            return "zh"
        if low.startswith("en"):
            return "en"
    if default is not None:
        return default
    return get_default_lang()


def get_meta_skill_categories(lang: str | None = "en") -> dict[str, str]:
    resolved = normalize_lang(lang, default="en")
    return dict(META_SKILL_CATEGORIES_EN if resolved == "en" else META_SKILL_CATEGORIES_ZH)


def lang_prompt_instruction(lang: str | None = "zh") -> str:
    resolved = normalize_lang(lang, default="zh")
    if resolved == "en":
        return "Respond in English (natural university mathematics style; zero Chinese characters)."
    return "Respond in Simplified Chinese (keep mathematical notation and LaTeX accurate)."
