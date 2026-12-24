from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.i18n import (
    META_SKILL_CATEGORIES_EN,
    META_SKILL_CATEGORIES_ZH,
    get_meta_skill_categories,
    normalize_lang,
)
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.unit_registry import UnitRegistry

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

BUILTIN_UNITS = [
    "mat139_darboux",
    "mat139_ftc_and_inequalities",
    "mat139_improper_and_taylor",
    "mat139_series",
    "mat137_logic_and_limits",
    "mat137_continuity_and_bounds",
    "mat137_derivatives_and_mvt",
]


def _assert_no_cjk(text: str, label: str) -> None:
    assert not _CJK_RE.search(text or ""), f"Unexpected CJK in EN field {label}: {text[:120]!r}"


def _count_unescaped_dollars(text: str) -> int:
    count = 0
    bs = 0
    for ch in text:
        if ch == "\\":
            bs += 1
            continue
        if ch == "$" and bs % 2 == 0:
            count += 1
        bs = 0
    return count


def _assert_balanced_latex(text: str, label: str) -> None:
    assert _count_unescaped_dollars(text) % 2 == 0, f"Unbalanced '$' in {label}: {text[:120]!r}"
    for span in re.findall(r"(?<!\\)\$([^$]+)(?<!\\)\$", text):
        cleaned = span.replace(r"\{", "").replace(r"\}", "")
        assert cleaned.count("{") == cleaned.count("}"), f"Unbalanced braces in {label}: {span!r}"


def test_i18n_helpers_and_meta_skills():
    assert normalize_lang("en") == "en"
    assert normalize_lang("en-US") == "en"
    assert normalize_lang("zh") == "zh"
    assert normalize_lang("zh-CN") == "zh"
    assert set(META_SKILL_CATEGORIES_EN.keys()) == set(META_SKILL_CATEGORIES_ZH.keys())
    for k, v in get_meta_skill_categories("en").items():
        _assert_no_cjk(v, f"meta_skill_en.{k}")


def test_all_7_units_english_metadata_primers_and_worked_examples_have_zero_cjk(tmp_path: Path):
    reg = UnitRegistry(tmp_path / "data")
    en_units = {u["unit_id"]: u for u in reg.list_units(lang="en")}

    for uid in [*BUILTIN_UNITS, "custom_intake"]:
        assert uid in en_units
        _assert_no_cjk(en_units[uid]["title"], f"{uid}.title_en")
        _assert_no_cjk(en_units[uid]["description"], f"{uid}.description_en")
        meta = reg.get_unit_meta(uid)
        assert meta is not None
        assert meta.title_en.strip(), f"{uid} missing title_en"
        assert meta.description_en.strip(), f"{uid} missing description_en"
        assert len(meta.default_checks_en) >= 2, f"{uid} missing default_checks_en"
        for chk in meta.default_checks_en:
            _assert_no_cjk(chk, f"{uid}.default_checks_en")
            _assert_balanced_latex(chk, f"{uid}.default_checks_en")

    for uid in BUILTIN_UNITS:
        p_zh = reg.get_primer(uid, lang="zh")
        p_en = reg.get_primer(uid, lang="en")
        assert p_en != p_zh, f"{uid} missing dedicated English primer"
        _assert_no_cjk(json.dumps(p_en, ensure_ascii=False), f"{uid}.primer_en")

        # Quiz question_ids, correct_index, and blindspot_tags MUST match 1-to-1 across EN & ZH
        q_zh = p_zh["readiness_quiz"]
        q_en = p_en["readiness_quiz"]
        assert len(q_en) == len(q_zh) == 4
        for a, b in zip(q_zh, q_en):
            assert a["question_id"] == b["question_id"]
            assert a["correct_index"] == b["correct_index"]
            assert a["blindspot_tag"] == b["blindspot_tag"]
            assert len(a["options"]) == len(b["options"])
            _assert_balanced_latex(b["prompt_latex"], f"{uid}.en.{b['question_id']}")
            _assert_balanced_latex(b["explanation"], f"{uid}.en.{b['question_id']}.exp")
            for opt in b["options"]:
                _assert_balanced_latex(opt, f"{uid}.en.{b['question_id']}.opt")

        for section in ("definitions", "benchmarks", "tool_cards"):
            assert len(p_en.get(section, [])) == len(p_zh.get(section, []))
            for item in p_en[section]:
                for k, v in item.items():
                    if isinstance(v, str):
                        _assert_balanced_latex(v, f"{uid}.en.{section}.{k}")
                    elif isinstance(v, list):
                        for s in v:
                            if isinstance(s, str):
                                _assert_balanced_latex(s, f"{uid}.en.{section}.{k}")

        # All 48 core worked_examples MUST have pure-English title_en and key_idea_en (and English stmt/proof)
        for prob in reg.list_problems(uid):
            if prob.role == "core":
                assert len(prob.worked_examples) >= 1
                for idx, ex in enumerate(prob.worked_examples):
                    assert ex.title_en.strip(), f"{prob.problem_id}.ex{idx} missing title_en"
                    assert ex.key_idea_en.strip(), f"{prob.problem_id}.ex{idx} missing key_idea_en"
                    _assert_no_cjk(ex.title_en, f"{prob.problem_id}.ex{idx}.title_en")
                    _assert_no_cjk(ex.key_idea_en, f"{prob.problem_id}.ex{idx}.key_idea_en")
                    _assert_no_cjk(ex.statement_latex, f"{prob.problem_id}.ex{idx}.statement_latex")
                    _assert_no_cjk(ex.short_proof, f"{prob.problem_id}.ex{idx}.short_proof")
                    _assert_balanced_latex(ex.title_en, f"{prob.problem_id}.ex{idx}.title_en")
                    _assert_balanced_latex(ex.key_idea_en, f"{prob.problem_id}.ex{idx}.key_idea_en")
