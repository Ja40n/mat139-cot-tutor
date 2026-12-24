from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import META_SKILL_CATEGORIES, UnitPackMeta
from mat139_tutor.unit_registry import UnitRegistry

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"


def test_unit_pack_meta_course_and_display_order_defaults_and_sorting(tmp_path: Path):
    # Legacy pack without course/display_order validates with defaults
    legacy = UnitPackMeta(unit_id="legacy_pack", title="Legacy")
    assert legacy.course == ""
    assert legacy.display_order == 100

    # Builtin units sort by (display_order, unit_id) ahead of imported & custom_intake
    units_dir = tmp_path / "builtin_units"
    for uid, order, course in [("u_late", 60, "MAT137H5"), ("u_early", 10, "MAT139H5")]:
        d = units_dir / uid
        d.mkdir(parents=True)
        (d / "unit.json").write_text(
            UnitPackMeta(
                unit_id=uid,
                title=uid,
                course=course,
                display_order=order,
                is_builtin=True,
            ).model_dump_json(),
            encoding="utf-8",
        )
        (d / "problems.json").write_text("[]", encoding="utf-8")

    reg = UnitRegistry(tmp_path / "data", builtin_units_dir=units_dir)
    rows = reg.list_units()
    ids = [r["unit_id"] for r in rows]
    assert ids == ["u_early", "mat139_series", "u_late", "custom_intake"]
    assert rows[0]["course"] == "MAT139H5"
    assert rows[0]["display_order"] == 10
    assert rows[1]["course"] == "MAT139H5"
    assert rows[1]["display_order"] == 40
    assert rows[2]["course"] == "MAT137H5"
    assert rows[2]["display_order"] == 60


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


def _assert_curated_unit_integrity(
    reg: UnitRegistry,
    unit_id: str,
    expected_core_count: int,
    expected_course: str,
    id_prefix: str,
) -> None:
    meta = reg.get_unit_meta(unit_id)
    assert meta is not None, f"Missing unit: {unit_id}"
    assert meta.is_builtin is True
    assert meta.course == expected_course

    problems = reg.list_problems(unit_id)
    cores = [p for p in problems if p.role == "core"]
    variants = [p for p in problems if p.role == "variant"]
    assert len(cores) == expected_core_count, f"{unit_id}: expected {expected_core_count} cores, got {len(cores)}"
    assert len(variants) == expected_core_count, f"{unit_id}: expected {expected_core_count} variants, got {len(variants)}"

    core_by_id = {p.problem_id: p for p in cores}
    var_by_core = {p.paired_core_id: p for p in variants}
    assert set(core_by_id.keys()) == set(var_by_core.keys()), f"{unit_id}: core/variant pairing mismatch"

    for p in problems:
        assert p.problem_id.startswith(id_prefix), f"{p.problem_id} should start with {id_prefix}"
        assert p.unit_id == unit_id
        assert p.reference_status == "curated"
        assert p.skill_category in META_SKILL_CATEGORIES, f"{p.problem_id} invalid skill_category={p.skill_category!r}"
        assert len(p.mandatory_checks) >= 2, f"{p.problem_id} needs >=2 mandatory_checks"
        assert len(p.common_misconceptions) >= 2, f"{p.problem_id} needs >=2 common_misconceptions"
        assert len(p.prerequisite_cards) >= 1, f"{p.problem_id} needs >=1 prerequisite_cards"
        assert len(p.assumptions) >= 1, f"{p.problem_id} needs >=1 assumptions"
        assert p.goal.strip(), f"{p.problem_id} needs non-empty goal"
        assert "$" in p.latex_statement and "$" in p.reference_proof
        _assert_balanced_latex(p.latex_statement, f"{p.problem_id}.latex_statement")
        _assert_balanced_latex(p.reference_proof, f"{p.problem_id}.reference_proof")
        for check in p.mandatory_checks:
            _assert_balanced_latex(check, f"{p.problem_id}.mandatory_checks")
        for card in p.prerequisite_cards:
            _assert_balanced_latex(card.statement_latex, f"{p.problem_id}.card.{card.card_id}")

    for core in cores:
        variant = var_by_core[core.problem_id]
        assert len(core.worked_examples) >= 1, f"{core.problem_id} needs >=1 worked_examples"
        for idx, ex in enumerate(core.worked_examples):
            assert ex.title.strip()
            assert ex.statement_latex.strip()
            assert ex.key_idea.strip()
            assert ex.short_proof.strip()
            assert ex.statement_latex.strip() != core.latex_statement.strip()
            assert ex.statement_latex.strip() != variant.latex_statement.strip()
            _assert_balanced_latex(ex.statement_latex, f"{core.problem_id}.ex{idx}.statement")
            _assert_balanced_latex(ex.key_idea, f"{core.problem_id}.ex{idx}.key_idea")
            _assert_balanced_latex(ex.short_proof, f"{core.problem_id}.ex{idx}.short_proof")

    primer = reg.get_primer(unit_id)
    assert len(primer.get("definitions", [])) >= 3, f"{unit_id} primer needs >=3 definitions"
    assert len(primer.get("benchmarks", [])) >= 2, f"{unit_id} primer needs >=2 benchmarks"
    assert len(primer.get("tool_cards", [])) >= 4, f"{unit_id} primer needs >=4 tool_cards"
    quiz = primer.get("readiness_quiz", [])
    assert len(quiz) == 4, f"{unit_id} primer needs 4 readiness_quiz items"
    for q in quiz:
        assert 0 <= q["correct_index"] < len(q["options"])
        assert q.get("blindspot_tag", "").strip()
        _assert_balanced_latex(q["prompt_latex"], f"{unit_id}.quiz.{q['question_id']}")
        _assert_balanced_latex(q["explanation"], f"{unit_id}.quiz.{q['question_id']}.exp")
        for opt in q["options"]:
            _assert_balanced_latex(opt, f"{unit_id}.quiz.{q['question_id']}.opt")


def test_mat139_darboux_and_ftc_units_integrity(tmp_path: Path):
    reg = UnitRegistry(tmp_path / "data")
    _assert_curated_unit_integrity(reg, "mat139_darboux", 6, "MAT139H5", "dar_")
    _assert_curated_unit_integrity(reg, "mat139_ftc_and_inequalities", 6, "MAT139H5", "ftc_")


def test_mat139_improper_taylor_and_enriched_series_integrity(tmp_path: Path):
    reg = UnitRegistry(tmp_path / "data")
    _assert_curated_unit_integrity(reg, "mat139_improper_and_taylor", 6, "MAT139H5", "imp_")
    _assert_curated_unit_integrity(reg, "mat139_series", 12, "MAT139H5", "ser_")


def test_mat137_all_three_units_integrity_and_global_order(tmp_path: Path):
    reg = UnitRegistry(tmp_path / "data")
    _assert_curated_unit_integrity(reg, "mat137_logic_and_limits", 6, "MAT137H5", "lim_")
    _assert_curated_unit_integrity(reg, "mat137_continuity_and_bounds", 6, "MAT137H5", "con_")
    _assert_curated_unit_integrity(reg, "mat137_derivatives_and_mvt", 6, "MAT137H5", "der_")

    expected_order = [
        "mat139_darboux",
        "mat139_ftc_and_inequalities",
        "mat139_improper_and_taylor",
        "mat139_series",
        "mat137_logic_and_limits",
        "mat137_continuity_and_bounds",
        "mat137_derivatives_and_mvt",
    ]
    units = reg.list_units()
    builtin_ids = [u["unit_id"] for u in units if u["is_builtin"] and u["unit_id"] != "universal_showcase"]
    assert builtin_ids == expected_order

    all_curated_problems = []
    for uid in expected_order:
        all_curated_problems.extend(reg.list_problems(uid))
    assert len(all_curated_problems) == 96
    assert len({p.problem_id for p in all_curated_problems}) == 96

