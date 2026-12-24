from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.llm_client import OfflineMockLLMClient, _detect_mock_strategy, parse_json_payload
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


def test_parse_json_payload_latex_precision_and_english_newlines():
    # 1. Extended LaTeX control-prefix commands must be preserved verbatim (not turned into \b/\f/\n/\r/\t)
    latex_cases = [
        (r'{"s": "\bigl(x\bigr)"}', r"\bigl(x\bigr)"),
        (r'{"s": "\boldsymbol{v}"}', r"\boldsymbol{v}"),
        (r'{"s": "x \ne 0"}', r"x \ne 0"),
        (r'{"s": "x \notin A"}', r"x \notin A"),
        (r'{"s": "\nexists x"}', r"\nexists x"),
        (r'{"s": "\textstyle \sum_{n=1}^{\infty}"}', r"\textstyle \sum_{n=1}^{\infty}"),
        (r'{"s": "\lim_{n \to \infty} a_n"}', r"\lim_{n \to \infty} a_n"),
        (r'{"s": "\tan(x) + \frac{1}{n}"}', r"\tan(x) + \frac{1}{n}"),
        (r'{"s": "\bf{x} + \rm{d}x"}', r"\bf{x} + \rm{d}x"),
        (r'{"s": "\nu_k \to 0"}', r"\nu_k \to 0"),
        (r'{"s": "\nleq \ngeq \nmid"}', r"\nleq \ngeq \nmid"),
        (r'{"s": "\not\in \rVert \rbrace"}', r"\not\in \rVert \rbrace"),
    ]
    for raw, expected in latex_cases:
        parsed = parse_json_payload(raw)
        assert parsed["s"] == expected, f"Failed on {raw!r}: got {parsed['s']!r}"

    # 2. Genuine JSON escapes (\n, \t) before English prose must NOT be mangled into literal backslashes
    prose_cases = [
        (r'{"s": "Step 1.\nStep 2."}', "Step 1.\nStep 2."),
        (r'{"s": "Note\ni.e. x > 0"}', "Note\ni.e. x > 0"),
        (r'{"s": "Look at\tan example"}', "Look at\tan example"),
        (r'{"s": "Done.\nTo finish, apply MVT."}', "Done.\nTo finish, apply MVT."),
        (r'{"s": "Line 1\nnext line"}', "Line 1\nnext line"),
    ]
    for raw, expected in prose_cases:
        parsed = parse_json_payload(raw)
        assert parsed["s"] == expected, f"Mangled prose escape on {raw!r}: got {parsed['s']!r}"


def test_draft_immune_routing_and_calculus_mock_engine_across_all_7_units(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data", llm=OfflineMockLLMClient())
    client = TestClient(app)
    sid = "stu_route_check"
    poisoned_draft = "I tried direct comparison and Darboux sums and alternating series first, then got stuck."

    expected_cases = [
        ("dar_core_01", "darboux_integrability", "patch_darboux"),
        ("ftc_core_01", "ftc_antiderivative", "patch_ftc"),
        ("ftc_core_04", "integral_inequality", "patch_integral_ineq"),
        ("imp_core_01", "improper_integral", "patch_improper"),
        ("imp_core_05", "taylor_remainder", "patch_taylor"),
        ("ser_core_05", "ratio", "patch_ratio"),
        ("ser_core_12", "root", "patch_root"),
        ("lim_core_01", "epsilon_delta", "patch_epsilon_delta"),
        ("lim_core_06", "induction_and_sequence", "patch_induction"),
        ("con_core_02", "continuity_ivt_evt", "patch_continuity"),
        ("der_core_02", "mvt_rolle", "patch_mvt_rolle"),
    ]

    reg = UnitRegistry(tmp_path / "data")
    for pid, expected_strat, expected_patch_prefix in expected_cases:
        problem = reg.get_problem(pid)
        assert problem is not None
        payload = json.dumps(
            {
                "domain": problem.domain,
                "title": problem.title,
                "problem": problem.latex_statement,
                "valid_strategies": problem.valid_strategies,
                "proof_methods": problem.proof_methods,
                "patch_family": problem.patch_family,
                "reference_proof": problem.reference_proof,
                "student_draft": poisoned_draft,
            },
            ensure_ascii=False,
        )
        assert _detect_mock_strategy(payload) == expected_strat, (
            f"Strategy mismatch for {pid}: got {_detect_mock_strategy(payload)!r}"
        )

        # Submit poisoned draft and verify dry-run-generate produces matching patch_id without hijacking
        r_trace = client.post(
            f"/api/students/{sid}/traces",
            json={"trace_id": f"tr_{pid}", "problem_id": pid, "draft_text": poisoned_draft, "events": []},
        )
        assert r_trace.status_code == 200

    r_dry = client.post(f"/api/students/{sid}/dry-run-generate?max_problems=12")
    assert r_dry.status_code == 200
    r_audit = client.get(f"/api/students/{sid}/audit")
    assert r_audit.status_code == 200
    items_by_pid = {row["item"]["problem_id"]: row["item"] for row in r_audit.json()}
    for pid, _, expected_patch_prefix in expected_cases:
        assert pid in items_by_pid
        patch_id = items_by_pid[pid]["if_then_patch"]["patch_id"]
        assert patch_id.startswith(expected_patch_prefix), (
            f"{pid}: expected patch_id starting with {expected_patch_prefix!r}, got {patch_id!r}"
        )


def test_similar_problem_generation_for_mat139_integral_problems(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data", llm=OfflineMockLLMClient())
    client = TestClient(app)

    for pid in ("dar_core_02", "ftc_core_01"):
        res = client.post(f"/api/problems/{pid}/similar", json={"student_id": "stu_sim"})
        assert res.status_code == 200, res.text
        data = res.json()
        core = data["core"]
        assert "MAT139" in core["domain"]
        assert len(core["mandatory_checks"]) >= 2
        _assert_balanced_latex(core["latex_statement"], f"similar.{pid}.stmt")
        _assert_balanced_latex(core["reference_proof"], f"similar.{pid}.proof")


def test_ui_mat137_139_optgroups_worked_examples_and_latex_toolbar(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data", llm=OfflineMockLLMClient())
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    html = res.text

    assert "UTM MAT137 / MAT139" in html
    assert "<optgroup" in html
    assert "MAT139H5 · 积分与级数证明" in html
    assert "MAT137H5 · 微分与极限证明" in html
    assert "latexQuickBar" in html
    assert "insertLatexSnippet" in html
    assert "U(f,P)" in html
    assert r"\int_a^b" in html
    assert "status.default_unit_id" in html
    # Builtin units must render non-spoiling worked_examples when available
    assert "去做对应练习题" in html


def test_all_96_problems_route_inside_unit_under_poisoned_draft(tmp_path: Path):
    allowed = {
        "mat139_darboux": {"darboux_integrability"},
        "mat139_ftc_and_inequalities": {"ftc_antiderivative", "integral_inequality"},
        "mat139_improper_and_taylor": {"improper_integral", "taylor_remainder"},
        "mat139_series": {"lct", "dct_oscillation", "dct_lower_bound", "divergence", "ratio", "integral", "ast", "root"},
        "mat137_logic_and_limits": {"epsilon_delta", "induction_and_sequence"},
        "mat137_continuity_and_bounds": {"continuity_ivt_evt", "epsilon_delta"},
        "mat137_derivatives_and_mvt": {"mvt_rolle"},
    }
    poisoned = "I tried direct comparison, Darboux sums, FTC, Taylor remainder, L'Hopital, and alternating series."
    reg = UnitRegistry(tmp_path / "data")
    checked = 0
    for uid, valid_strats in allowed.items():
        for p in reg.list_problems(uid):
            payload = json.dumps(
                {
                    "domain": p.domain,
                    "title": p.title,
                    "problem": p.latex_statement,
                    "valid_strategies": p.valid_strategies,
                    "proof_methods": p.proof_methods,
                    "patch_family": p.patch_family,
                    "reference_proof": p.reference_proof,
                    "goal": p.goal,
                    "assumptions": p.assumptions,
                    "student_draft": poisoned,
                },
                ensure_ascii=False,
            )
            strat = _detect_mock_strategy(payload)
            assert strat in valid_strats, f"{uid}/{p.problem_id} misrouted to {strat!r}"
            checked += 1
    assert checked == 96

    # Also verify non-series calculus teaching items contain zero series boilerplate and humanized micro-probes
    app = create_app(data_dir=tmp_path / "qa_ui", llm=OfflineMockLLMClient())
    client = TestClient(app)
    tr = client.post(
        "/api/students/qa_dar/traces",
        json={"trace_id": "t_dar_1", "problem_id": "dar_core_01", "draft_text": "Try adding one point to P."},
    )
    assert tr.status_code == 200
    probe_text = json.dumps(tr.json().get("micro_probes", []), ensure_ascii=False)
    assert "single_point_refinement_induction" not in probe_text

    assert client.post("/api/students/qa_dar/dry-run-generate?unit_id=mat139_darboux&max_problems=1").status_code == 200
    audit = client.get("/api/students/qa_dar/audit?unit_id=mat139_darboux").json()
    item = audit[0]["item"]
    joined = json.dumps({"diff": item["thinking_diff"], "formal": item["formal_column"]}, ensure_ascii=False)
    assert "通项" not in joined
    assert "敛散结论" not in joined





