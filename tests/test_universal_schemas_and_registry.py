from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from mat139_tutor.schemas import (
    META_SKILL_CATEGORIES,
    AuditDecision,
    IfThenPatch,
    PrerequisiteCard,
    ProofProblem,
    RawTrace,
    ReadinessAttempt,
    StudentBundleManifest,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
    UnitPack,
    UnitPackMeta,
)
from mat139_tutor.storage import MAX_ZIP_ENTRY_BYTES, StudentStorage
from mat139_tutor.unit_registry import DEFAULT_DATA_DIR, UnitRegistry, UnitValidationError

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"
PRIMER_PATH = ROOT / "data" / "mat139_primer.json"


def _make_item(
    item_id: str,
    problem_id: str = "ser_core_01",
    variant_problem_id: str = "ser_var_01",
    *,
    unit_id: str = "",
    domain: str = "",
) -> TeachingItem:
    return TeachingItem(
        item_id=item_id,
        problem_id=problem_id,
        variant_problem_id=variant_problem_id,
        student_draft="draft",
        master_cot="cot",
        thinking_diff=[
            ThinkingDiffStep(
                step_index=1,
                kind="minimal_edit",
                student_segment="s",
                master_segment="m",
            )
        ],
        if_then_patch=IfThenPatch(
            patch_id=f"patch_{item_id}",
            trigger_when="when",
            avoid_habit="avoid",
            do_instead="instead",
            skill_category="hypothesis_verification",
            unit_id=unit_id,
        ),
        formal_proof="proof",
        cloze_prompt="cloze",
        cloze_expected_concept="concept",
        unit_id=unit_id,
        domain=domain,
    )


def _write_teaching_zip(zip_path: Path, student_id: str, items: list[TeachingItem]) -> None:
    manifest = TeachingBundleManifest(student_id=student_id, item_count=len(items))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest.model_dump_json(indent=2))
        zf.writestr(
            "teaching_items.json",
            json.dumps([i.model_dump() for i in items], ensure_ascii=False, indent=2),
        )


def _make_group_pack(
    unit_id: str = "group_theory_basics",
    core_id: str = "grp_core_01",
    variant_id: str = "grp_var_01",
    *,
    latex_statement: str = "Let $G$ be a group. Prove that the identity element $e \\in G$ is unique.",
    reference_proof: str = "Suppose $e$ and $e'$ are both identities in $G$. Then $e = ee' = e'$.",
) -> dict:
    return {
        "meta": {
            "unit_id": unit_id,
            "title": "Abstract Algebra: Group Foundations",
            "domain": "Abstract Algebra",
            "description": "Foundational proofs about groups and homomorphisms.",
            "default_checks": ["Explicitly cite the group axiom used at each equality."],
            "is_builtin": False,
        },
        "primer": {
            "title": "Group Theory Primer",
            "readiness_quiz": [],
        },
        "problems": [
            {
                "problem_id": core_id,
                "title": "Uniqueness of Identity",
                "role": "core",
                "paired_core_id": None,
                "latex_statement": latex_statement,
                "answer_type": "proof",
                "valid_strategies": ["contradiction", "direct_definition"],
                "reference_proof": reference_proof,
                "proof_methods": ["direct"],
                "assumptions": ["G is a group"],
                "goal": "Show e = e'",
                "mandatory_checks": ["Use both left and right identity axioms"],
            },
            {
                "problem_id": variant_id,
                "title": "Uniqueness of Inverse",
                "role": "variant",
                "paired_core_id": core_id,
                "latex_statement": "Prove that every element $a \\in G$ has a unique inverse.",
                "answer_type": "proof",
                "valid_strategies": ["direct_definition"],
                "reference_proof": "If $b, c$ are inverses of $a$, then $b = b(ac) = (ba)c = c$.",
            },
        ],
    }


def test_proof_problem_backward_compat_and_universal_fields():
    assert len(META_SKILL_CATEGORIES) == 8
    assert set(META_SKILL_CATEGORIES.keys()) == {
        "quantifier_and_order",
        "hypothesis_verification",
        "inequality_and_bounds",
        "induction_and_recursion",
        "contradiction_and_contrapositive",
        "structure_and_definitions",
        "existence_and_uniqueness",
        "general_proof_strategy",
    }

    # Legacy bank still validates with all new defaults populated
    raw_bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    legacy_prob = ProofProblem.model_validate(raw_bank[0])
    assert legacy_prob.unit_id == "mat139_series"
    assert legacy_prob.domain == "Calculus / Infinite Series"
    assert legacy_prob.source == "builtin"
    assert legacy_prob.reference_status == "curated"
    assert legacy_prob.proof_methods == []
    assert legacy_prob.assumptions == []
    assert legacy_prob.goal == ""
    assert legacy_prob.mandatory_checks == []
    assert legacy_prob.prerequisite_cards == []
    assert legacy_prob.critic_warnings == []
    assert legacy_prob.skill_category == ""
    assert legacy_prob.created_by_student_id is None

    # Arbitrary non-series answer_type and prerequisite card work
    card = PrerequisiteCard(
        card_id="def_group",
        title="Group Axioms",
        kind="definition",
        statement_latex="$(G, *)$ is associative with identity $e$ and inverses.",
        mandatory_hypotheses=["Closure", "Associativity", "Identity", "Inverse"],
    )
    universal_prob = ProofProblem(
        problem_id="ra_core_01",
        title="Epsilon-Delta Proof",
        role="core",
        latex_statement="Prove $\\lim_{x \\to 2} (3x - 1) = 5$.",
        valid_strategies=["epsilon_delta"],
        reference_proof="Take $\\delta = \\varepsilon / 3$.",
        unit_id="real_analysis",
        domain="Real Analysis",
        prerequisite_cards=[card],
        reference_status="ai_generated_unverified",
        critic_warnings=["Verify delta > 0 explicitly"],
        skill_category="quantifier_and_order",
        source="custom_intake",
        created_by_student_id="alice",
    )
    assert universal_prob.answer_type == "proof"
    assert universal_prob.prerequisite_cards[0].card_id == "def_group"

    pack = UnitPack(
        meta=UnitPackMeta(unit_id="real_analysis", title="Real Analysis"),
        primer={"readiness_quiz": []},
        problems=[universal_prob],
    )
    assert pack.meta.domain == "General Mathematics"
    assert pack.meta.is_builtin is False

    # Backward compatibility of extended schemas
    legacy_patch = IfThenPatch(patch_id="p0", trigger_when="t", avoid_habit="a", do_instead="d")
    assert legacy_patch.skill_category == "general_proof_strategy"
    assert legacy_patch.unit_id == ""

    legacy_item = _make_item("it_0")
    assert legacy_item.reference_status == "curated"

    legacy_readiness = ReadinessAttempt(student_id="alice", score=2, total=3)
    assert legacy_readiness.unit_id == "mat139_series"

    legacy_manifest = StudentBundleManifest.model_validate(
        {"bundle_version": "1.0", "student_id": "alice", "trace_count": 1}
    )
    assert legacy_manifest.included_problem_ids == []


def test_import_teaching_bundle_merges_across_units_and_resets_only_overwritten_audit(tmp_path: Path):
    store = StudentStorage(tmp_path)
    zip1 = tmp_path / "batch1.zip"
    item_a = _make_item("item_ser_01", "ser_core_01", "ser_var_01", unit_id="mat139_series", domain="Calculus")
    item_b = _make_item("item_ser_02", "ser_core_02", "ser_var_02", unit_id="mat139_series", domain="Calculus")
    _write_teaching_zip(zip1, "alice", [item_a, item_b])

    first_imported = store.import_teaching_bundle("alice", zip1)
    assert [i.item_id for i in first_imported] == ["item_ser_01", "item_ser_02"]

    store.save_audit_decision("alice", "item_ser_01", AuditDecision(item_id="item_ser_01", status="approved"))
    store.save_audit_decision("alice", "item_ser_02", AuditDecision(item_id="item_ser_02", status="approved"))

    # Second import overwrites item_ser_02 and adds item_grp_01 (leaves item_ser_01 untouched)
    zip2 = tmp_path / "batch2.zip"
    item_b_v2 = _make_item(
        "item_ser_02",
        "ser_core_02",
        "ser_var_02",
        unit_id="mat139_series",
        domain="Calculus",
    ).model_copy(update={"master_cot": "updated cot"})
    item_c = _make_item("item_grp_01", "grp_core_01", "grp_var_01", unit_id="group_theory", domain="Algebra")
    _write_teaching_zip(zip2, "alice", [item_b_v2, item_c])

    second_imported = store.import_teaching_bundle("alice", zip2)
    assert [i.item_id for i in second_imported] == ["item_ser_02", "item_grp_01"]

    all_items = {i.item_id: i for i in store.list_teaching_items("alice")}
    assert set(all_items.keys()) == {"item_ser_01", "item_ser_02", "item_grp_01"}
    assert all_items["item_ser_02"].master_cot == "updated cot"

    decisions = store.get_audit_decisions("alice")
    assert decisions["item_ser_01"].status == "approved"
    assert "item_ser_02" not in decisions
    assert "item_grp_01" not in decisions

    # replace_all=True replaces everything and clears all audit decisions
    zip3 = tmp_path / "batch3.zip"
    item_d = _make_item("item_only", "lin_core_01", "lin_var_01", unit_id="linear_algebra", domain="Linear Algebra")
    _write_teaching_zip(zip3, "alice", [item_d])
    third_imported = store.import_teaching_bundle("alice", zip3, replace_all=True)
    assert [i.item_id for i in third_imported] == ["item_only"]
    assert [i.item_id for i in store.list_teaching_items("alice")] == ["item_only"]
    assert store.get_audit_decisions("alice") == {}


def test_readiness_storage_isolates_units_while_preserving_mat139_filename(tmp_path: Path):
    store = StudentStorage(tmp_path)

    # Read-only load must not create student directory
    assert store.load_readiness_attempt("ghost_student") is None
    assert store.load_readiness_attempt("ghost_student", unit_id="group_theory") is None
    assert not (tmp_path / "students").exists()

    att_mat = ReadinessAttempt(student_id="alice", answers={"q1": 1}, score=1, total=1)
    path_mat = store.save_readiness_attempt("alice", att_mat)
    assert path_mat.name == "readiness.json"

    att_grp = ReadinessAttempt(
        student_id="alice",
        unit_id="group_theory",
        answers={"qg1": 0},
        score=0,
        total=1,
    )
    path_grp = store.save_readiness_attempt("alice", att_grp)
    assert path_grp.name == "readiness_group_theory.json"

    att_lin = ReadinessAttempt(student_id="alice", answers={"ql1": 2}, score=2, total=2)
    path_lin = store.save_readiness_attempt("alice", att_lin, unit_id="linear_algebra")
    assert path_lin.name == "readiness_linear_algebra.json"

    loaded_mat = store.load_readiness_attempt("alice")
    loaded_grp = store.load_readiness_attempt("alice", unit_id="group_theory")
    loaded_lin = store.load_readiness_attempt("alice", unit_id="linear_algebra")
    assert loaded_mat is not None and loaded_mat.unit_id == "mat139_series" and loaded_mat.score == 1
    assert loaded_grp is not None and loaded_grp.unit_id == "group_theory" and loaded_grp.score == 0
    assert loaded_lin is not None and loaded_lin.unit_id == "linear_algebra" and loaded_lin.score == 2

    with pytest.raises(ValueError):
        store.save_readiness_attempt("alice", att_mat, unit_id="../escape")
    with pytest.raises(ValueError):
        store.load_readiness_attempt("alice", unit_id="../escape")


def test_export_student_bundle_includes_problems_snapshot_and_unit_filter(tmp_path: Path):
    store = StudentStorage(tmp_path)
    p_ser = ProofProblem(
        problem_id="ser_core_01",
        title="Series Core",
        role="core",
        latex_statement="Prove $\\sum 1/n^2$ converges.",
        valid_strategies=["p_series"],
        reference_proof="Since $p = 2 > 1$, it converges.",
        unit_id="mat139_series",
    )
    p_grp = ProofProblem(
        problem_id="grp_core_01",
        title="Group Identity",
        role="core",
        latex_statement="Prove identity $e$ is unique.",
        valid_strategies=["direct_definition"],
        reference_proof="If $e, e'$ are identities, $e = ee' = e'$.",
        unit_id="group_theory",
        domain="Abstract Algebra",
        source="imported_pack",
    )

    store.save_trace("alice", RawTrace(trace_id="t_ser", student_id="alice", problem_id="ser_core_01"))
    store.save_trace("alice", RawTrace(trace_id="t_grp", student_id="alice", problem_id="grp_core_01"))
    store.save_readiness_attempt("alice", ReadinessAttempt(student_id="alice", score=4, total=5))
    store.save_readiness_attempt(
        "alice",
        ReadinessAttempt(student_id="alice", unit_id="group_theory", score=1, total=2),
    )

    out_zip = tmp_path / "alice_group.zip"
    store.export_student_bundle(
        "alice",
        out_zip,
        problems_snapshot=[p_ser, p_grp],
        unit_id="group_theory",
    )

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "problems_snapshot.json" in names
        manifest = StudentBundleManifest.model_validate_json(zf.read("manifest.json").decode("utf-8"))
        assert manifest.trace_count == 1
        assert manifest.included_problem_ids == ["ser_core_01", "grp_core_01"]

        traces = json.loads(zf.read("traces.json").decode("utf-8"))
        assert [t["trace_id"] for t in traces] == ["t_grp"]

        readiness = ReadinessAttempt.model_validate_json(zf.read("readiness.json").decode("utf-8"))
        assert readiness.unit_id == "group_theory"
        assert readiness.score == 1

        snapshot = json.loads(zf.read("problems_snapshot.json").decode("utf-8"))
        assert [p["problem_id"] for p in snapshot] == ["ser_core_01", "grp_core_01"]


def test_unit_registry_custom_pair_verify_and_security_validation(tmp_path: Path):
    data_dir = tmp_path / "data"
    reg = UnitRegistry(
        data_dir,
        default_bank_path=BANK_PATH,
        default_primer_path=PRIMER_PATH,
        builtin_units_dir=tmp_path / "no_builtin_units",
    )

    # Read-only inspection never creates students/ or custom_problems/
    units = reg.list_units()
    unit_ids = {u["unit_id"] for u in units}
    assert {"mat139_series", "custom_intake"}.issubset(unit_ids)
    assert reg.get_unit_meta("custom_intake").title == "自由录题库（任意数学证明题）"
    assert reg.get_unit_meta("custom_intake").domain == "All Mathematical Proofs"
    assert reg.get_primer("custom_intake")["readiness_quiz"] == []
    assert reg.list_problems("nonexistent_unit") == []
    assert len(reg.list_problems("mat139_series")) == 24
    assert len(reg.list_problems("all")) == 24
    assert reg.get_variant_for_core("ser_core_01").problem_id == "ser_var_01"
    with pytest.raises(KeyError):
        reg.get_primer("nonexistent_unit")
    with pytest.raises(KeyError):
        reg.export_unit_pack_json("nonexistent_unit")
    assert not (data_dir / "students").exists()
    assert not (data_dir / "custom_problems").exists()

    # Custom problem pair persistence + no phantom students/
    core = ProofProblem(
        problem_id="cust_core_01",
        title="Custom Induction",
        role="core",
        latex_statement="Prove $\\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}$.",
        valid_strategies=["induction"],
        reference_proof="Base $n=1$ holds; inductive step adds $n+1$.",
        reference_status="ai_generated_unverified",
        critic_warnings=["Double-check base case n=1"],
    )
    variant = ProofProblem(
        problem_id="cust_var_01",
        title="Custom Induction Variant",
        role="variant",
        paired_core_id="cust_core_01",
        latex_statement="Prove $\\sum_{k=1}^{n} (2k-1) = n^2$.",
        valid_strategies=["induction"],
        reference_proof="Base $n=1$ holds; inductive step adds $2n+1$.",
        reference_status="ai_generated_unverified",
    )
    saved_core, saved_var = reg.add_custom_problem_pair(core, variant)
    assert saved_core.unit_id == "custom_intake"
    assert saved_core.source == "custom_intake"
    assert saved_var.unit_id == "custom_intake"
    assert saved_var.source == "custom_intake"
    assert (data_dir / "custom_problems" / "custom_bank.json").exists()
    assert not (data_dir / "students").exists()

    # Verify/update reference clears critic_warnings and persists
    verified = reg.verify_or_update_reference(
        "cust_core_01",
        reference_proof="Base $n=1$: $1 = 1$. Step: assume for $n$, add $n+1$.",
        mandatory_checks=["Verify base case n=1", "Invoke induction hypothesis"],
        reference_status="ai_verified_by_human",
    )
    assert verified.reference_status == "ai_verified_by_human"
    assert verified.critic_warnings == []
    assert verified.mandatory_checks == ["Verify base case n=1", "Invoke induction hypothesis"]

    # Rejects updating builtin or nonexistent problem
    with pytest.raises(UnitValidationError):
        reg.verify_or_update_reference("ser_core_01", reference_proof="hacked")
    with pytest.raises(KeyError):
        reg.verify_or_update_reference("missing_prob", reference_proof="none")

    # Rejects duplicate custom problem ID or colliding with builtin
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(core, variant.model_copy(update={"problem_id": "cust_var_02"}))
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(
            core.model_copy(update={"problem_id": "ser_core_01"}),
            variant.model_copy(update={"problem_id": "cust_var_03", "paired_core_id": "ser_core_01"}),
        )

    # Security validations on import_unit_pack_json
    for bad_unit_id in ("../escape", "bad/unit", "mat139_series", "custom_intake", "all", "bad unit!"):
        with pytest.raises(UnitValidationError):
            reg.import_unit_pack_json(_make_group_pack(unit_id=bad_unit_id))

    # Duplicate problem_id inside pack
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_json(_make_group_pack(core_id="dup_p", variant_id="dup_p"))

    # Overwriting builtin ser_core_01
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_json(_make_group_pack(core_id="ser_core_01", variant_id="grp_var_99"))

    # Odd unescaped $ balance in latex_statement or reference_proof
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_json(_make_group_pack(latex_statement="Unbalanced $G here."))
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_json(_make_group_pack(reference_proof="Unbalanced $e = ee' here."))
    # Escaped \$ does not trigger false positive; double-backslash before stray $ still rejects
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_json(_make_group_pack(reference_proof="Broken \\\\$e = ee' here."))
    escaped_meta = reg.import_unit_pack_json(
        _make_group_pack(
            unit_id="escaped_dollar_unit",
            core_id="esc_core_01",
            variant_id="esc_var_01",
            latex_statement="Ticket costs \\$5 and $e \\in G$ is unique.",
            reference_proof="Budget \\$10 suffices; $e = ee' = e'$.",
        )
    )
    assert escaped_meta.unit_id == "escaped_dollar_unit"

    # verify_or_update_reference rejects odd unescaped $, accepts escaped \$, clears warnings on curated/user_provided
    with pytest.raises(UnitValidationError):
        reg.verify_or_update_reference("cust_core_01", reference_proof="Broken $x = 1 proof.")
    with pytest.raises(UnitValidationError):
        reg.verify_or_update_reference("cust_core_01", reference_proof="Broken \\\\$x = 1 proof.")
    esc_verified = reg.verify_or_update_reference(
        "cust_core_01",
        reference_proof="Fee is \\$5; base $n=1$: $1 = 1$.",
        reference_status="ai_verified_by_human",
    )
    assert esc_verified.reference_proof == "Fee is \\$5; base $n=1$: $1 = 1$."

    # add_custom_problem_pair rejects odd unescaped $ on core/variant statement and reference_proof
    bad_core_stmt = core.model_copy(
        update={"problem_id": "bad_c1", "latex_statement": "Broken $x statement."}
    )
    ok_var_1 = variant.model_copy(update={"problem_id": "bad_v1", "paired_core_id": "bad_c1"})
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(bad_core_stmt, ok_var_1)

    bad_core_ref = core.model_copy(
        update={"problem_id": "bad_c2", "reference_proof": "Broken $y proof."}
    )
    ok_var_2 = variant.model_copy(update={"problem_id": "bad_v2", "paired_core_id": "bad_c2"})
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(bad_core_ref, ok_var_2)

    ok_core_3 = core.model_copy(update={"problem_id": "bad_c3"})
    bad_var_stmt = variant.model_copy(
        update={"problem_id": "bad_v3", "paired_core_id": "bad_c3", "latex_statement": "Broken $z var."}
    )
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(ok_core_3, bad_var_stmt)

    ok_core_4 = core.model_copy(update={"problem_id": "bad_c4"})
    bad_var_ref = variant.model_copy(
        update={"problem_id": "bad_v4", "paired_core_id": "bad_c4", "reference_proof": "Broken $w ref."}
    )
    with pytest.raises(UnitValidationError):
        reg.add_custom_problem_pair(ok_core_4, bad_var_ref)

    esc_core, esc_var = reg.add_custom_problem_pair(
        core.model_copy(
            update={
                "problem_id": "esc_cust_c",
                "latex_statement": "Cost \\$3 for $n \\ge 1$.",
                "reference_proof": "Check \\$3 and $n = 1$.",
                "critic_warnings": ["stale warning"],
            }
        ),
        variant.model_copy(
            update={
                "problem_id": "esc_cust_v",
                "paired_core_id": "esc_cust_c",
                "latex_statement": "Cost \\$4 for $n \\ge 1$.",
                "reference_proof": "Check \\$4 and $n = 1$.",
                "critic_warnings": ["variant warning"],
            }
        ),
    )
    assert esc_core.problem_id == "esc_cust_c"
    assert esc_var.problem_id == "esc_cust_v"
    assert reg.verify_or_update_reference("esc_cust_c", reference_status="user_provided").critic_warnings == []
    assert reg.verify_or_update_reference("esc_cust_v", reference_status="curated").critic_warnings == []

    # Valid JSON import + export roundtrip
    meta = reg.import_unit_pack_json(_make_group_pack())
    assert meta.unit_id == "group_theory_basics"
    assert meta.is_builtin is False
    exported = reg.export_unit_pack_json("group_theory_basics")
    assert exported["meta"]["unit_id"] == "group_theory_basics"
    assert len(exported["problems"]) == 2
    assert exported["problems"][0]["source"] == "imported_pack"
    assert exported["problems"][0]["domain"] == "Abstract Algebra"

    # Imported unit pack ZIP import (including oversized member rejection)
    pack_zip = tmp_path / "topo.zip"
    topo_pack = _make_group_pack(unit_id="topology_intro", core_id="top_core_01", variant_id="top_var_01")
    topo_pack["meta"]["domain"] = "Topology"
    with zipfile.ZipFile(pack_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("unit.json", json.dumps(topo_pack["meta"], ensure_ascii=False))
        zf.writestr("problems.json", json.dumps(topo_pack["problems"], ensure_ascii=False))
        zf.writestr("primer.json", json.dumps(topo_pack["primer"], ensure_ascii=False))
    topo_meta = reg.import_unit_pack_zip(pack_zip)
    assert topo_meta.unit_id == "topology_intro"

    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("unit.json", json.dumps(topo_pack["meta"]))
        zf.writestr("problems.json", "a" * (MAX_ZIP_ENTRY_BYTES + 1))
    with pytest.raises(UnitValidationError):
        reg.import_unit_pack_zip(bomb_zip)

    # Fresh registry instance reloads persisted custom problems and imported units, deduping builtin dir
    reg_reloaded = UnitRegistry(
        data_dir,
        default_bank_path=BANK_PATH,
        default_primer_path=PRIMER_PATH,
        builtin_units_dir=data_dir / "units",
    )
    reloaded_units = reg_reloaded.list_units()
    assert len(reloaded_units) == len({u["unit_id"] for u in reloaded_units})
    assert reg_reloaded.get_problem("cust_core_01").reference_status == "ai_verified_by_human"
    assert reg_reloaded.get_problem("cust_core_01").critic_warnings == []
    assert reg_reloaded.get_problem("grp_core_01") is not None
    assert reg_reloaded.get_problem("top_core_01") is not None
    assert not (data_dir / "students").exists()


def test_unit_registry_rejects_problem_id_collisions_on_disk_load(tmp_path: Path):
    # 1. Disk unit pack colliding with builtin ser_core_01
    data_collision = tmp_path / "data_collision"
    bad_unit_dir = data_collision / "units" / "colliding_pack"
    bad_unit_dir.mkdir(parents=True)
    bad_pack = _make_group_pack(
        unit_id="colliding_pack",
        core_id="ser_core_01",
        variant_id="col_var_01",
    )
    (bad_unit_dir / "unit.json").write_text(json.dumps(bad_pack["meta"]), encoding="utf-8")
    (bad_unit_dir / "problems.json").write_text(json.dumps(bad_pack["problems"]), encoding="utf-8")

    with pytest.raises(UnitValidationError, match="ser_core_01"):
        UnitRegistry(
            data_collision,
            default_bank_path=BANK_PATH,
            default_primer_path=PRIMER_PATH,
            builtin_units_dir=tmp_path / "no_builtin_units",
        )

    # 2. Duplicate problem_id within a single disk unit pack
    data_dup_unit = tmp_path / "data_dup_unit"
    dup_unit_dir = data_dup_unit / "units" / "dup_pack"
    dup_unit_dir.mkdir(parents=True)
    dup_pack = _make_group_pack(unit_id="dup_pack", core_id="dup_id", variant_id="dup_id")
    (dup_unit_dir / "unit.json").write_text(json.dumps(dup_pack["meta"]), encoding="utf-8")
    (dup_unit_dir / "problems.json").write_text(json.dumps(dup_pack["problems"]), encoding="utf-8")

    with pytest.raises(UnitValidationError, match="dup_id"):
        UnitRegistry(
            data_dup_unit,
            default_bank_path=BANK_PATH,
            default_primer_path=PRIMER_PATH,
            builtin_units_dir=tmp_path / "no_builtin_units",
        )

    # 3. custom_bank.json colliding with builtin ser_core_01
    data_custom_col = tmp_path / "data_custom_col"
    custom_dir = data_custom_col / "custom_problems"
    custom_dir.mkdir(parents=True)
    colliding_custom = _make_group_pack(core_id="ser_core_01", variant_id="cust_var_99")["problems"]
    (custom_dir / "custom_bank.json").write_text(json.dumps(colliding_custom), encoding="utf-8")

    with pytest.raises(UnitValidationError, match="ser_core_01"):
        UnitRegistry(
            data_custom_col,
            default_bank_path=BANK_PATH,
            default_primer_path=PRIMER_PATH,
            builtin_units_dir=tmp_path / "no_builtin_units",
        )

    # 4. Duplicate problem_id within custom_bank.json
    data_custom_dup = tmp_path / "data_custom_dup"
    custom_dup_dir = data_custom_dup / "custom_problems"
    custom_dup_dir.mkdir(parents=True)
    dup_custom = _make_group_pack(core_id="cust_dup_01", variant_id="cust_dup_01")["problems"]
    (custom_dup_dir / "custom_bank.json").write_text(json.dumps(dup_custom), encoding="utf-8")

    with pytest.raises(UnitValidationError, match="cust_dup_01"):
        UnitRegistry(
            data_custom_dup,
            default_bank_path=BANK_PATH,
            default_primer_path=PRIMER_PATH,
            builtin_units_dir=tmp_path / "no_builtin_units",
        )


def _assert_balanced_latex(text: str, label: str) -> None:
    assert isinstance(text, str) and text.strip(), f"{label} must be a non-empty string"
    assert text.count("$") % 2 == 0, f"Unbalanced '$' count in {label}"
    parts = text.split("$")
    for seg_idx, segment in enumerate(parts[1::2]):
        depth = 0
        for ch in segment:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Unexpected '}}' in math segment {seg_idx} of {label}: {segment!r}"
        assert depth == 0, f"Unbalanced '{{}}' in math segment {seg_idx} of {label}: {segment!r}"


def _iter_latex_fields(node: object, path: str = "primer"):
    if isinstance(node, dict):
        for key, value in node.items():
            sub_path = f"{path}.{key}"
            if key.endswith("_latex") and isinstance(value, str):
                yield sub_path, value
            else:
                yield from _iter_latex_fields(value, sub_path)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            yield from _iter_latex_fields(item, f"{path}[{idx}]")


def test_universal_showcase_unit_pack_integrity_and_balanced_latex():
    reg = UnitRegistry(DEFAULT_DATA_DIR)
    units = reg.list_units()
    unit_ids = {u["unit_id"] for u in units}
    assert {"mat139_series", "universal_showcase", "custom_intake"}.issubset(unit_ids)

    meta = reg.get_unit_meta("universal_showcase")
    assert meta is not None
    assert meta.is_builtin is True
    assert meta.domain == "Universal Mathematical Proofs"
    assert 4 <= len(meta.default_checks) <= 5

    problems = reg.list_problems("universal_showcase")
    assert len(problems) == 16
    cores = [p for p in problems if p.role == "core"]
    variants = [p for p in problems if p.role == "variant"]
    assert len(cores) == 8
    assert len(variants) == 8

    expected_core_ids = {f"uni_core_{i:02d}" for i in range(1, 9)}
    expected_var_ids = {f"uni_var_{i:02d}" for i in range(1, 9)}
    assert {p.problem_id for p in cores} == expected_core_ids
    assert {p.problem_id for p in variants} == expected_var_ids
    assert {p.paired_core_id for p in variants} == expected_core_ids
    assert all(p.paired_core_id is None for p in cores)

    series_ids = {p.problem_id for p in reg.list_problems("mat139_series")}
    assert series_ids.isdisjoint({p.problem_id for p in problems})

    domains = {p.domain for p in problems}
    assert len(domains) >= 4

    for prob in problems:
        assert prob.unit_id == "universal_showcase"
        assert prob.source == "builtin"
        assert prob.reference_status == "curated"
        assert prob.answer_type == "proof"
        assert len(prob.assumptions) >= 1, f"{prob.problem_id} missing assumptions"
        assert prob.goal.strip() != "", f"{prob.problem_id} missing goal"
        assert len(prob.proof_methods) >= 1, f"{prob.problem_id} missing proof_methods"
        assert len(prob.valid_strategies) >= 1, f"{prob.problem_id} missing valid_strategies"
        assert len(prob.mandatory_checks) >= 2, f"{prob.problem_id} needs >= 2 mandatory_checks"
        assert len(prob.common_misconceptions) >= 2, f"{prob.problem_id} needs >= 2 common_misconceptions"
        assert prob.patch_family.strip() != "", f"{prob.problem_id} missing patch_family"
        assert len(prob.prerequisite_cards) >= 1, f"{prob.problem_id} missing prerequisite_cards"
        assert prob.skill_category in META_SKILL_CATEGORIES, f"{prob.problem_id} invalid skill_category"

        _assert_balanced_latex(prob.latex_statement, f"{prob.problem_id}.latex_statement")
        _assert_balanced_latex(prob.reference_proof, f"{prob.problem_id}.reference_proof")
        for card in prob.prerequisite_cards:
            _assert_balanced_latex(
                card.statement_latex,
                f"{prob.problem_id}.prerequisite_cards[{card.card_id}].statement_latex",
            )

    primer = reg.get_primer("universal_showcase")
    assert primer.get("title", "").strip() != ""
    assert primer.get("subtitle", "").strip() != ""
    assert len(primer["definitions"]) >= 4
    assert len(primer["benchmarks"]) >= 2
    assert len(primer["tool_cards"]) >= 6
    assert len(primer["readiness_quiz"]) == 4

    for item in primer["definitions"]:
        for key in ("id", "title", "intuition", "formal_latex", "example_latex"):
            assert isinstance(item.get(key), str) and item[key].strip() != ""
    for item in primer["benchmarks"]:
        for key in ("id", "title", "statement_latex", "rule_of_thumb"):
            assert isinstance(item.get(key), str) and item[key].strip() != ""
    for card in primer["tool_cards"]:
        for key in ("card_id", "name", "when_to_use", "formula_latex", "common_trap"):
            assert isinstance(card.get(key), str) and card[key].strip() != ""
        assert isinstance(card.get("mandatory_hypotheses"), list) and len(card["mandatory_hypotheses"]) >= 1
    for q in primer["readiness_quiz"]:
        for key in ("question_id", "prompt_latex", "blindspot_tag", "explanation"):
            assert isinstance(q.get(key), str) and q[key].strip() != ""
        assert isinstance(q.get("options"), list) and len(q["options"]) >= 2
        assert isinstance(q.get("correct_index"), int) and 0 <= q["correct_index"] < len(q["options"])

    latex_fields = list(_iter_latex_fields(primer))
    assert len(latex_fields) >= 10
    for field_path, value in latex_fields:
        _assert_balanced_latex(value, field_path)


