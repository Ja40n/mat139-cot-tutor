import json
from pathlib import Path

from mat139_tutor.schemas import (
    AuditDecision,
    IfThenPatch,
    JudgeResult,
    PreferencePair,
    ProofProblem,
    RawTrace,
    StudentBundleManifest,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
    TraceEvent,
)

BANK_PATH = Path(__file__).resolve().parents[1] / "data" / "mat139_series_bank.json"


def test_mat139_bank_structure_and_pairing():
    raw = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    problems = [ProofProblem.model_validate(item) for item in raw]
    assert 20 <= len(problems) <= 30

    cores = {p.problem_id for p in problems if p.role == "core"}
    variants = [p for p in problems if p.role == "variant"]
    assert len(cores) >= 10
    assert len(variants) >= 10

    for variant in variants:
        assert variant.paired_core_id in cores
        assert len(variant.valid_strategies) >= 1

    all_tests = {strategy for p in problems for strategy in p.valid_strategies}
    for required in (
        "direct_comparison",
        "limit_comparison",
        "ratio_test",
        "alternating_series",
        "integral_test",
        "divergence_test",
    ):
        assert required in all_tests


def test_core_schema_contracts():
    event = TraceEvent(timestamp_ms=12000, kind="pause", payload="8500ms")
    trace = RawTrace(
        trace_id="t1",
        student_id="alice",
        problem_id="ser_core_01",
        draft_text="Try comparison with 1/n^2",
        events=[event],
    )
    assert trace.events[0].kind == "pause"

    decision = AuditDecision(item_id="item_1", status="approved", reviewer_note="rigorous")
    assert decision.status == "approved"

    diff_step = ThinkingDiffStep(
        step_index=1,
        kind="minimal_edit",
        student_segment="Direct bound fails",
        master_segment="Use Limit Comparison with 1/n^2",
        rationale="Avoids sign reversal in denominator",
    )
    patch = IfThenPatch(
        patch_id="p1",
        trigger_when="Rational function of n with subtracted lower-order terms",
        avoid_habit="Forcing direct inequality bound immediately",
        do_instead="Compare ratio with dominant power using Limit Comparison Test",
    )
    item = TeachingItem(
        item_id="item_1",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="Try comparison",
        master_cot="Step 1...",
        thinking_diff=[diff_step],
        if_then_patch=patch,
        think_column=["Draft backward reasoning"],
        formal_column=["Formal forward proof"],
        formal_proof="Formal proof text",
        cloze_prompt="Fill in the comparison step",
        cloze_expected_concept="Limit Comparison with 1/n^2",
    )
    assert item.if_then_patch.patch_id == "p1"
    assert StudentBundleManifest(student_id="alice", trace_count=3).student_id == "alice"
    assert TeachingBundleManifest(student_id="alice", item_count=1).item_count == 1
    assert JudgeResult(passed_fast_screen=True, is_rigorous=True).is_rigorous is True
    assert PreferencePair(
        problem_id="ser_core_01",
        prompt="Prove convergence",
        chosen="Valid CoT",
        rejected="Stuck draft",
    ).chosen == "Valid CoT"
    assert StudentProfile(
        student_id="alice",
        dominant_intuitions=["direct_comparison"],
        common_blindspots=["forgets_nonnegativity"],
        preferred_tone="concise",
    ).student_id == "alice"
