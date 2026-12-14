from pathlib import Path

from mat139_tutor.analytics import (
    compute_experiment_metrics,
    export_experiment_csv,
    export_experiment_markdown,
)
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import (
    AlignmentRating,
    AuditDecision,
    IfThenPatch,
    ProofProblem,
    TeachingItem,
    ThinkingDiffStep,
    VariantSubmission,
)
from mat139_tutor.storage import StudentStorage
from mat139_tutor.teaching_service import evaluate_variant_submission


def _variant_problem() -> ProofProblem:
    return ProofProblem(
        problem_id="ser_var_01",
        title="Variant Rational Series",
        role="variant",
        paired_core_id="ser_core_01",
        latex_statement="\\sum_{n=3}^{\\infty} \\frac{2n+5}{n^3-2n^2}",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By LCT with 1/n^2, limit is 2, converges.",
    )


def _sample_item() -> TeachingItem:
    return TeachingItem(
        item_id="item_ser_core_01",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="stuck",
        master_cot="Step 1: LCT with 1/n^2.",
        thinking_diff=[
            ThinkingDiffStep(
                step_index=1,
                kind="minimal_edit",
                student_segment="direct bound",
                master_segment="use LCT",
            )
        ],
        if_then_patch=IfThenPatch(
            patch_id="patch_lct",
            trigger_when="denominator subtraction",
            avoid_habit="direct inequality",
            do_instead="Limit Comparison with dominant p-series",
        ),
        formal_proof="Formal proof.",
        cloze_prompt="Fill pivot",
        cloze_expected_concept="LCT",
        kl_score=0.3,
    )


def test_evaluate_variant_submission_respects_control_isolation_and_rigor():
    var_prob = _variant_problem()
    item = _sample_item()
    llm = OfflineMockLLMClient()

    # Treatment mode failure returns If-Then patch hint without spoiling variant reference_proof
    t_fail = evaluate_variant_submission(
        var_prob, item, student_proof="I got stuck on minus sign", mode="treatment", llm=llm
    )
    assert t_fail["is_rigorous"] is False
    assert t_fail["patch_hint"]["patch_id"] == "patch_lct"
    assert var_prob.reference_proof not in t_fail["feedback"]

    # Control mode failure MUST NOT leak patch_hint
    c_fail = evaluate_variant_submission(
        var_prob, item, student_proof="I got stuck on minus sign", mode="control", llm=llm
    )
    assert c_fail["is_rigorous"] is False
    assert "patch_hint" not in c_fail

    # Rigorous proof passes
    t_pass = evaluate_variant_submission(
        var_prob,
        item,
        student_proof="Step 1: For n>=3, a_n>0 and b_n=1/n^2>0. Step 2: By Limit Comparison Test lim a_n/b_n = 2, so series converges.",
        mode="treatment",
        llm=llm,
    )
    assert t_pass["is_rigorous"] is True


def test_experiment_metrics_and_exports_compare_treatment_vs_control(tmp_path: Path):
    store = StudentStorage(tmp_path)

    # Alice (treatment) passes variant, rates 5/5, approved audit
    store.save_audit_decision(
        "alice",
        "item_ser_core_01",
        AuditDecision(item_id="item_ser_core_01", status="approved", reviewer_note="ok"),
    )
    store.save_variant_submission(
        "alice",
        VariantSubmission(
            submission_id="sub_a1",
            student_id="alice",
            item_id="item_ser_core_01",
            variant_problem_id="ser_var_01",
            mode="treatment",
            student_proof="LCT proof",
            is_rigorous=True,
            feedback="Great",
            time_spent_sec=120,
        ),
    )
    store.save_alignment_rating(
        "alice",
        AlignmentRating(
            student_id="alice",
            item_id="item_ser_core_01",
            mode="treatment",
            feels_like_my_thinking=5,
            clarity_score=4,
            comment="Only changed one step!",
        ),
    )

    # Bob (control) fails variant, rates 2/5, one rejected_fallacy audit
    store.save_audit_decision(
        "bob",
        "item_ser_core_01",
        AuditDecision(item_id="item_ser_core_01", status="rejected_fallacy", reviewer_note="gap"),
    )
    store.save_variant_submission(
        "bob",
        VariantSubmission(
            submission_id="sub_b1",
            student_id="bob",
            item_id="item_ser_core_01",
            variant_problem_id="ser_var_01",
            mode="control",
            student_proof="Incomplete guess",
            is_rigorous=False,
            first_error_step=1,
            feedback="Gap",
            time_spent_sec=240,
        ),
    )
    store.save_alignment_rating(
        "bob",
        AlignmentRating(
            student_id="bob",
            item_id="item_ser_core_01",
            mode="control",
            feels_like_my_thinking=2,
            clarity_score=3,
        ),
    )

    metrics = compute_experiment_metrics(store)
    assert metrics["total_students"] == 2
    assert metrics["audit"]["total_reviewed"] == 2
    assert metrics["audit"]["zero_fallacy_rate"] == 0.5
    assert metrics["transfer"]["treatment"]["pass_rate"] == 1.0
    assert metrics["transfer"]["control"]["pass_rate"] == 0.0
    assert metrics["transfer"]["transfer_lift"] == 1.0
    assert metrics["alignment"]["treatment_mean_feels_like_my_thinking"] == 5.0
    assert metrics["alignment"]["control_mean_feels_like_my_thinking"] == 2.0

    csv_text = export_experiment_csv(store)
    assert "student_id,item_id,variant_problem_id,mode,attempt_index,is_rigorous" in csv_text
    assert "alice" in csv_text and "bob" in csv_text

    md_text = export_experiment_markdown(store)
    assert "Treatment" in md_text or "实验组" in md_text
    assert "100.0%" in md_text
