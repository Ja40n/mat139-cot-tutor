from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import (
    IfThenPatch,
    ProofProblem,
    StudentProfile,
    TeachingItem,
    ThinkingDiffStep,
)
from mat139_tutor.teaching_service import (
    build_teaching_item,
    evaluate_cloze_and_hint,
    render_teaching_view,
)


def _problems() -> tuple[ProofProblem, ProofProblem]:
    core = ProofProblem(
        problem_id="ser_core_01",
        title="Rational Series",
        role="core",
        latex_statement="\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}",
        answer_type="converges",
        valid_strategies=["limit_comparison", "direct_comparison"],
        reference_proof="By Limit Comparison Test with 1/n^2, the series converges.",
    )
    variant = ProofProblem(
        problem_id="ser_var_01",
        title="Variant Rational Series",
        role="variant",
        paired_core_id="ser_core_01",
        latex_statement="\\sum_{n=3}^{\\infty} \\frac{2n+5}{n^3-2n^2}",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By Limit Comparison Test with 1/n^2, limit is 2, so it converges.",
    )
    return core, variant


def _sample_item() -> TeachingItem:
    return TeachingItem(
        item_id="item_ser_core_01",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="Tried direct bound, stuck.",
        master_cot="Step 1: Keep dominant term. Step 2: Use LCT with 1/n^2.",
        thinking_diff=[
            ThinkingDiffStep(
                step_index=1,
                kind="keep",
                student_segment="Dominant term is 1/n^2",
                master_segment="Keep 1/n^2 as benchmark",
                rationale="Good intuition",
            ),
            ThinkingDiffStep(
                step_index=2,
                kind="minimal_edit",
                student_segment="Forced direct inequality <= 1/n^2",
                master_segment="Switch to Limit Comparison with a_n>0, b_n>0",
                rationale="Avoids sign reversal",
            ),
        ],
        if_then_patch=IfThenPatch(
            patch_id="patch_lct",
            trigger_when="Denominator has subtracted lower-order term",
            avoid_habit="Forcing direct inequality",
            do_instead="Apply Limit Comparison Test after checking positivity",
        ),
        think_column=["Notice dominant power 1/n^2", "Pivot to LCT"],
        formal_column=["Check a_n > 0, b_n > 0", "Compute lim a_n/b_n = 1"],
        formal_proof="By LCT with 1/n^2, series converges.",
        cloze_prompt="Which test resolves the denominator subtraction?",
        cloze_expected_concept="Limit Comparison Test with positivity check",
    )


def test_render_teaching_view_control_mode_hides_diff_and_patch():
    item = _sample_item()
    view = render_teaching_view(item, mode="control")
    assert view["mode"] == "control"
    assert "thinking_diff" not in view
    assert "if_then_patch" not in view
    assert "think_column" not in view
    assert view["reference_proof"] == item.formal_proof
    assert view["variant_problem_id"] == item.variant_problem_id


def test_render_teaching_view_treatment_mode_limits_pivots_and_includes_two_columns():
    item = _sample_item()
    view = render_teaching_view(item, mode="treatment")
    assert view["mode"] == "treatment"
    pivots = [s for s in view["thinking_diff"] if s["kind"] == "minimal_edit"]
    assert 1 <= len(pivots) <= 2
    assert len(view["think_column"]) >= 1
    assert len(view["formal_column"]) >= 1
    assert view["if_then_patch"]["patch_id"] == "patch_lct"


def test_build_teaching_item_caps_minimal_edits_at_two():
    class TooManyEditsLLM(OfflineMockLLMClient):
        def complete_json(self, tier, system_prompt, user_prompt):
            if "thinking diff" in system_prompt.lower():
                return {
                    "thinking_diff": [
                        {"step_index": i, "kind": "minimal_edit", "student_segment": f"s{i}", "master_segment": f"m{i}", "rationale": "r"}
                        for i in range(1, 5)
                    ],
                    "if_then_patch": {
                        "patch_id": "p1",
                        "trigger_when": "t",
                        "avoid_habit": "a",
                        "do_instead": "d",
                    },
                    "think_column": ["t1"],
                    "formal_column": ["f1"],
                    "cloze_prompt": "fill",
                    "cloze_expected_concept": "LCT",
                }
            return super().complete_json(tier, system_prompt, user_prompt)

    core, variant = _problems()
    profile = StudentProfile(student_id="alice")
    item = build_teaching_item(core, variant, "draft", "master cot", profile, TooManyEditsLLM())
    pivots = [s for s in item.thinking_diff if s.kind == "minimal_edit"]
    assert 1 <= len(pivots) <= 2


def test_evaluate_cloze_and_hint_returns_patch_without_spoiling_full_proof():
    item = _sample_item()
    llm = OfflineMockLLMClient()

    wrong = evaluate_cloze_and_hint(item, student_fill="I guess just drop the -n", llm=llm)
    assert wrong["is_correct"] is False
    assert wrong["patch_hint"]["patch_id"] == "patch_lct"
    assert item.formal_proof not in wrong["feedback"]

    right = evaluate_cloze_and_hint(item, student_fill="改用极限比较判别法 (LCT) 并先验正项", llm=llm)
    assert right["is_correct"] is True


def test_cloze_string_false_and_malformed_diff_are_handled_safely():
    class StringFalseClozeLLM(OfflineMockLLMClient):
        def complete_json(self, tier, system_prompt, user_prompt):
            sp = system_prompt.lower()
            if "thinking diff" in sp:
                return {
                    "thinking_diff": [
                        {
                            "step_index": "Step 1",
                            "kind": "minimal_edit",
                            "student_segment": "s",
                            "master_segment": "m",
                            "rationale": "r",
                        }
                    ],
                    "if_then_patch": "not-a-dict",
                    "think_column": ["t1"],
                    "formal_column": ["f1"],
                }
            if "cloze" in sp:
                return {"is_correct": "false", "feedback": "Not quite."}
            return super().complete_json(tier, system_prompt, user_prompt)

    item = _sample_item()
    res = evaluate_cloze_and_hint(item, "guess", StringFalseClozeLLM())
    assert res["is_correct"] is False
    assert "patch_hint" in res

    core, variant = _problems()
    built = build_teaching_item(core, variant, "draft", "master", StudentProfile(student_id="alice"), StringFalseClozeLLM())
    assert len(built.thinking_diff) == 1
    assert built.thinking_diff[0].step_index == 1
    assert built.if_then_patch.patch_id != ""
