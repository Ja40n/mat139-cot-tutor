from mat139_tutor.byo_chat import (
    build_byo_profile_prompt,
    build_byo_teaching_prompt,
    import_byo_teaching_json,
)
from mat139_tutor.capture_service import extract_hotspots
from mat139_tutor.schemas import (
    IfThenPatch,
    ProofProblem,
    RawTrace,
    StudentProfile,
    TeachingItem,
    ThinkingDiffStep,
    TraceEvent,
)
from mat139_tutor.teaching_service import build_patchbook


def _core_and_variant() -> tuple[ProofProblem, ProofProblem]:
    core = ProofProblem(
        problem_id="ser_core_01",
        title="Rational Series",
        role="core",
        latex_statement="\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By LCT with 1/n^2, converges.",
    )
    variant = ProofProblem(
        problem_id="ser_var_01",
        title="Variant Rational",
        role="variant",
        paired_core_id="ser_core_01",
        latex_statement="\\sum_{n=3}^{\\infty} \\frac{2n+5}{n^3-2n^2}",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By LCT with 1/n^2, limit=2.",
    )
    return core, variant


def test_extract_hotspots_preserves_pre_erase_canvas_snapshot_flag():
    events = [
        TraceEvent(
            timestamp_ms=14000,
            kind="canvas_erase",
            payload="erased_region_1",
            snapshot_b64="data:image/png;base64,iVBORw0KGgo=",
        )
    ]
    hotspots = extract_hotspots(events)
    assert len(hotspots) == 1
    assert hotspots[0]["has_snapshot"] is True


def test_byo_chat_prompt_and_import_roundtrip():
    core, variant = _core_and_variant()
    profile = StudentProfile(student_id="alice", dominant_intuitions=["direct_comparison"])
    trace = RawTrace(trace_id="t1", student_id="alice", problem_id="ser_core_01", draft_text="stuck on -n")

    prof_prompt = build_byo_profile_prompt("alice", [trace])
    assert "dominant_intuitions" in prof_prompt and "stuck on -n" in prof_prompt

    teach_prompt = build_byo_teaching_prompt(core, variant, "stuck on -n", profile)
    assert "thinking_diff" in teach_prompt and "if_then_patch" in teach_prompt

    # Simulate user pasting raw ChatGPT/Gemini JSON wrapped in ```json with unescaped LaTeX
    pasted = r"""
    ```json
    {
      "master_cot": "Step 1: Keep 1/n^2 intuition. Step 2: Use LCT for \frac{n+1}{n^3-n}.",
      "thinking_diff": [
        {"step_index": 1, "kind": "keep", "student_segment": "1/n^2", "master_segment": "Keep 1/n^2", "rationale": "good"},
        {"step_index": 2, "kind": "minimal_edit", "student_segment": "direct bound", "master_segment": "Use LCT", "rationale": "avoids sign flip"}
      ],
      "if_then_patch": {
        "patch_id": "patch_lct_byo",
        "trigger_when": "Denominator has minus sign",
        "avoid_habit": "Direct inequality",
        "do_instead": "Use Limit Comparison with 1/n^2"
      },
      "think_column": ["Notice dominant term"],
      "formal_column": ["Apply LCT with a_n>0, b_n>0"],
      "cloze_prompt": "What test fixes the minus sign?",
      "cloze_expected_concept": "LCT"
    }
    ```
    """
    item = import_byo_teaching_json(pasted, core, variant, "stuck on -n")
    assert item.item_id == "item_ser_core_01"
    assert "\\frac" in item.master_cot
    assert item.if_then_patch.patch_id == "patch_lct_byo"


def test_build_patchbook_deduplicates_and_counts_occurrences():
    patch = IfThenPatch(
        patch_id="patch_lct",
        trigger_when="Minus in denominator",
        avoid_habit="Direct bound",
        do_instead="LCT",
    )
    items = [
        TeachingItem(
            item_id=f"item_{i}",
            problem_id=f"ser_core_0{i}",
            variant_problem_id=f"ser_var_0{i}",
            student_draft="d",
            master_cot="m",
            thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
            if_then_patch=patch,
            formal_proof="f",
            cloze_prompt="c",
            cloze_expected_concept="LCT",
        )
        for i in (1, 2)
    ]
    book = build_patchbook(items)
    assert len(book) == 1
    assert book[0]["patch_id"] == "patch_lct"
    assert book[0]["problem_ids"] == ["ser_core_01", "ser_core_02"]
    assert book[0]["count"] == 2
