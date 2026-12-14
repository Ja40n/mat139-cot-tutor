from mat139_tutor.judge_and_augment import (
    build_sft_dataset,
    evaluate_proof_two_stage,
    generate_minimal_edit_repair,
)
from mat139_tutor.schemas import ProofProblem, RawTrace, StudentProfile


def _problem(pid: str = "ser_core_01") -> ProofProblem:
    return ProofProblem(
        problem_id=pid,
        title="Rational Series",
        role="core",
        latex_statement="\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}",
        answer_type="converges",
        valid_strategies=["limit_comparison", "direct_comparison"],
        reference_proof="By LCT with 1/n^2, converges.",
    )


class ScriptedLLM:
    def __init__(self, fast_resp=None, strong_resp=None, raise_strong=False):
        self.fast_resp = fast_resp or {"passed": True, "reason": "ok"}
        self.strong_resp = strong_resp or {
            "is_rigorous": True,
            "first_error_step": None,
            "error_reason": "",
            "style_alignment_score": 0.9,
            "edit_distance_score": 0.15,
        }
        self.raise_strong = raise_strong
        self.tier_calls: list[str] = []

    def complete_json(self, tier: str, system_prompt: str, user_prompt: str) -> dict:
        self.tier_calls.append(tier)
        if tier == "fast":
            if "augment" in system_prompt.lower():
                return {
                    "draft_cot": "Student-style stuck attempt",
                    "aligned_correct_cot": "Student-style start -> rigorous LCT proof",
                }
            return self.fast_resp
        if self.raise_strong:
            raise RuntimeError("Malformed JSON from upstream")
        if "minimal-edit repair" in system_prompt.lower():
            return {
                "repaired_cot": "Step 1: Keep dominant term. Step 2: Apply LCT with 1/n^2.",
                "formal_proof": "Formal LCT proof.",
            }
        return self.strong_resp

    def complete_vision_json(self, image_data_url: str, system_prompt: str, user_prompt: str) -> dict:
        return {}


def test_two_stage_judge_blocks_fast_failures_without_calling_strong_model():
    llm = ScriptedLLM(fast_resp={"passed": False, "reason": "Incomplete proof"})
    res = evaluate_proof_two_stage(
        problem=_problem(),
        candidate_cot="Step 1: looks convergent.",
        student_draft="maybe converges",
        llm=llm,
    )
    assert res.passed_fast_screen is False
    assert res.is_rigorous is False
    assert "strong" not in llm.tier_calls


def test_two_stage_judge_handles_malformed_or_out_of_range_step_safely():
    # Case 1: strong model raises malformed JSON error -> must fail closed (is_rigorous=False)
    llm_err = ScriptedLLM(raise_strong=True)
    res_err = evaluate_proof_two_stage(
        problem=_problem(),
        candidate_cot="Step 1: a\nStep 2: b",
        student_draft="draft",
        llm=llm_err,
    )
    assert res_err.passed_fast_screen is True
    assert res_err.is_rigorous is False
    assert "judge_error" in res_err.error_reason.lower() or res_err.error_reason != ""

    # Case 2: strong model returns out-of-range first_error_step (e.g. 999 on a 2-step CoT)
    llm_oob = ScriptedLLM(
        strong_resp={
            "is_rigorous": False,
            "first_error_step": 999,
            "error_reason": "Invalid inequality",
            "style_alignment_score": 0.7,
            "edit_distance_score": 0.3,
        }
    )
    res_oob = evaluate_proof_two_stage(
        problem=_problem(),
        candidate_cot="Step 1: a\nStep 2: b",
        student_draft="draft",
        llm=llm_oob,
    )
    assert res_oob.is_rigorous is False
    assert res_oob.first_error_step is None or 1 <= res_oob.first_error_step <= 2


def test_generate_minimal_edit_repair_creates_cold_start_pair():
    llm = ScriptedLLM()
    profile = StudentProfile(student_id="alice", dominant_intuitions=["direct_comparison"])
    pair = generate_minimal_edit_repair(
        problem=_problem(),
        student_draft="Tried direct bound, stuck.",
        profile=profile,
        llm=llm,
    )
    assert pair.source == "cold_start_repair"
    assert pair.rejected == "Tried direct bound, stuck."
    assert "LCT" in pair.chosen


def test_build_sft_dataset_enforces_min_correct_ratio():
    llm = ScriptedLLM()
    profile = StudentProfile(student_id="alice", dominant_intuitions=["direct_comparison"])
    bank = [_problem(f"ser_core_{i:02d}") for i in range(1, 7)]
    traces = [
        RawTrace(
            trace_id=f"t{i}",
            student_id="alice",
            problem_id=f"ser_core_{i:02d}",
            draft_text=f"Stuck draft {i}",
        )
        for i in range(1, 5)
    ]
    dataset = build_sft_dataset(
        profile=profile,
        traces=traces,
        bank=bank,
        llm=llm,
        target_size=20,
        min_correct_ratio=0.5,
    )
    assert len(dataset) == 20
    correct_count = sum(1 for row in dataset if row["sample_type"] == "correct_aligned")
    assert correct_count / len(dataset) >= 0.5


def test_two_stage_judge_string_false_and_contradictory_output_fail_closed():
    # String "false" must NEVER coerce via bool("false") == True
    llm_str_false = ScriptedLLM(
        fast_resp={"passed": "true", "reason": "ok"},
        strong_resp={
            "is_rigorous": "false",
            "first_error_step": 1,
            "error_reason": "Skipped positivity check",
            "style_alignment_score": 0.8,
            "edit_distance_score": 0.2,
        },
    )
    res1 = evaluate_proof_two_stage(_problem(), "Step 1: a\nStep 2: b", "draft", llm_str_false)
    assert res1.passed_fast_screen is True
    assert res1.is_rigorous is False
    assert res1.first_error_step == 1

    # Contradictory is_rigorous=True with non-empty error_reason must fail closed
    llm_contra = ScriptedLLM(
        strong_resp={
            "is_rigorous": True,
            "first_error_step": 2,
            "error_reason": "Inequality direction reversed",
        }
    )
    res2 = evaluate_proof_two_stage(_problem(), "Step 1: a\nStep 2: b", "draft", llm_contra)
    assert res2.is_rigorous is False
    assert res2.first_error_step == 2

    # Boolean first_error_step=True must NOT be treated as int step 1
    llm_bool_step = ScriptedLLM(
        strong_resp={
            "is_rigorous": False,
            "first_error_step": True,
            "error_reason": "Missing hypothesis",
        }
    )
    res3 = evaluate_proof_two_stage(_problem(), "Step 1: a\nStep 2: b", "draft", llm_bool_step)
    assert res3.is_rigorous is False
    assert res3.first_error_step is None

    # Fast screen string "false" must block strong model
    llm_fast_str_false = ScriptedLLM(fast_resp={"passed": "false", "reason": "no proof"})
    res4 = evaluate_proof_two_stage(_problem(), "Step 1: a", "draft", llm_fast_str_false)
    assert res4.passed_fast_screen is False
    assert "strong" not in llm_fast_str_false.tier_calls
