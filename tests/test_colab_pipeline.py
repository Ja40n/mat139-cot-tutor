import json
import zipfile
from pathlib import Path

from mat139_tutor.colab_pipeline import (
    ColabTrainConfig,
    next_beta,
    run_colab_pipeline_dry_run,
    select_preference_pairs,
)
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import (
    JudgeResult,
    PreferencePair,
    ProofProblem,
    RawTrace,
    StudentProfile,
)
from mat139_tutor.storage import StudentStorage

BANK_PATH = Path(__file__).resolve().parents[1] / "data" / "mat139_series_bank.json"
NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "colab" / "train_and_generate.ipynb"


def _problem() -> ProofProblem:
    return ProofProblem(
        problem_id="ser_core_01",
        title="Rational Series",
        role="core",
        latex_statement="\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By LCT with 1/n^2, converges.",
    )


def test_gpu_tier_config_selects_4b_for_t4_and_7b_for_l4():
    t4_cfg = ColabTrainConfig.for_gpu_tier("T4_16G")
    l4_cfg = ColabTrainConfig.for_gpu_tier("L4_24G")
    assert "4B" in t4_cfg.base_model_id or "3B" in t4_cfg.base_model_id
    assert "7B" in l4_cfg.base_model_id or "8B" in l4_cfg.base_model_id
    assert t4_cfg.load_in_4bit is True
    assert l4_cfg.load_in_4bit is True


def test_select_preference_pairs_picks_lowest_kl_rigorous_candidate():
    prob = _problem()
    candidates = [
        "Rigorous textbook proof far from student",
        "Rigorous proof close to student style",
        "Plausible fallacy skipping positivity",
    ]
    judges = [
        JudgeResult(passed_fast_screen=True, is_rigorous=True, style_alignment_score=0.4),
        JudgeResult(passed_fast_screen=True, is_rigorous=True, style_alignment_score=0.9),
        JudgeResult(passed_fast_screen=True, is_rigorous=False, first_error_step=1, error_reason="fallacy"),
    ]
    kl_scores = [2.4, 0.35, 0.2]

    pairs = select_preference_pairs(prob, candidates, judges, kl_scores, fallback_repair=None)
    assert len(pairs) >= 1
    assert pairs[0].chosen == "Rigorous proof close to student style"
    assert pairs[0].kl_score == 0.35
    assert pairs[0].rejected in {
        "Plausible fallacy skipping positivity",
        "Rigorous textbook proof far from student",
    }


def test_zero_win_rate_injects_cold_start_repair_and_relaxes_beta():
    prob = _problem()
    candidates = ["Broken attempt 1", "Broken attempt 2"]
    judges = [
        JudgeResult(passed_fast_screen=True, is_rigorous=False, error_reason="wrong bound"),
        JudgeResult(passed_fast_screen=False, is_rigorous=False, error_reason="empty"),
    ]
    kl_scores = [0.1, 0.2]
    fallback = PreferencePair(
        problem_id=prob.problem_id,
        prompt="Prove",
        chosen="Minimal edit LCT proof",
        rejected="Stuck draft",
        source="cold_start_repair",
        kl_score=0.0,
    )

    pairs = select_preference_pairs(prob, candidates, judges, kl_scores, fallback_repair=fallback)
    assert len(pairs) == 1
    assert pairs[0].source == "cold_start_repair"
    assert pairs[0].chosen == "Minimal edit LCT proof"

    relaxed = next_beta(current_beta=0.3, win_rate=0.0, schedule=[0.3, 0.15, 0.08], min_win_rate=0.25)
    assert relaxed == 0.15
    kept = next_beta(current_beta=0.15, win_rate=0.6, schedule=[0.3, 0.15, 0.08], min_win_rate=0.25)
    assert kept == 0.15


def test_colab_dry_run_produces_valid_teaching_bundle_and_notebook_is_valid_json(tmp_path: Path):
    store = StudentStorage(tmp_path)
    store.save_trace(
        "alice",
        RawTrace(
            trace_id="t1",
            student_id="alice",
            problem_id="ser_core_01",
            draft_text="Tried direct bound, stuck.",
        ),
    )
    store.save_profile("alice", StudentProfile(student_id="alice", sample_count=1))
    student_zip = tmp_path / "student_bundle.zip"
    store.export_student_bundle("alice", student_zip)

    out_teaching_zip = tmp_path / "teaching_bundle.zip"
    result_zip = run_colab_pipeline_dry_run(
        student_bundle_zip=student_zip,
        bank_path=BANK_PATH,
        out_teaching_zip=out_teaching_zip,
        llm=OfflineMockLLMClient(),
        max_problems=2,
    )
    assert result_zip.exists()
    with zipfile.ZipFile(result_zip, "r") as zf:
        assert {"manifest.json", "teaching_items.json"}.issubset(set(zf.namelist()))
    imported = store.import_teaching_bundle("alice", result_zip)
    assert len(imported) == 2

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5


def test_dry_run_selects_repaired_master_cot_and_uses_ocr_transcription(tmp_path: Path):
    from mat139_tutor.colab_pipeline import format_proof_prompt

    assert "### Problem" in format_proof_prompt("\\sum 1/n^2")
    assert "### Thinking" in format_proof_prompt("\\sum 1/n^2")

    store = StudentStorage(tmp_path)
    store.save_trace(
        "alice",
        RawTrace(
            trace_id="t_ocr",
            student_id="alice",
            problem_id="ser_core_01",
            draft_text="",
            ocr_transcription="Handwritten draft: tried direct bound and got stuck.",
        ),
    )
    store.save_profile("alice", StudentProfile(student_id="alice", sample_count=1))
    s_zip = tmp_path / "student_bundle.zip"
    store.export_student_bundle("alice", s_zip)

    t_zip = tmp_path / "teaching_bundle.zip"
    run_colab_pipeline_dry_run(
        student_bundle_zip=s_zip,
        bank_path=BANK_PATH,
        out_teaching_zip=t_zip,
        llm=OfflineMockLLMClient(),
        max_problems=1,
    )
    items = store.import_teaching_bundle("alice", t_zip)
    assert len(items) == 1
    assert "Handwritten draft" in items[0].student_draft
    # Master CoT must be the repaired proof, NOT the stuck student draft!
    assert "Step 1" in items[0].master_cot
    assert items[0].master_cot != items[0].student_draft

    # Verify Colab notebook fixes: ref_adapter_name, prepare_model_for_kbit_training, unload, format_proof_prompt, all_pairs guard
    nb_src = "\n".join(
        "".join(cell.get("source", []))
        for cell in json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    )
    assert "prepare_model_for_kbit_training" in nb_src
    assert "ref_adapter_name" in nb_src
    assert ".unload()" in nb_src
    assert "format_proof_prompt" in nb_src
    assert "if not all_pairs:" in nb_src
    assert "ocr_transcription" in nb_src


def test_format_proof_prompt_is_domain_agnostic():
    from mat139_tutor.colab_pipeline import format_proof_prompt

    stmt = "If W is a subspace of V, then 0 \\in W."
    with_domain = format_proof_prompt(stmt, domain="Linear Algebra")
    assert "### Problem" in with_domain
    assert "### Thinking" in with_domain
    assert "Linear Algebra" in with_domain
    assert "convergence or divergence" not in with_domain.lower()

    without_domain = format_proof_prompt(stmt)
    assert "### Problem" in without_domain
    assert "### Thinking" in without_domain
    assert stmt in without_domain
    assert "convergence or divergence" not in without_domain.lower()


def test_dry_run_uses_problems_snapshot_for_single_custom_number_theory_problem(tmp_path: Path):
    from mat139_tutor.teaching_service import build_teaching_item

    core = ProofProblem(
        problem_id="custom_nt_core",
        title="Even Square Implies Even",
        role="core",
        latex_statement="Prove that for every integer n, if n^2 is even then n is even.",
        answer_type="proof",
        valid_strategies=["contrapositive", "contradiction"],
        proof_methods=["contrapositive"],
        reference_proof=(
            "Proof by contrapositive: assume n is odd, so n = 2k + 1 for some integer k. "
            "Then n^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1. Since 2k^2 + 2k is an integer, n^2 is odd."
        ),
        common_misconceptions=["Proving the converse instead of the contrapositive"],
        patch_family="contrapositive_parity",
        unit_id="custom_intake",
        domain="Number Theory",
        mandatory_checks=[
            "State the contrapositive explicitly: if n is odd then n^2 is odd",
            "Verify 2k^2 + 2k is an integer",
        ],
        skill_category="contradiction_and_contrapositive",
        reference_status="user_provided",
        source="custom_intake",
    )
    var = ProofProblem(
        problem_id="custom_nt_var",
        title="Odd Square Implies Odd",
        role="variant",
        paired_core_id="custom_nt_core",
        latex_statement="Prove that for every integer m, if m^2 is odd then m is odd.",
        answer_type="proof",
        valid_strategies=["contrapositive"],
        proof_methods=["contrapositive"],
        reference_proof=(
            "Proof by contrapositive: assume m is even, so m = 2k for some integer k. "
            "Then m^2 = 2(2k^2), where 2k^2 is an integer, so m^2 is even."
        ),
        common_misconceptions=["Proving the converse"],
        patch_family="contrapositive_parity",
        unit_id="custom_intake",
        domain="Number Theory",
        mandatory_checks=[
            "State the contrapositive explicitly: if m is even then m^2 is even",
            "Verify 2k^2 is an integer",
        ],
        skill_category="contradiction_and_contrapositive",
        reference_status="ai_generated_unverified",
        source="custom_intake",
    )

    store = StudentStorage(tmp_path)
    store.save_trace(
        "alice",
        RawTrace(
            trace_id="t_nt",
            student_id="alice",
            problem_id="custom_nt_core",
            draft_text="Tried writing n^2 = 2k directly and got stuck taking square root.",
        ),
    )
    store.save_profile("alice", StudentProfile(student_id="alice", sample_count=1))
    s_zip = tmp_path / "student_bundle.zip"
    store.export_student_bundle(
        "alice",
        s_zip,
        problems_snapshot=[core, var],
        unit_id="custom_intake",
    )

    t_zip = tmp_path / "teaching_bundle.zip"
    result_zip = run_colab_pipeline_dry_run(
        student_bundle_zip=s_zip,
        bank_path=None,
        out_teaching_zip=t_zip,
        llm=OfflineMockLLMClient(),
        max_problems=4,
        teaching_item_builder=build_teaching_item,
    )
    assert result_zip.exists()

    items = store.import_teaching_bundle("alice", t_zip)
    assert len(items) == 1
    assert items[0].problem_id == "custom_nt_core"
    assert items[0].variant_problem_id == "custom_nt_var"
    assert items[0].domain == "Number Theory"
    assert items[0].unit_id == "custom_intake"
    assert items[0].if_then_patch.patch_id != "patch_lct_pivot"

    nb_src = "\n".join(
        "".join(cell.get("source", []))
        for cell in json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    )
    assert "load_problems_snapshot_from_bundle" in nb_src
