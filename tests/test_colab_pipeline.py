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
