import json
import zipfile
from pathlib import Path

import pytest

from mat139_tutor.colab_pipeline import select_preference_pairs
from mat139_tutor.judge_and_augment import build_sft_dataset
from mat139_tutor.llm_client import OfflineMockLLMClient, parse_json_payload
from mat139_tutor.schemas import (
    IfThenPatch,
    JudgeResult,
    ProofProblem,
    RawTrace,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
)
from mat139_tutor.storage import BundleValidationError, StudentStorage

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"
PYPROJECT_PATH = ROOT / "pyproject.toml"


def test_pyproject_declares_python_dotenv_directly():
    content = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert "python-dotenv" in content


def test_bank_ser_var_01_title_and_ser_var_03_proof_polished():
    raw = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    by_id = {item["problem_id"]: item for item in raw}
    assert "Square Root" not in by_id["ser_var_01"]["title"]
    assert "Quadratic" in by_id["ser_var_01"]["title"] or "n^2" in by_id["ser_var_01"]["title"]
    assert "more simply" not in by_id["ser_var_03"]["reference_proof"].lower()


def test_import_teaching_bundle_rejects_mismatched_item_count(tmp_path: Path):
    store = StudentStorage(tmp_path)
    item = TeachingItem(
        item_id="item_1",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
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
            patch_id="p1", trigger_when="t", avoid_habit="a", do_instead="d"
        ),
        formal_proof="proof",
        cloze_prompt="fill",
        cloze_expected_concept="LCT",
    )
    bad_count_zip = tmp_path / "bad_count.zip"
    manifest = TeachingBundleManifest(student_id="alice", item_count=5)
    with zipfile.ZipFile(bad_count_zip, "w") as zf:
        zf.writestr("manifest.json", manifest.model_dump_json())
        zf.writestr("teaching_items.json", json.dumps([item.model_dump()]))

    with pytest.raises(BundleValidationError, match="item_count"):
        store.import_teaching_bundle("alice", bad_count_zip)


def test_select_preference_pairs_skips_identical_chosen_and_rejected():
    prob = ProofProblem(
        problem_id="ser_core_01",
        title="Test",
        role="core",
        latex_statement="\\sum 1/n^2",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="p-series",
    )
    identical = ["Same exact proof text", "Same exact proof text"]
    judges = [
        JudgeResult(passed_fast_screen=True, is_rigorous=True),
        JudgeResult(passed_fast_screen=True, is_rigorous=True),
    ]
    pairs = select_preference_pairs(prob, identical, judges, [0.1, 0.2], fallback_repair=None)
    assert pairs == []


def test_build_sft_dataset_skips_unknown_trace_problem_instead_of_mismapping():
    prob = ProofProblem(
        problem_id="ser_core_01",
        title="Known",
        role="core",
        latex_statement="\\sum 1/n^2",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="p-series",
    )
    unknown_trace = RawTrace(
        trace_id="t_unknown",
        student_id="alice",
        problem_id="ser_var_99",
        draft_text="UNIQUE_UNKNOWN_TRACE_DRAFT",
    )
    rows = build_sft_dataset(
        profile=StudentProfile(student_id="alice"),
        traces=[unknown_trace],
        bank=[prob],
        llm=OfflineMockLLMClient(),
        target_size=4,
        min_correct_ratio=0.5,
    )
    assert all(r["completion"] != "UNIQUE_UNKNOWN_TRACE_DRAFT" for r in rows)


def test_parse_json_payload_recovers_unescaped_latex_backslashes():
    # Raw LLM JSON often contains unescaped \sum, \frac, \ln, \infty
    raw = '{"proof": "Compare \\sum_{n=1}^{\\infty} \\frac{\\ln n}{n^2} with 1/n^{3/2}.", "ok": true}'
    # Also simulate truly single-backslash JSON as emitted by LLMs
    single_bs = r'{"proof": "Compare \sum_{n=1}^{\infty} \frac{\ln n}{n^2} with \sqrt{n}.", "ok": true}'
    parsed = parse_json_payload(single_bs)
    assert parsed["ok"] is True
    assert "\\sum" in parsed["proof"]
    assert "\\frac" in parsed["proof"]
    assert "\\infty" in parsed["proof"]
    assert "\x0c" not in parsed["proof"]
    assert parse_json_payload(raw)["ok"] is True
