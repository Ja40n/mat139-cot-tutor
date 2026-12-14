import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.analytics import export_experiment_csv
from mat139_tutor.app import create_app
from mat139_tutor.byo_chat import import_byo_profile_json, import_byo_teaching_json
from mat139_tutor.llm_client import OfflineMockLLMClient, parse_json_payload
from mat139_tutor.schemas import (
    AlignmentRating,
    IfThenPatch,
    ProofProblem,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
    VariantSubmission,
)
from mat139_tutor.storage import StudentStorage

BANK_PATH = Path(__file__).resolve().parents[1] / "data" / "mat139_series_bank.json"


def _prob() -> ProofProblem:
    return ProofProblem(
        problem_id="ser_core_01",
        title="Rational",
        role="core",
        latex_statement="Prove whether the series $\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}$ converges or diverges.",
        answer_type="converges",
        valid_strategies=["limit_comparison"],
        reference_proof="By LCT with 1/n^2, converges.",
    )


def test_long_or_dotted_item_id_variant_submit_uses_safe_unique_submission_id(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    long_item_id = "item.with.dots:" + ("x" * 50)
    item = TeachingItem(
        item_id=long_item_id,
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="draft",
        master_cot="cot",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(patch_id="p1", trigger_when="t", avoid_habit="a", do_instead="d"),
        formal_proof="proof",
        cloze_prompt="fill",
        cloze_expected_concept="LCT",
    )
    zpath = tmp_path / "long_id.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("manifest.json", TeachingBundleManifest(student_id="alice", item_count=1).model_dump_json())
        zf.writestr("teaching_items.json", json.dumps([item.model_dump()]))

    up = client.post(
        "/api/students/alice/import-teaching-bundle",
        files={"file": ("long_id.zip", io.BytesIO(zpath.read_bytes()), "application/zip")},
    )
    assert up.status_code == 200

    r1 = client.post(
        f"/api/students/alice/teaching/{long_item_id}/variant-submit",
        json={"mode": "treatment", "student_proof": "stuck", "used_patch_hint": False},
    )
    r2 = client.post(
        f"/api/students/alice/teaching/{long_item_id}/variant-submit",
        json={"mode": "treatment", "student_proof": "Step 1: LCT converges", "used_patch_hint": True},
    )
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["submission_id"] != r2.json()["submission_id"]


def test_csv_export_sanitizes_formula_injection_and_does_not_duplicate_ratings(tmp_path: Path):
    store = StudentStorage(tmp_path)
    store.save_variant_submission(
        "-alice",
        VariantSubmission(
            submission_id="sub_1",
            student_id="-alice",
            item_id="=SUM(A1:A2)",
            variant_problem_id="+ser_var_01",
            mode="treatment",
            student_proof="attempt 1",
            is_rigorous=False,
        ),
    )
    store.save_variant_submission(
        "-alice",
        VariantSubmission(
            submission_id="sub_2",
            student_id="-alice",
            item_id="=SUM(A1:A2)",
            variant_problem_id="+ser_var_01",
            mode="treatment",
            student_proof="attempt 2",
            is_rigorous=True,
        ),
    )
    store.save_alignment_rating(
        "-alice",
        AlignmentRating(
            student_id="-alice",
            item_id="=SUM(A1:A2)",
            mode="treatment",
            feels_like_my_thinking=5,
            clarity_score=4,
        ),
    )
    csv_text = export_experiment_csv(store)
    lines = [ln for ln in csv_text.strip().splitlines() if ln]
    assert len(lines) == 3  # header + 2 submissions
    # Formula cells must be neutralized with leading apostrophe
    assert "'-alice" in lines[1]
    assert "'=SUM(A1:A2)" in lines[1]
    assert "'+ser_var_01" in lines[1]
    # Rating (5,4) must appear ONLY ONCE (not duplicated across both submission rows)
    assert sum(1 for ln in lines[1:] if ",5,4," in ln) == 1


def test_byo_chat_handles_nulls_and_scalar_strings_without_crashing_or_char_splitting():
    prof = import_byo_profile_json(
        "alice",
        '{"dominant_intuitions": "direct_comparison", "common_blindspots": null, "summary": null}',
        sample_count=2,
    )
    assert prof.dominant_intuitions == ["direct_comparison"]
    assert prof.common_blindspots == []
    assert prof.summary == ""

    prob = _prob()
    item = import_byo_teaching_json(
        '{"master_cot": null, "thinking_diff": null, "think_column": "single step", "formal_column": null}',
        prob,
        prob,
        "my draft",
    )
    assert item.master_cot == prob.reference_proof
    assert item.think_column == ["single step"]
    assert item.formal_column == [prob.reference_proof]


def test_latex_statements_have_inline_math_delimiters_and_json_parser_preserves_text_and_rightarrow():
    raw = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    for p in raw:
        assert "$" in p["latex_statement"], f"Missing $ delimiters in {p['problem_id']}"

    parsed = parse_json_payload(r'{"note": "Use \text{LCT} as n \rightarrow \infty with \bar{a}_n"}')
    assert "\\text{LCT}" in parsed["note"]
    assert "\\rightarrow" in parsed["note"]
    assert "\\bar{a}_n" in parsed["note"]
