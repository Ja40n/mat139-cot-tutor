import io
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.colab_pipeline import run_colab_pipeline_dry_run
from mat139_tutor.llm_client import OfflineMockLLMClient

BANK_PATH = Path(__file__).resolve().parents[1] / "data" / "mat139_series_bank.json"


def test_end_to_end_pilot_flow_capture_export_import_audit_and_control_group(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # 0. Homepage serves UI HTML
    home = client.get("/")
    assert home.status_code == 200
    assert "MAT139" in home.text

    # 1. Fetch problems
    probs_resp = client.get("/api/problems")
    assert probs_resp.status_code == 200
    problems = probs_resp.json()
    assert len(problems) == 24

    # 2. Scratchpad image OCR endpoint
    ocr_resp = client.post(
        "/api/ocr-scratchpad",
        json={
            "problem_id": "ser_core_01",
            "image_data_url": "data:image/png;base64,iVBORw0KGgo=",
        },
    )
    assert ocr_resp.status_code == 200
    assert "transcription" in ocr_resp.json()

    # 3. Submit raw trace and receive cued recall + micro probes
    trace_resp = client.post(
        "/api/students/alice/traces",
        json={
            "trace_id": "t_01",
            "problem_id": "ser_core_01",
            "draft_text": "Tried direct comparison with 1/n^2, stuck on minus sign.",
            "events": [
                {"timestamp_ms": 1000, "kind": "input", "payload": "Try 1/n^2"},
                {"timestamp_ms": 12000, "kind": "pause", "payload": "11000"},
                {"timestamp_ms": 15000, "kind": "delete", "payload": "<= (n+1)/n^3"},
            ],
        },
    )
    assert trace_resp.status_code == 200
    trace_body = trace_resp.json()
    assert len(trace_body["cued_recall_questions"]) >= 1
    assert len(trace_body["micro_probes"]) >= 1

    # 4. Update follow-up answers on the trace
    followup_resp = client.post(
        "/api/students/alice/traces/t_01/followups",
        json={
            "cued_recall": [
                {
                    "hotspot_summary": "pause 11s",
                    "question": trace_body["cued_recall_questions"][0],
                    "student_answer": "Wasn't sure if dropping -n flips inequality.",
                }
            ],
            "micro_probes": [
                {
                    "probe_id": "probe_strategy",
                    "question": "Preferred move?",
                    "options": ["LCT", "DCT"],
                    "student_answer": "DCT",
                }
            ],
        },
    )
    assert followup_resp.status_code == 200

    # 5. Export student_bundle.zip
    export_resp = client.post("/api/students/alice/export-bundle")
    assert export_resp.status_code == 200
    assert export_resp.headers["content-type"] == "application/zip"
    student_zip = tmp_path / "downloaded_student_bundle.zip"
    student_zip.write_bytes(export_resp.content)

    # 6. Simulate Colab training dry run to produce teaching_bundle.zip
    teaching_zip = tmp_path / "teaching_bundle.zip"
    run_colab_pipeline_dry_run(
        student_bundle_zip=student_zip,
        bank_path=BANK_PATH,
        out_teaching_zip=teaching_zip,
        llm=OfflineMockLLMClient(),
        max_problems=2,
    )

    # 7. Reject mismatched student import (bob != alice)
    bad_import = client.post(
        "/api/students/bob/import-teaching-bundle",
        files={"file": ("teaching_bundle.zip", io.BytesIO(teaching_zip.read_bytes()), "application/zip")},
    )
    assert bad_import.status_code == 400

    # 8. Valid import for alice
    ok_import = client.post(
        "/api/students/alice/import-teaching-bundle",
        files={"file": ("teaching_bundle.zip", io.BytesIO(teaching_zip.read_bytes()), "application/zip")},
    )
    assert ok_import.status_code == 200
    assert ok_import.json()["imported_count"] == 2

    # 9. Researcher audit list & approve
    audit_list = client.get("/api/students/alice/audit").json()
    assert len(audit_list) == 2
    first_item_id = audit_list[0]["item"]["item_id"]
    mark_resp = client.post(
        f"/api/students/alice/audit/{first_item_id}",
        json={"status": "approved", "reviewer_note": "No fallacy found"},
    )
    assert mark_resp.status_code == 200

    # 10. Teaching view: treatment vs control isolation
    treat = client.get(f"/api/students/alice/teaching/{first_item_id}?mode=treatment").json()
    assert treat["mode"] == "treatment"
    assert "thinking_diff" in treat and "if_then_patch" in treat

    ctrl = client.get(f"/api/students/alice/teaching/{first_item_id}?mode=control").json()
    assert ctrl["mode"] == "control"
    assert "thinking_diff" not in ctrl
    assert "if_then_patch" not in ctrl
    assert "reference_proof" in ctrl

    # 11. Cloze verification endpoint
    cloze_resp = client.post(
        f"/api/students/alice/teaching/{first_item_id}/cloze",
        json={"student_fill": "先验正项再改用极限比较判别法 LCT"},
    )
    assert cloze_resp.status_code == 200
    assert cloze_resp.json()["is_correct"] is True


def test_control_group_isolation_and_frontend_security_hygiene(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    client.post(
        "/api/students/alice/traces",
        json={"trace_id": "t1", "problem_id": "ser_core_01", "draft_text": "stuck"},
    )
    gen_resp = client.post("/api/students/alice/dry-run-generate?max_problems=1")
    assert gen_resp.status_code == 200

    # Dedicated summary endpoint must NOT leak master_cot, thinking_diff, or if_then_patch
    summary_resp = client.get("/api/students/alice/teaching-items")
    assert summary_resp.status_code == 200
    summaries = summary_resp.json()
    assert len(summaries) == 1
    assert "item_id" in summaries[0]
    assert "master_cot" not in summaries[0]
    assert "thinking_diff" not in summaries[0]
    assert "if_then_patch" not in summaries[0]

    # Variant problem in teaching view must NOT spoil reference_proof or valid_strategies
    item_id = summaries[0]["item_id"]
    ctrl = client.get(f"/api/students/alice/teaching/{item_id}?mode=control").json()
    assert "reference_proof" not in ctrl["variant_problem"]
    assert "valid_strategies" not in ctrl["variant_problem"]
    assert "answer_type" not in ctrl["variant_problem"]

    # Frontend hygiene checks
    html = client.get("/").text
    assert "function escapeHtml" in html
    assert "/teaching-items" in html
    assert "latestOcr = { transcription: \"\", crossed_out_notes: [] }" in html


def test_variant_submission_rating_patchbook_byo_and_analytics_endpoints(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # Save a trace for alice
    client.post(
        "/api/students/alice/traces",
        json={"trace_id": "t1", "problem_id": "ser_core_01", "draft_text": "stuck on minus"},
    )

    # BYO-Chat prompt generation + JSON import
    prof_prompt_resp = client.post("/api/students/alice/byo/profile-prompt")
    assert prof_prompt_resp.status_code == 200
    assert "dominant_intuitions" in prof_prompt_resp.json()["prompt"]

    prof_import = client.post(
        "/api/students/alice/byo/import-profile",
        json={"raw_json": '{"dominant_intuitions": ["dct"], "common_blindspots": ["sign_flip"], "summary": "ok"}'},
    )
    assert prof_import.status_code == 200

    teach_prompt_resp = client.post(
        "/api/students/alice/byo/teaching-prompt",
        json={"problem_id": "ser_core_01"},
    )
    assert teach_prompt_resp.status_code == 200
    assert "thinking_diff" in teach_prompt_resp.json()["prompt"]

    teach_import = client.post(
        "/api/students/alice/byo/import-teaching",
        json={
            "problem_id": "ser_core_01",
            "raw_json": '{"master_cot": "Step 1: LCT with 1/n^2", "thinking_diff": [{"step_index": 1, "kind": "minimal_edit", "student_segment": "dct", "master_segment": "lct", "rationale": "ok"}], "if_then_patch": {"patch_id": "patch_byo_1", "trigger_when": "minus", "avoid_habit": "dct", "do_instead": "lct"}}',
        },
    )
    assert teach_import.status_code == 200
    item_id = teach_import.json()["item_id"]

    # Patchbook endpoint
    pb = client.get("/api/students/alice/patchbook").json()
    assert len(pb) == 1 and pb[0]["patch_id"] == "patch_byo_1"

    # Variant submission (treatment pass + control fail)
    v_pass = client.post(
        f"/api/students/alice/teaching/{item_id}/variant-submit",
        json={
            "mode": "treatment",
            "student_proof": "Step 1: a_n>0, b_n=1/n^2>0. Step 2: By Limit Comparison Test lim=2, converges.",
            "time_spent_sec": 95,
        },
    )
    assert v_pass.status_code == 200
    assert v_pass.json()["is_rigorous"] is True

    v_ctrl_fail = client.post(
        f"/api/students/alice/teaching/{item_id}/variant-submit",
        json={"mode": "control", "student_proof": "stuck", "time_spent_sec": 150},
    )
    assert v_ctrl_fail.status_code == 200
    assert v_ctrl_fail.json()["is_rigorous"] is False
    assert "patch_hint" not in v_ctrl_fail.json()

    # Alignment rating
    rate_resp = client.post(
        f"/api/students/alice/teaching/{item_id}/rate",
        json={"mode": "treatment", "feels_like_my_thinking": 5, "clarity_score": 5, "comment": "super clear"},
    )
    assert rate_resp.status_code == 200

    # Analytics metrics + CSV + Markdown export
    metrics = client.get("/api/analytics/metrics").json()
    assert metrics["transfer"]["treatment"]["pass_rate"] == 1.0
    assert metrics["transfer"]["control"]["pass_rate"] == 0.0
    assert metrics["alignment"]["treatment_mean_feels_like_my_thinking"] == 5.0

    csv_resp = client.get("/api/analytics/export.csv")
    assert csv_resp.status_code == 200 and "alice" in csv_resp.text

    md_resp = client.get("/api/analytics/export.md")
    assert md_resp.status_code == 200 and "100.0%" in md_resp.text

    # Upgraded UI checks (undo canvas, ctrl+v paste, live LaTeX preview, analytics tab, patchbook, BYO-Chat)
    html = client.get("/").text
    assert "undoCanvas" in html
    assert "addEventListener(\"paste\"" in html
    assert "draftPreview" in html
    assert "/api/analytics/metrics" in html
    assert "/byo/teaching-prompt" in html
