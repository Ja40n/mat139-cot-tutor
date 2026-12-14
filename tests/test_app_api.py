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
