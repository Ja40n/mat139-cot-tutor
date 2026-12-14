import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.capture_service import extract_hotspots
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import RawTrace, TraceEvent
from mat139_tutor.storage import StudentStorage

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"
PRIMER_PATH = ROOT / "data" / "mat139_primer.json"


def test_primer_data_structure_and_balanced_latex():
    raw = json.loads(PRIMER_PATH.read_text(encoding="utf-8"))
    assert len(raw["definitions"]) == 3
    assert len(raw["benchmarks"]) == 2
    assert len(raw["tool_cards"]) == 6
    assert len(raw["readiness_quiz"]) >= 3

    card_ids = {c["card_id"] for c in raw["tool_cards"]}
    for expected in (
        "divergence_test",
        "direct_comparison",
        "limit_comparison",
        "integral_test",
        "ratio_root_test",
        "alternating_series",
    ):
        assert expected in card_ids

    for card in raw["tool_cards"]:
        assert len(card["mandatory_hypotheses"]) >= 1
        assert card["when_to_look_at_it"].strip() != ""


def test_extract_hotspots_captures_theorem_peek_events():
    events = [
        TraceEvent(timestamp_ms=2000, kind="theorem_peek", payload="direct_comparison"),
        TraceEvent(timestamp_ms=14000, kind="pause", payload="11000"),
    ]
    hotspots = extract_hotspots(events)
    kinds = {h["kind"] for h in hotspots}
    assert "theorem_peek" in kinds
    assert "pause" in kinds


def test_primer_api_readiness_grading_and_bundle_inclusion(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # 1. GET /api/primer returns definitions, benchmarks, tool_cards, and quiz WITHOUT leaking correct_index
    primer_resp = client.get("/api/primer")
    assert primer_resp.status_code == 200
    primer = primer_resp.json()
    assert len(primer["tool_cards"]) == 6
    assert all("correct_index" not in q for q in primer["readiness_quiz"])

    # 2. Submit readiness quiz with one intentional mistake -> detects blindspot and persists
    quiz = primer["readiness_quiz"]
    wrong_answers = {q["question_id"]: 0 for q in quiz}
    # Force at least one wrong answer by inspecting ground truth file
    raw_primer = json.loads(PRIMER_PATH.read_text(encoding="utf-8"))
    first_q = raw_primer["readiness_quiz"][0]
    wrong_answers[first_q["question_id"]] = (first_q["correct_index"] + 1) % len(first_q["options"])

    check_resp = client.post(
        "/api/students/zero_stu/readiness-check",
        json={"answers": wrong_answers},
    )
    assert check_resp.status_code == 200
    result = check_resp.json()
    assert result["total"] == len(quiz)
    assert first_q["blindspot_tag"] in result["detected_blindspots"]

    # 3. GET readiness status returns saved attempt
    saved_resp = client.get("/api/students/zero_stu/readiness")
    assert saved_resp.status_code == 200
    assert saved_resp.json()["student_id"] == "zero_stu"

    # 4. Submit trace with theorem_peek and export bundle -> readiness.json included in ZIP
    tr = client.post(
        "/api/students/zero_stu/traces",
        json={
            "trace_id": "t_peek_1",
            "problem_id": "ser_core_01",
            "draft_text": "",
            "events": [{"timestamp_ms": 3000, "kind": "theorem_peek", "payload": "limit_comparison"}],
        },
    )
    assert tr.status_code == 200
    assert any(h["kind"] == "theorem_peek" for h in tr.json()["hotspots"])

    exp = client.post("/api/students/zero_stu/export-bundle")
    assert exp.status_code == 200
    zip_path = tmp_path / "zero_stu.zip"
    zip_path.write_bytes(exp.content)
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert "readiness.json" in set(zf.namelist())
        readiness_data = json.loads(zf.read("readiness.json").decode("utf-8"))
        assert first_q["blindspot_tag"] in readiness_data["detected_blindspots"]

    # 5. Frontend contains Tab 0 primer and Tab 1 open-book toolbox with theorem_peek tracking
    html = client.get("/").text
    assert "tab-primer" in html
    assert "theorem_peek" in html
    assert "/api/primer" in html
