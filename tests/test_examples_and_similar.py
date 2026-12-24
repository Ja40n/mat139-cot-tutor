from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.llm_client import OfflineMockLLMClient

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"


class FailingLLM:
    def complete_json(self, tier, system_prompt, user_prompt):
        raise RuntimeError("Upstream 503")

    def complete_vision_json(self, image_data_url, system_prompt, user_prompt):
        raise RuntimeError("Upstream 503")


def test_custom_intake_populates_two_worked_examples_with_balanced_latex(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    resp = client.post(
        "/api/problems/intake",
        json={
            "latex_statement": "Prove that for every integer $n$, if $n^2$ is odd then $n$ is odd.",
            "domain_hint": "Number Theory",
        },
    )
    assert resp.status_code == 200
    core = resp.json()["core"]
    examples = core.get("worked_examples", [])
    assert len(examples) >= 2
    for ex in examples:
        assert ex["title"].strip()
        assert ex["statement_latex"].strip()
        assert ex["key_idea"].strip()
        assert ex["short_proof"].strip()
        assert ex["statement_latex"].count("$") % 2 == 0
        assert ex["short_proof"].count("$") % 2 == 0


def test_similar_problem_api_generates_and_persists_without_phantom_student(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))

    # Unknown problem -> 404
    assert client.post("/api/problems/no_such_problem/similar").status_code == 404

    # Generate similar problem from a MAT139 integral proof problem (dar_core_01)
    r1 = client.post("/api/problems/dar_core_01/similar")
    assert r1.status_code == 200
    data = r1.json()
    assert data["source_problem_id"] == "dar_core_01"
    sim_core = data["core"]
    sim_var = data["variant"]
    assert sim_core["problem_id"].startswith("custom_")
    assert sim_var["paired_core_id"] == sim_core["problem_id"]
    assert sim_core["unit_id"] == "custom_intake"
    assert sim_core["latex_statement"].count("$") % 2 == 0
    assert len(sim_core["mandatory_checks"]) >= 2

    # Persisted into custom_intake and creates ZERO phantom students
    custom_probs = client.get("/api/units/custom_intake/problems").json()
    assert any(p["problem_id"] == sim_core["problem_id"] for p in custom_probs)
    assert client.get("/api/analytics/metrics").json()["total_students"] == 0

    # Upstream failure -> 502, never 500
    fail_client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=FailingLLM()), raise_server_exceptions=False)
    assert fail_client.post("/api/problems/ser_core_01/similar").status_code == 502


def test_nailong_favicon_and_logo_endpoints_served(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    r_png = client.get("/assets/nailong-study.png")
    assert r_png.status_code == 200
    assert "image/png" in r_png.headers["content-type"]

    r_ico = client.get("/assets/nailong-study.ico")
    assert r_ico.status_code == 200
    assert "image/" in r_ico.headers["content-type"]


def test_minimalist_ui_examples_and_similar_controls(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    html = client.get("/").text
    assert "/assets/nailong-study.ico" in html
    assert "/assets/nailong-study.png" in html
    assert "generateSimilarProblem" in html
    assert "举一反三" in html
    assert "moreMenuBtn" in html
    assert "primerExamples" in html
