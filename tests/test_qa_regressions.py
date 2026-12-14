from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.analytics import compute_experiment_metrics, export_experiment_csv
from mat139_tutor.app import create_app
from mat139_tutor.llm_client import OfflineMockLLMClient, parse_json_payload
from mat139_tutor.schemas import (
    IfThenPatch,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
    VariantSubmission,
)
from mat139_tutor.storage import StudentStorage

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"
PRIMER_PATH = ROOT / "data" / "mat139_primer.json"


class FailingLLM:
    def complete_json(self, tier, system_prompt, user_prompt):
        raise RuntimeError("Upstream 429 rate limit")

    def complete_vision_json(self, image_data_url, system_prompt, user_prompt):
        raise RuntimeError("Upstream 503 unavailable")


# --- P0-1: Read-only GET must never create phantom students ---
def test_readonly_gets_do_not_create_phantom_students(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    for ghost in ("friend_01", "typo_user", "ghost_99"):
        assert client.get(f"/api/students/{ghost}/readiness").status_code == 200
        assert client.get(f"/api/students/{ghost}/traces/summary").status_code == 200
        assert client.get(f"/api/students/{ghost}/audit").status_code == 200
        assert client.get(f"/api/students/{ghost}/teaching-items").status_code == 200
        assert client.get(f"/api/students/{ghost}/patchbook").status_code == 200
        assert client.get(f"/api/students/{ghost}/config").status_code == 200
    metrics = client.get("/api/analytics/metrics").json()
    assert metrics["total_students"] == 0


# --- P0-2: Readiness quiz rejects incomplete / out-of-range answers ---
def test_readiness_rejects_incomplete_or_out_of_range_answers(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    assert client.post("/api/students/s1/readiness-check", json={"answers": {}}).status_code in (400, 422)
    assert (
        client.post(
            "/api/students/s1/readiness-check",
            json={"answers": {"q_pseries": 99, "q_converse_trap": -1}},
        ).status_code
        in (400, 422)
    )


# --- P0-3: Rejected fallacy blocked in Tab 3, and re-import resets stale audit ---
def test_rejected_fallacy_blocked_and_reimport_resets_audit(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    client.post("/api/students/s1/dry-run-generate?max_problems=2")
    assert (
        client.post(
            "/api/students/s1/audit/item_ser_core_01",
            json={"status": "rejected_fallacy", "reviewer_note": "fallacy"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/students/s1/audit/item_ser_core_02",
            json={"status": "approved", "reviewer_note": "ok"},
        ).status_code
        == 200
    )

    # Rejected fallacy must be blocked in Tab 3 teaching view
    r_tab3 = client.get("/api/students/s1/teaching/item_ser_core_01?mode=treatment")
    assert r_tab3.status_code == 403

    # Re-importing a fresh bundle must reset stale audit decisions to pending
    client.post("/api/students/s1/dry-run-generate?max_problems=2")
    audit_rows = client.get("/api/students/s1/audit").json()
    status_02 = next(r["decision"]["status"] for r in audit_rows if r["item"]["item_id"] == "item_ser_core_02")
    assert status_02 == "pending"


# --- P0-6 + P2-4: First-attempt vs eventual pass rate & CSV whitespace formula + extra columns ---
def test_retry_metrics_separate_first_attempt_and_eventual_pass_rate(tmp_path: Path):
    store = StudentStorage(tmp_path)
    for idx, (rigorous, sec) in enumerate([(False, 60), (False, 120), (True, 180), (True, 190)], start=1):
        store.save_variant_submission(
            "s1",
            VariantSubmission(
                submission_id=f"sub_{idx}",
                student_id="s1",
                item_id="item_ser_core_01",
                variant_problem_id="ser_var_01",
                mode="treatment",
                student_proof=f"try {idx}",
                is_rigorous=rigorous,
                time_spent_sec=sec,
            ),
        )
    metrics = compute_experiment_metrics(store)
    t = metrics["transfer"]["treatment"]
    assert t["unique_item_count"] == 1
    assert t["first_attempt_pass_rate"] == 0.0
    assert t["eventual_pass_rate"] == 1.0
    assert t["pass_rate"] == 1.0
    assert t["avg_attempts"] == 4.0

    csv_text = export_experiment_csv(store)
    assert "attempt_index" in csv_text.splitlines()[0]
    assert "comment" in csv_text.splitlines()[0]
    assert "readiness_score" in csv_text.splitlines()[0]


# --- P1-8: Reject nonexistent item_id on audit/rating & reject duplicate item_ids in ZIP ---
def test_audit_rating_and_zip_validation_hardening(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    assert (
        client.post(
            "/api/students/s1/audit/does_not_exist",
            json={"status": "approved", "reviewer_note": ""},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/students/s1/teaching/does_not_exist/rate",
            json={"mode": "treatment", "feels_like_my_thinking": 5, "clarity_score": 5},
        ).status_code
        == 404
    )

    dup_item = TeachingItem(
        item_id="dup_1",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="d",
        master_cot="m",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(patch_id="p1", trigger_when="t", avoid_habit="a", do_instead="d"),
        formal_proof="p",
        cloze_prompt="c",
        cloze_expected_concept="LCT",
    )
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("manifest.json", TeachingBundleManifest(student_id="s1", item_count=2).model_dump_json())
        zf.writestr("teaching_items.json", json.dumps([dup_item.model_dump(), dup_item.model_dump()]))
    resp = client.post(
        "/api/students/s1/import-teaching-bundle",
        files={"file": ("dup.zip", io.BytesIO(zbuf.getvalue()), "application/zip")},
    )
    assert resp.status_code == 400


# --- P1-1: dry-run prioritizes student's actually attempted core problems ---
def test_dry_run_prioritizes_student_attempted_problems(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    for pid in ("ser_core_05", "ser_core_07", "ser_core_08"):
        client.post(
            "/api/students/s1/traces",
            json={"trace_id": f"tr_{pid}", "problem_id": pid, "draft_text": "attempt"},
        )
    client.post("/api/students/s1/dry-run-generate?max_problems=4")
    pids = {i["problem_id"] for i in client.get("/api/students/s1/teaching-items").json()}
    assert {"ser_core_05", "ser_core_07", "ser_core_08"}.issubset(pids)


# --- P1-2: OfflineMockLLMClient does NOT emit LCT fallacy on ser_core_02 (sin(n)) ---
def test_offline_mock_gives_strategy_appropriate_patch_for_ser_core_02(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    client.post("/api/students/s1/dry-run-generate?max_problems=2")
    view = client.get("/api/students/s1/teaching/item_ser_core_02?mode=treatment").json()
    assert view["if_then_patch"]["patch_id"] != "patch_lct_pivot"
    assert "dct" in view["if_then_patch"]["patch_id"].lower() or "直接比较" in view["if_then_patch"]["do_instead"]


# --- P1-3: Upstream Live LLM errors return 502 (or graceful export fallback), never 500 ---
def test_live_llm_errors_return_502_and_export_degrades_gracefully(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=FailingLLM()), raise_server_exceptions=False)
    client.post(
        "/api/students/s1/traces",
        json={"trace_id": "t1", "problem_id": "ser_core_01", "draft_text": "my draft"},
    )
    client.post(
        "/api/students/s1/byo/import-teaching",
        json={"problem_id": "ser_core_01", "raw_json": '{"master_cot": "ok"}'},
    )
    for url, payload in (
        ("/api/ocr-scratchpad", {"problem_id": "ser_core_01", "image_data_url": "data:image/png;base64,AA"}),
        ("/api/students/s1/dry-run-generate", None),
        ("/api/students/s1/teaching/item_ser_core_01/cloze", {"student_fill": "LCT"}),
    ):
        resp = client.post(url, json=payload) if payload is not None else client.post(url)
        assert resp.status_code == 502, f"Expected 502 for {url}, got {resp.status_code}"

    # Exporting student bundle degrades gracefully even when LLM profile distillation fails
    exp = client.post("/api/students/s1/export-bundle")
    assert exp.status_code == 200
    assert exp.headers["content-type"] == "application/zip"


# --- P1-4: Extended LaTeX JSON recovery & multi-fence + Chinese prose with braces ---
def test_parse_json_payload_preserves_extended_latex_and_multiple_fences():
    for cmd in (r"\boxed{1}", r"\tfrac{1}{2}", r"\textbf{ok}", r"\tilde{b}", r"\not= 0", r"\tau + \bmod"):
        parsed = parse_json_payload(f'{{"cot": "{cmd}"}}')
        assert all(ord(ch) >= 32 for ch in parsed["cot"]), f"Control char corruption for {cmd}: {parsed['cot']!r}"

    multi = '参考集合 {1, 2, 3} 与公式：\n```latex\n\\sum \\frac{1}{n^2}\n```\n输出如下：\n```json\n{"ok": true}\n```'
    assert parse_json_payload(multi)["ok"] is True


# --- P0-4 + P2-1: All 24 reference_proofs have explicit balanced $...$ & math fixes ---
def test_all_reference_proofs_have_balanced_math_and_bank_fixes():
    bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    by_id = {p["problem_id"]: p for p in bank}
    assert by_id["ser_core_08"]["answer_type"] == "converges"
    assert by_id["ser_var_08"]["answer_type"] == "converges"
    assert "telescoping" in by_id["ser_core_01"]["valid_strategies"]
    assert "Logarithmic" in by_id["ser_var_12"]["title"]

    for p in bank:
        proof = p["reference_proof"]
        assert "$" in proof, f"{p['problem_id']} reference_proof missing explicit $ math delimiters"
        assert proof.count("$") % 2 == 0, f"{p['problem_id']} unbalanced $ in reference_proof"
        for span in re.findall(r"\$([^$]+)\$", proof):
            assert span.count("{") == span.count("}"), f"{p['problem_id']} unbalanced braces in {span}"

    primer = json.loads(PRIMER_PATH.read_text(encoding="utf-8"))
    ratio_card = next(c for c in primer["tool_cards"] if c["card_id"] == "ratio_root_test")
    assert any("neq 0" in h or "!= 0" in h for h in ratio_card["mandatory_hypotheses"])


# --- P1-7: Persistent experiment group config & frontend checks (P0-2/P0-5/P1-5/P1-9) ---
def test_persistent_student_group_config_and_ui_fixes(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    cfg_set = client.post("/api/students/ctrl_friend/config", json={"experiment_group": "control"})
    assert cfg_set.status_code == 200
    assert client.get("/api/students/ctrl_friend/config").json()["experiment_group"] == "control"

    html = client.get("/").text
    # P0-2: no pre-checked default radio on Tab 0 or Tab 1
    assert '${oi === 0 ? "checked" : ""}' not in html
    assert '${oi===0?"checked":""}' not in html
    # P0-5: readiness UI reset on student change
    assert "resetAndLoadReadinessUI" in html
    # P1-1: global toast feedback
    assert "showToast" in html
    # P1-5: submitTrace sends scratchpad_image_b64
    assert "scratchpad_image_b64" in html
    # P1-7: student_view lock support
    assert "student_view" in html
    # P1-9: Tab 2 uses div.cot-box instead of <pre> so KaTeX renders
    assert "cot-box" in html


# --- v0.1.2 Retest Regressions (#1, #2, #3) ---
def test_parse_json_payload_preserves_multiline_english_newlines_with_latex():
    raw = r'{"master_cot": "Step 1: Check positivity.\nStep 2: Apply LCT.\nTherefore $\\frac{1}{n^2}$ converges."}'
    parsed = parse_json_payload(raw)
    assert "\nStep 2:" in parsed["master_cot"]
    assert "\nTherefore" in parsed["master_cot"]
    assert "\\frac{1}{n^2}" in parsed["master_cot"]


def test_retry_time_sums_delta_attempts_until_first_pass(tmp_path: Path):
    store = StudentStorage(tmp_path)
    store.save_variant_submission(
        "s1",
        VariantSubmission(
            submission_id="sub_1",
            student_id="s1",
            item_id="item_ser_core_01",
            variant_problem_id="ser_var_01",
            mode="treatment",
            student_proof="fail",
            is_rigorous=False,
            time_spent_sec=45,
            submitted_at="2026-12-14T04:00:00+00:00",
        ),
    )
    store.save_variant_submission(
        "s1",
        VariantSubmission(
            submission_id="sub_2",
            student_id="s1",
            item_id="item_ser_core_01",
            variant_problem_id="ser_var_01",
            mode="treatment",
            student_proof="pass",
            is_rigorous=True,
            time_spent_sec=10,
            submitted_at="2026-12-14T04:00:10+00:00",
        ),
    )
    m = compute_experiment_metrics(store)
    assert m["transfer"]["treatment"]["avg_time_sec"] == 55.0


def test_offline_mock_does_not_assign_sin_oscillation_patch_to_ser_core_03(tmp_path: Path):
    client = TestClient(create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient()))
    client.post("/api/students/s1/dry-run-generate?max_problems=4")
    view = client.get("/api/students/s1/teaching/item_ser_core_03?mode=treatment").json()
    assert view["if_then_patch"]["patch_id"] != "patch_dct_oscillation"
    assert "sin" not in view["if_then_patch"]["trigger_when"].lower()
    assert "发散" in view["if_then_patch"]["do_instead"]

