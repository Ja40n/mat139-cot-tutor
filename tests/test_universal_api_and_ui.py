from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Literal

from fastapi.testclient import TestClient

from mat139_tutor.app import MAX_UPLOAD_ZIP_BYTES, create_app
from mat139_tutor.llm_client import OfflineMockLLMClient

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"


class FailingLLMClient:
    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict:
        raise RuntimeError("Upstream LLM gateway timeout")

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        raise RuntimeError("Upstream Vision API unavailable")


class RecordingJudgeLLMClient(OfflineMockLLMClient):
    """Records the variant proof reference metadata seen by judge calls."""

    def __init__(self) -> None:
        self.judge_payloads: list[dict] = []

    def complete_json(
        self, tier: Literal["fast", "strong"], system_prompt: str, user_prompt: str
    ) -> dict:
        sp = system_prompt.lower()
        if "strict step-level" in sp:
            try:
                self.judge_payloads.append(json.loads(user_prompt))
            except json.JSONDecodeError:
                pass
        return super().complete_json(tier, system_prompt, user_prompt)


def _make_unit_pack_payload(
    *,
    unit_id: str = "alg_groups_demo",
    core_id: str = "grp_core_01",
    var_id: str = "grp_var_01",
    statement: str = "Prove that the identity element in a group $G$ is unique.",
    reference_proof: str = "Suppose $e, e' \\in G$ are identities. Then $e = ee' = e'$.",
) -> dict:
    return {
        "meta": {
            "unit_id": unit_id,
            "title": "Abstract Algebra: Groups",
            "domain": "Abstract Algebra",
            "description": "Group identity and inverse uniqueness proofs.",
            "default_checks": ["Explicitly apply identity axiom on both sides"],
            "is_builtin": False,
        },
        "primer": {
            "title": "Group Theory Primer",
            "subtitle": "Axioms before proofs",
            "definitions": [
                {
                    "id": "group_id",
                    "title": "Identity",
                    "intuition": "Acts neutrally on every element.",
                    "formal_latex": "$eg = ge = g$",
                    "example_latex": "$0 + x = x$",
                }
            ],
            "benchmarks": [],
            "tool_cards": [],
            "readiness_quiz": [
                {
                    "question_id": "grp_q1",
                    "prompt_latex": "For any group $G$, how many identity elements exist?",
                    "options": ["Exactly one", "Two", "Depends on $|G|$"],
                    "correct_index": 0,
                    "explanation": "Uniqueness follows from $e = ee' = e'$.",
                    "blindspot_tag": "identity_uniqueness",
                }
            ],
        },
        "problems": [
            {
                "problem_id": core_id,
                "title": "Identity Uniqueness",
                "role": "core",
                "latex_statement": statement,
                "answer_type": "proof",
                "valid_strategies": ["direct_proof"],
                "reference_proof": reference_proof,
                "common_misconceptions": ["Assuming $e = e'$ without computation"],
                "patch_family": "uniqueness_two_objects",
                "domain": "Abstract Algebra",
                "assumptions": ["$G$ is a group"],
                "goal": "Identity is unique",
                "mandatory_checks": ["Assume two identities $e, e'$ and compute $ee'$"],
                "skill_category": "existence_and_uniqueness",
            },
            {
                "problem_id": var_id,
                "title": "Inverse Uniqueness",
                "role": "variant",
                "paired_core_id": core_id,
                "latex_statement": "Prove that every element $a \\in G$ has a unique inverse.",
                "answer_type": "proof",
                "valid_strategies": ["direct_proof"],
                "reference_proof": "If $b, c$ are inverses of $a$, then $b = b(ac) = (ba)c = c$.",
                "common_misconceptions": ["Using commutativity in a general group"],
                "patch_family": "uniqueness_two_objects",
                "domain": "Abstract Algebra",
                "assumptions": ["$G$ is a group", "$a \\in G$"],
                "goal": "$b = c$",
                "mandatory_checks": ["Apply associativity explicitly"],
                "skill_category": "existence_and_uniqueness",
            },
        ],
    }


def _pack_to_zip_bytes(pack: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("unit.json", json.dumps(pack["meta"], ensure_ascii=False))
        zf.writestr("primer.json", json.dumps(pack["primer"], ensure_ascii=False))
        zf.writestr("problems.json", json.dumps(pack["problems"], ensure_ascii=False))
    return buf.getvalue()


def test_units_listing_switching_and_import_export_security(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # 1. Status keeps backward-compatible mat139_series counts + adds MAT139/MAT137 multi-unit metadata
    status = client.get("/api/status")
    assert status.status_code == 200
    st = status.json()
    assert st["problem_count"] == 24
    assert st["core_count"] == 12
    assert st["default_unit_id"] == "mat139_darboux"
    assert st["unit_count"] == 8  # 4 MAT139 + 3 MAT137 + custom_intake
    assert st["total_problem_count"] == 96
    assert st["custom_problem_count"] == 0
    assert "quantifier_and_order" in st["meta_skill_categories"]

    # 2. Units discovery returns the 7 MAT139/MAT137 builtin units in curriculum order + custom_intake
    units_resp = client.get("/api/units")
    assert units_resp.status_code == 200
    unit_ids = [u["unit_id"] for u in units_resp.json()]
    assert unit_ids == [
        "mat139_darboux",
        "mat139_ftc_and_inequalities",
        "mat139_improper_and_taylor",
        "mat139_series",
        "mat137_logic_and_limits",
        "mat137_continuity_and_bounds",
        "mat137_derivatives_and_mvt",
        "custom_intake",
    ]

    # 3. Default /api/problems returns mat139_series only; unit_id switches cleanly
    assert len(client.get("/api/problems").json()) == 24
    assert len(client.get("/api/problems?unit_id=mat139_darboux").json()) == 12
    assert len(client.get("/api/problems?unit_id=all").json()) == 96
    assert len(client.get("/api/units/mat139_darboux/problems").json()) == 12
    assert client.get("/api/units/does_not_exist/problems").status_code == 404
    assert client.get("/api/units/does_not_exist/primer").status_code == 404
    assert client.get("/api/primer?unit_id=does_not_exist").status_code == 404
    assert client.get("/api/units/does_not_exist/export").status_code == 404

    # 4. Primer sanitization hides answers on both /api/primer and /api/units/{id}/primer
    default_primer = client.get("/api/primer").json()
    assert default_primer["unit_id"] == "mat139_series"
    dar_primer = client.get("/api/units/mat139_darboux/primer").json()
    assert all("correct_index" not in q and "explanation" not in q for q in dar_primer["readiness_quiz"])
    dar_primer_legacy = client.get("/api/primer?unit_id=mat139_darboux").json()
    assert dar_primer_legacy["title"] == dar_primer["title"]

    # 5. Valid JSON import + export round-trip
    json_pack = _make_unit_pack_payload(unit_id="alg_groups_json", core_id="grp_j_core", var_id="grp_j_var")
    imp_json = client.post(
        "/api/units/import",
        files={"file": ("alg_groups_json.json", json.dumps(json_pack).encode("utf-8"), "application/json")},
    )
    assert imp_json.status_code == 200
    assert imp_json.json()["imported"] is True
    assert imp_json.json()["unit"]["unit_id"] == "alg_groups_json"
    assert len(client.get("/api/units/alg_groups_json/problems").json()) == 2

    exp = client.get("/api/units/alg_groups_json/export")
    assert exp.status_code == 200
    assert 'filename="alg_groups_json_unit_pack.json"' in exp.headers["content-disposition"]
    assert exp.json()["meta"]["unit_id"] == "alg_groups_json"
    assert len(exp.json()["problems"]) == 2

    # 6. Valid ZIP import
    zip_pack = _make_unit_pack_payload(unit_id="alg_groups_zip", core_id="grp_z_core", var_id="grp_z_var")
    imp_zip = client.post(
        "/api/units/import",
        files={"file": ("alg_groups_zip.zip", _pack_to_zip_bytes(zip_pack), "application/zip")},
    )
    assert imp_zip.status_code == 200
    assert imp_zip.json()["unit"]["unit_id"] == "alg_groups_zip"

    # 7. Security checks: path traversal unit_id -> 400
    traversal_pack = _make_unit_pack_payload(unit_id="../evil", core_id="tr_core", var_id="tr_var")
    bad_trav = client.post(
        "/api/units/import",
        files={"file": ("evil.json", json.dumps(traversal_pack).encode("utf-8"), "application/json")},
    )
    assert bad_trav.status_code == 400

    # 8. Security checks: overwriting existing builtin ser_core_01 -> 400
    conflict_pack = _make_unit_pack_payload(unit_id="sneaky_pack", core_id="ser_core_01", var_id="sneaky_var")
    bad_conflict = client.post(
        "/api/units/import",
        files={"file": ("conflict.json", json.dumps(conflict_pack).encode("utf-8"), "application/json")},
    )
    assert bad_conflict.status_code == 400

    # 9. Security checks: unbalanced '$' -> 400
    odd_dollar_pack = _make_unit_pack_payload(
        unit_id="odd_dollar_unit",
        core_id="od_core",
        var_id="od_var",
        statement="Broken latex $x + 1 without closing delimiter.",
    )
    bad_dollar = client.post(
        "/api/units/import",
        files={"file": ("odd.json", json.dumps(odd_dollar_pack).encode("utf-8"), "application/json")},
    )
    assert bad_dollar.status_code == 400

    # 10. Upload > 20 MB -> 413
    oversized = b"x" * (MAX_UPLOAD_ZIP_BYTES + 1)
    too_big = client.post(
        "/api/units/import",
        files={"file": ("huge.json", oversized, "application/json")},
    )
    assert too_big.status_code == 413

    # 11. Unit read/import MUST NOT create phantom students
    metrics = client.get("/api/analytics/metrics").json()
    assert metrics["total_students"] == 0


def test_custom_problem_intake_full_closed_loop_with_soft_warning_and_live_verify(tmp_path: Path):
    llm = RecordingJudgeLLMClient()
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=llm)
    client = TestClient(app)

    # 1. Free intake WITHOUT reference_proof creates ai_generated_unverified pair and NO phantom student
    intake_resp = client.post(
        "/api/problems/intake",
        json={
            "latex_statement": "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
            "domain_hint": "Number Theory",
            "title_hint": "Even Square Parity",
            "created_by_student_id": "ghost_check",
        },
    )
    assert intake_resp.status_code == 200
    core = intake_resp.json()["core"]
    variant = intake_resp.json()["variant"]
    core_id = core["problem_id"]
    var_id = variant["problem_id"]
    assert core["unit_id"] == "custom_intake"
    assert core["reference_status"] == "ai_generated_unverified"
    assert variant["paired_core_id"] == core_id

    # Read-only and intake MUST NOT pollute total_students
    assert client.get("/api/analytics/metrics").json()["total_students"] == 0

    # 2. Submit trace on custom problem & dry-run-generate for custom_intake
    tr = client.post(
        "/api/students/alice/traces",
        json={
            "trace_id": "t_custom_1",
            "problem_id": core_id,
            "draft_text": "If n is even then n^2 is even, wait that is converse.",
        },
    )
    assert tr.status_code == 200

    gen = client.post("/api/students/alice/dry-run-generate?unit_id=custom_intake&max_problems=2")
    assert gen.status_code == 200
    assert gen.json()["imported_count"] == 1

    # 3. Audit endpoint returns live problem AND variant_problem with ai_generated_unverified status
    audit = client.get("/api/students/alice/audit?unit_id=custom_intake").json()
    assert len(audit) == 1
    item_id = audit[0]["item"]["item_id"]
    assert audit[0]["problem"]["problem_id"] == core_id
    assert audit[0]["problem"]["reference_status"] == "ai_generated_unverified"
    assert audit[0]["variant_problem"]["problem_id"] == var_id

    # 4. Teaching items summary includes unit_id, domain, reference_status without leaking diff/patch
    summaries = client.get("/api/students/alice/teaching-items?unit_id=custom_intake").json()
    assert len(summaries) == 1
    assert summaries[0]["unit_id"] == "custom_intake"
    assert summaries[0]["domain"] == "Number Theory"
    assert summaries[0]["reference_status"] == "ai_generated_unverified"
    assert "thinking_diff" not in summaries[0]
    assert "if_then_patch" not in summaries[0]

    # 5. Tab 3 soft warning: ai_generated_unverified returns HTTP 200 with live status and warnings
    treat_unverified = client.get(f"/api/students/alice/teaching/{item_id}?mode=treatment")
    assert treat_unverified.status_code == 200
    tv = treat_unverified.json()
    assert tv["reference_status"] == "ai_generated_unverified"
    assert "critic_warnings" in tv
    assert tv["variant_reference_status"] == "ai_generated_unverified"
    assert tv["domain"] == "Number Theory"
    assert tv["unit_id"] == "custom_intake"
    assert "assumptions" in tv["problem"] and "goal" in tv["problem"]
    assert "mandatory_checks" in tv["problem"] and "prerequisite_cards" in tv["problem"]
    assert "reference_proof" not in tv["variant_problem"]
    assert "valid_strategies" not in tv["variant_problem"]

    # 6. Human verifies & revises core reference proof AND variant mandatory_checks
    revised_core_proof = "Human-verified contrapositive proof: assume $n = 2k+1$, then $n^2 = 2(2k^2+2k)+1$."
    revised_var_checks = ["HUMAN_CHECK_ASSOC_AND_EVEN_CLOSURE"]
    patch_core = client.patch(
        f"/api/problems/{core_id}/verify-reference",
        json={
            "reference_proof": revised_core_proof,
            "mandatory_checks": ["Explicitly write $2k^2 + 2k \\in \\mathbb{Z}$"],
            "reference_status": "ai_verified_by_human",
        },
    )
    assert patch_core.status_code == 200
    assert patch_core.json()["reference_status"] == "ai_verified_by_human"

    patch_var = client.patch(
        f"/api/problems/{var_id}/verify-reference",
        json={
            "mandatory_checks": revised_var_checks,
            "reference_status": "ai_verified_by_human",
        },
    )
    assert patch_var.status_code == 200

    # Builtin problem cannot be modified (400); missing problem returns 404
    assert (
        client.patch(
            "/api/problems/ser_core_01/verify-reference",
            json={"reference_proof": "tampered"},
        ).status_code
        == 400
    )
    assert (
        client.patch(
            "/api/problems/nonexistent_prob/verify-reference",
            json={"reference_proof": "x"},
        ).status_code
        == 404
    )

    # Odd unescaped '$' is rejected (400); escaped '\$' passes cleanly (200)
    assert (
        client.patch(
            f"/api/problems/{core_id}/verify-reference",
            json={"reference_proof": "Unbalanced $n = 2k+1 here."},
        ).status_code
        == 400
    )
    esc_patch = client.patch(
        f"/api/problems/{core_id}/verify-reference",
        json={
            "reference_proof": f"Price \\$5 note. {revised_core_proof}",
            "reference_status": "ai_verified_by_human",
        },
    )
    assert esc_patch.status_code == 200
    assert (
        client.patch(
            f"/api/problems/{core_id}/verify-reference",
            json={
                "reference_proof": revised_core_proof,
                "reference_status": "ai_verified_by_human",
            },
        ).status_code
        == 200
    )

    # 7. Live lookup WITHOUT regenerating student files: audit + Tab 3 control + variant submit see updates!
    audit_after = client.get("/api/students/alice/audit?unit_id=custom_intake").json()
    assert audit_after[0]["problem"]["reference_status"] == "ai_verified_by_human"
    assert audit_after[0]["problem"]["reference_proof"] == revised_core_proof
    assert audit_after[0]["variant_problem"]["mandatory_checks"] == revised_var_checks

    ctrl_after = client.get(f"/api/students/alice/teaching/{item_id}?mode=control")
    assert ctrl_after.status_code == 200
    cv = ctrl_after.json()
    assert cv["reference_status"] == "ai_verified_by_human"
    assert cv["variant_reference_status"] == "ai_verified_by_human"
    assert cv["reference_proof"] == revised_core_proof
    assert cv["formal_proof"] == revised_core_proof

    var_sub = client.post(
        f"/api/students/alice/teaching/{item_id}/variant-submit",
        json={"mode": "treatment", "student_proof": "Step 1: assume m even, m = 2k, m^2 = 2(2k^2)."},
    )
    assert var_sub.status_code == 200
    assert any(
        "HUMAN_CHECK_ASSOC_AND_EVEN_CLOSURE" in str(p) for p in llm.judge_payloads
    )

    # 8. Fallacy gate remains strictly HTTP 403
    mark = client.post(
        f"/api/students/alice/audit/{item_id}",
        json={"status": "rejected_fallacy", "reviewer_note": "Contains converse fallacy"},
    )
    assert mark.status_code == 200
    assert client.get(f"/api/students/alice/teaching/{item_id}?mode=treatment").status_code == 403
    assert client.get(f"/api/students/alice/teaching/{item_id}?mode=control").status_code == 403


def test_custom_intake_ocr_and_byo_endpoints_and_502_error_handling(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # 1. Empty / invalid input -> 422
    assert client.post("/api/problems/intake", json={"latex_statement": "  "}).status_code == 422
    assert client.post("/api/problems/intake/byo-prompt", json={"latex_statement": "12"}).status_code == 422
    assert (
        client.post(
            "/api/problems/intake/byo-import",
            json={"latex_statement": "a", "raw_json": "{}"},
        ).status_code
        == 422
    )

    # 2. OCR problem statement endpoint
    ocr = client.post(
        "/api/problems/ocr-statement",
        json={"image_data_url": "data:image/png;base64,iVBORw0KGgo="},
    )
    assert ocr.status_code == 200
    assert "latex_statement" in ocr.json()
    assert ocr.json()["domain_hint"] == "Number Theory"

    # 3. BYO intake prompt -> import closed loop
    stmt = "Prove that $\\ker(T)$ is a subspace of $V$ for a linear map $T: V \\to W$."
    bp = client.post(
        "/api/problems/intake/byo-prompt",
        json={"latex_statement": stmt, "domain_hint": "Linear Algebra"},
    )
    assert bp.status_code == 200
    assert "prerequisite_cards" in bp.json()["prompt"]

    raw_byo = json.dumps(
        {
            "title": "Kernel Is a Subspace",
            "domain": "Linear Algebra",
            "assumptions": ["$T: V \\to W$ is linear"],
            "goal": "$\\ker(T) \\le V$",
            "valid_strategies": ["subspace_test"],
            "mandatory_checks": ["Check $0_V \\in \\ker(T)$", "Check closure under addition and scalar multiplication"],
            "skill_category": "structure_and_definitions",
            "ai_reference_proof": "Since $T(0_V)=0_W$, $0_V \\in \\ker(T)$; linearity gives closure.",
            "variant": {
                "title": "Image Is a Subspace",
                "latex_statement": "Prove that $\\operatorname{im}(T)$ is a subspace of $W$.",
                "reference_proof": "Since $T(0_V)=0_W$, $0_W \\in \\operatorname{im}(T)$, and linearity gives closure.",
            },
        }
    )
    bi = client.post(
        "/api/problems/intake/byo-import",
        json={"latex_statement": stmt, "raw_json": raw_byo},
    )
    assert bi.status_code == 200
    assert bi.json()["core"]["domain"] == "Linear Algebra"
    assert bi.json()["variant"]["paired_core_id"] == bi.json()["core"]["problem_id"]

    # Bad JSON -> 400
    bad_bi = client.post(
        "/api/problems/intake/byo-import",
        json={"latex_statement": stmt, "raw_json": "{not json"},
    )
    assert bad_bi.status_code == 400

    # Zero phantom students created
    assert client.get("/api/analytics/metrics").json()["total_students"] == 0

    # 4. Upstream FailingLLM -> strictly HTTP 502 (never 500)
    failing_app = create_app(data_dir=tmp_path / "fail_env", bank_path=BANK_PATH, llm=FailingLLMClient())
    fail_client = TestClient(failing_app, raise_server_exceptions=False)
    assert (
        fail_client.post(
            "/api/problems/ocr-statement",
            json={"image_data_url": "data:image/png;base64,iVBORw0KGgo="},
        ).status_code
        == 502
    )
    assert (
        fail_client.post(
            "/api/problems/intake",
            json={"latex_statement": "Prove that $\\sqrt{2}$ is irrational."},
        ).status_code
        == 502
    )


def test_export_bundle_includes_problems_snapshot_for_custom_and_filtered_unit(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # Create a custom problem pair
    intake = client.post(
        "/api/problems/intake",
        json={
            "latex_statement": "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
            "reference_proof": "Contrapositive: if $n=2k+1$, then $n^2=2(2k^2+2k)+1$ is odd.",
            "domain_hint": "Number Theory",
        },
    ).json()
    core_id = intake["core"]["problem_id"]
    var_id = intake["variant"]["problem_id"]

    # Student submits traces in both mat139_series and custom_intake
    assert (
        client.post(
            "/api/students/bob/traces",
            json={"trace_id": "t_ser", "problem_id": "ser_core_01", "draft_text": "series draft"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/students/bob/traces",
            json={"trace_id": "t_cust", "problem_id": core_id, "draft_text": "parity draft"},
        ).status_code
        == 200
    )

    # Readiness check isolated per unit
    lim_primer = client.get("/api/primer?unit_id=mat137_logic_and_limits").json()
    lim_ans = {q["question_id"]: 0 for q in lim_primer["readiness_quiz"]}
    assert (
        client.post(
            "/api/students/bob/readiness-check?unit_id=mat137_logic_and_limits",
            json={"answers": lim_ans},
        ).status_code
        == 200
    )
    assert client.get("/api/students/bob/readiness?unit_id=mat137_logic_and_limits").json()["unit_id"] == "mat137_logic_and_limits"
    assert client.get("/api/students/bob/readiness?unit_id=mat139_series").json() is None

    # 1. Filtered export for custom_intake contains ONLY custom trace + custom core & paired variant snapshot
    exp_cust = client.post("/api/students/bob/export-bundle?unit_id=custom_intake")
    assert exp_cust.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp_cust.content), "r") as zf:
        traces = json.loads(zf.read("traces.json").decode("utf-8"))
        assert [t["problem_id"] for t in traces] == [core_id]
        snapshot = json.loads(zf.read("problems_snapshot.json").decode("utf-8"))
        snap_ids = {p["problem_id"] for p in snapshot}
        assert {core_id, var_id}.issubset(snap_ids)
        assert "ser_core_01" not in snap_ids

    # 2. Unfiltered export includes BOTH units' traces and paired problems_snapshot
    exp_all = client.post("/api/students/bob/export-bundle")
    assert exp_all.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp_all.content), "r") as zf:
        traces = json.loads(zf.read("traces.json").decode("utf-8"))
        assert {t["problem_id"] for t in traces} == {"ser_core_01", core_id}
        snapshot = json.loads(zf.read("problems_snapshot.json").decode("utf-8"))
        snap_ids = {p["problem_id"] for p in snapshot}
        assert {"ser_core_01", "ser_var_01", core_id, var_id}.issubset(snap_ids)

    # 3. BYO profile prompt filters by unit_id and includes domain label
    byo_cust = client.post("/api/students/bob/byo/profile-prompt?unit_id=custom_intake")
    assert byo_cust.status_code == 200
    assert byo_cust.json()["trace_count"] == 1
    assert "Number Theory" in byo_cust.json()["prompt"]


def test_multi_unit_dry_run_preserves_prior_unit_items_and_filters_patchbook_and_metrics(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    # Submit traces in both mat139_series and mat137_logic_and_limits
    client.post(
        "/api/students/carol/traces",
        json={"trace_id": "t_ser", "problem_id": "ser_core_01", "draft_text": "stuck on minus"},
    )
    client.post(
        "/api/students/carol/traces",
        json={"trace_id": "t_lim", "problem_id": "lim_core_01", "draft_text": "stuck on delta"},
    )

    # Run dry-run for mat139_series, then mat137_logic_and_limits -> prior unit items MUST be preserved!
    g1 = client.post("/api/students/carol/dry-run-generate?unit_id=mat139_series&max_problems=1")
    assert g1.status_code == 200 and g1.json()["imported_count"] == 1

    g2 = client.post("/api/students/carol/dry-run-generate?unit_id=mat137_logic_and_limits&max_problems=1")
    assert g2.status_code == 200 and g2.json()["imported_count"] == 1

    all_summaries = client.get("/api/students/carol/teaching-items").json()
    assert {s["problem_id"] for s in all_summaries} == {"ser_core_01", "lim_core_01"}
    assert len(client.get("/api/students/carol/teaching-items?unit_id=mat137_logic_and_limits").json()) == 1
    assert len(client.get("/api/students/carol/audit?unit_id=mat139_series").json()) == 1

    # Submit variant attempt on lim_core_01 only
    lim_item_id = next(s["item_id"] for s in all_summaries if s["problem_id"] == "lim_core_01")
    v_sub = client.post(
        f"/api/students/carol/teaching/{lim_item_id}/variant-submit",
        json={"mode": "treatment", "student_proof": "Step 1: let epsilon > 0, delta = epsilon/4, direct proof complete."},
    )
    assert v_sub.status_code == 200

    # Patchbook filtering by unit_id & skill_category
    pb_all = client.get("/api/students/carol/patchbook").json()
    pb_ser = client.get("/api/students/carol/patchbook?unit_id=mat139_series").json()
    pb_lim = client.get("/api/students/carol/patchbook?unit_id=mat137_logic_and_limits").json()
    assert len(pb_all) == 2
    assert len(pb_ser) == 1 and pb_ser[0]["unit_ids"] == ["mat139_series"]
    assert len(pb_lim) == 1 and pb_lim[0]["unit_ids"] == ["mat137_logic_and_limits"]
    lim_skill = pb_lim[0]["skill_category"]
    pb_skill = client.get(f"/api/students/carol/patchbook?skill_category={lim_skill}").json()
    assert any(p["patch_id"] == pb_lim[0]["patch_id"] for p in pb_skill)

    # Analytics metrics, CSV, and Markdown filtering by unit_id
    m_all = client.get("/api/analytics/metrics").json()
    m_ser = client.get("/api/analytics/metrics?unit_id=mat139_series").json()
    m_lim = client.get("/api/analytics/metrics?unit_id=mat137_logic_and_limits").json()
    assert m_all["total_teaching_items"] == 2
    assert m_ser["total_teaching_items"] == 1
    assert m_lim["total_teaching_items"] == 1
    assert m_ser["transfer"]["treatment"]["unique_item_count"] == 0
    assert m_lim["transfer"]["treatment"]["unique_item_count"] == 1

    csv_lim = client.get("/api/analytics/export.csv?unit_id=mat137_logic_and_limits").text
    assert "lim_core_01" in csv_lim
    assert "ser_core_01" not in csv_lim

    md_lim = client.get("/api/analytics/export.md?unit_id=mat137_logic_and_limits").text
    assert "mat137_logic_and_limits" in md_lim


def test_frontend_universal_ui_contracts(tmp_path: Path):
    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    html = home.text

    # Core universal DOM IDs
    for required_id in (
        'id="unitSelect"',
        'id="openIntakeBtn"',
        'id="importUnitLabel"',
        'id="importUnitInput"',
        'id="intakeModal"',
        'id="intakeStatement"',
        'id="intakePreview"',
        'id="intakeByoJson"',
        'id="patchSkillFilter"',
        'id="patchUnitFilter"',
        'id="analyticsUnitFilter"',
        'id="customMiniPrimerCard"',
        'id="problemMetaDetails"',
        'id="auditUnitFilter"',
    ):
        assert required_id in html, f"Missing required DOM element: {required_id}"

    # Required universal API endpoints
    for required_api in (
        "/api/units",
        "/api/units/import",
        "/api/problems/intake",
        "/api/problems/ocr-statement",
        "/api/problems/intake/byo-prompt",
        "/api/problems/intake/byo-import",
        "/verify-reference",
    ):
        assert required_api in html, f"Missing required API endpoint reference: {required_api}"

    # Required behaviors: live reference verification, soft warnings, student_view lock
    assert "verifyReferenceProof" in html
    assert "ai_generated_unverified" in html
    assert "URL_PARAMS.get(\"unit\")" in html or "URL_PARAMS.get('unit')" in html
    assert "unit=" in html
    assert 'getElementById("unitSelect").disabled = true' in html
    assert 'getElementById("openIntakeBtn").style.display = "none"' in html
    assert 'getElementById("importUnitLabel").style.display = "none"' in html
    assert 'getElementById("importUnitInput").style.display = "none"' in html
    assert 'teachUnitFilter.value = "current"' in html
    assert "teachUnitFilter.disabled = true" in html
    assert "patchUnitFilter.value = currentUnitId" in html
    assert "patchUnitFilter.disabled = true" in html

    # Dual-schema primer key compatibility
    for key in (
        "rule_of_thumb",
        "statement_latex",
        "when_to_use",
        "core_statement_latex",
        "common_trap",
        "c.trap",
        "d.summary",
        "d.latex",
        "d.example",
    ):
        assert key in html, f"Missing primer schema compatibility key: {key}"

    # Responsive select sizing (no inline fixed max-width overflow on 390px)
    assert ".select-wide" in html
    assert 'id="problemSelect" class="select-wide"' in html
    assert 'id="teachItemSelect" class="select-wide"' in html
    assert 'style="max-width:460px;"' not in html
    assert 'style="max-width:420px;"' not in html

    # Existing security & regression anchors
    assert "function escapeHtml" in html
    assert "renderMath" in html
    assert '${oi === 0 ? "checked" : ""}' not in html
    assert '${oi===0?"checked":""}' not in html
    assert "document.write(" not in html
    assert "eval(" not in html
    assert "resetAndLoadReadinessUI" in html
    assert "showToast" in html
    assert "scratchpad_image_b64" in html
    assert "cot-box" in html
    assert "student_view" in html
    assert "undoCanvas" in html
    assert 'addEventListener("paste"' in html
    assert "draftPreview" in html
    assert "/api/analytics/metrics" in html
    assert "/byo/teaching-prompt" in html


def test_teaching_view_curated_live_refresh_and_variant_critic_warnings(tmp_path: Path):
    custom_dir = tmp_path / "custom_problems"
    custom_dir.mkdir(parents=True)
    custom_problems = [
        {
            "problem_id": "warn_core_01",
            "title": "Warn Core",
            "role": "core",
            "paired_core_id": None,
            "latex_statement": "Prove $n^2$ even implies $n$ even.",
            "answer_type": "proof",
            "valid_strategies": ["contrapositive"],
            "reference_proof": "Stale draft proof.",
            "unit_id": "custom_intake",
            "domain": "Number Theory",
            "source": "custom_intake",
            "reference_status": "ai_generated_unverified",
            "critic_warnings": ["Shared warning", "Core warning"],
        },
        {
            "problem_id": "warn_var_01",
            "title": "Warn Variant",
            "role": "variant",
            "paired_core_id": "warn_core_01",
            "latex_statement": "Prove $n^2$ divisible by 3 implies $n$ divisible by 3.",
            "answer_type": "proof",
            "valid_strategies": ["contrapositive"],
            "reference_proof": "Variant draft proof.",
            "unit_id": "custom_intake",
            "domain": "Number Theory",
            "source": "custom_intake",
            "reference_status": "ai_generated_unverified",
            "critic_warnings": ["Shared warning", "Variant warning"],
        },
    ]
    (custom_dir / "custom_bank.json").write_text(
        json.dumps(custom_problems, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    app = create_app(data_dir=tmp_path, bank_path=BANK_PATH, llm=OfflineMockLLMClient())
    client = TestClient(app)

    client.post(
        "/api/students/dana/traces",
        json={"trace_id": "t_warn", "problem_id": "warn_core_01", "draft_text": "draft"},
    )
    gen = client.post("/api/students/dana/dry-run-generate?unit_id=custom_intake&max_problems=1")
    assert gen.status_code == 200
    item_id = client.get("/api/students/dana/teaching-items?unit_id=custom_intake").json()[0]["item_id"]

    # Before verifying either: merged deduplicated warnings preserve order (core then variant)
    before_tv = client.get(f"/api/students/dana/teaching/{item_id}?mode=treatment")
    assert before_tv.status_code == 200
    assert before_tv.json()["critic_warnings"] == [
        "Shared warning",
        "Core warning",
        "Variant warning",
    ]
    assert before_tv.json()["variant_critic_warnings"] == [
        "Shared warning",
        "Variant warning",
    ]

    # Verify core as 'curated' with updated proof; variant stays unverified with warnings
    curated_proof = "Curated live proof: assume $n = 2k+1$, then $n^2 = 2(2k^2+2k)+1$."
    patch_core = client.patch(
        "/api/problems/warn_core_01/verify-reference",
        json={
            "reference_proof": curated_proof,
            "reference_status": "curated",
        },
    )
    assert patch_core.status_code == 200
    assert patch_core.json()["reference_status"] == "curated"
    assert patch_core.json()["critic_warnings"] == []

    # Tab 3 control view sees live curated formal_proof AND still exposes variant warnings
    ctrl_tv = client.get(f"/api/students/dana/teaching/{item_id}?mode=control")
    assert ctrl_tv.status_code == 200
    ctrl_payload = ctrl_tv.json()
    assert ctrl_payload["reference_status"] == "curated"
    assert ctrl_payload["reference_proof"] == curated_proof
    assert ctrl_payload["formal_proof"] == curated_proof
    assert ctrl_payload["critic_warnings"] == ["Shared warning", "Variant warning"]
    assert ctrl_payload["variant_critic_warnings"] == ["Shared warning", "Variant warning"]

    # Tab 3 treatment view also retains variant warnings
    treat_tv = client.get(f"/api/students/dana/teaching/{item_id}?mode=treatment")
    assert treat_tv.status_code == 200
    assert treat_tv.json()["critic_warnings"] == ["Shared warning", "Variant warning"]
    assert treat_tv.json()["variant_critic_warnings"] == ["Shared warning", "Variant warning"]

    # Marking variant as 'user_provided' clears variant warnings as well
    patch_var = client.patch(
        "/api/problems/warn_var_01/verify-reference",
        json={"reference_status": "user_provided"},
    )
    assert patch_var.status_code == 200
    assert patch_var.json()["critic_warnings"] == []
    final_tv = client.get(f"/api/students/dana/teaching/{item_id}?mode=treatment").json()
    assert final_tv["critic_warnings"] == []
    assert final_tv["variant_critic_warnings"] == []

