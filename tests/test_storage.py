import json
import zipfile
from pathlib import Path

import pytest

from mat139_tutor.schemas import (
    AuditDecision,
    IfThenPatch,
    RawTrace,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
    TraceEvent,
)
from mat139_tutor.storage import BundleValidationError, StudentStorage


def _make_sample_item(item_id: str = "item_1") -> TeachingItem:
    return TeachingItem(
        item_id=item_id,
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="Tried direct bound",
        master_cot="Step 1: check positivity. Step 2: LCT with 1/n^2.",
        thinking_diff=[
            ThinkingDiffStep(
                step_index=1,
                kind="minimal_edit",
                student_segment="Direct bound fails",
                master_segment="Switch to Limit Comparison with 1/n^2",
                rationale="Eliminates denominator subtraction sign flip",
            )
        ],
        if_then_patch=IfThenPatch(
            patch_id="patch_01",
            trigger_when="Rational series with minus sign in denominator",
            avoid_habit="Forcing <= direct inequality",
            do_instead="Use Limit Comparison with dominant power",
        ),
        think_column=["Notice denominator minus sign"],
        formal_column=["Apply LCT with b_n = 1/n^2"],
        formal_proof="By LCT with 1/n^2, series converges.",
        cloze_prompt="Fill in the comparison test",
        cloze_expected_concept="Limit Comparison with 1/n^2",
    )


def _write_teaching_zip(zip_path: Path, student_id: str, items: list[TeachingItem]) -> None:
    manifest = TeachingBundleManifest(student_id=student_id, item_count=len(items), base_model_id="Qwen3-4B")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest.model_dump_json(indent=2))
        zf.writestr(
            "teaching_items.json",
            json.dumps([item.model_dump() for item in items], ensure_ascii=False, indent=2),
        )


def test_student_isolation_and_bundle_roundtrip(tmp_path: Path):
    store = StudentStorage(tmp_path)
    trace_a = RawTrace(
        trace_id="t_a1",
        student_id="alice",
        problem_id="ser_core_01",
        draft_text="Alice draft",
        events=[TraceEvent(timestamp_ms=1000, kind="input", payload="Alice draft")],
    )
    trace_b = RawTrace(
        trace_id="t_b1",
        student_id="bob",
        problem_id="ser_core_02",
        draft_text="Bob draft",
    )
    store.save_trace("alice", trace_a)
    store.save_trace("bob", trace_b)

    assert [t.trace_id for t in store.list_traces("alice")] == ["t_a1"]
    assert [t.trace_id for t in store.list_traces("bob")] == ["t_b1"]

    profile = StudentProfile(student_id="alice", dominant_intuitions=["direct_comparison"], sample_count=1)
    store.save_profile("alice", profile)
    assert store.load_profile("alice") is not None
    assert store.load_profile("bob") is None

    out_zip = tmp_path / "alice_student_bundle.zip"
    store.export_student_bundle("alice", out_zip)
    assert out_zip.exists()
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert {"manifest.json", "traces.json", "student_profile.json"}.issubset(names)
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["student_id"] == "alice"
        assert manifest["trace_count"] == 1


def test_import_teaching_bundle_and_audit_decisions(tmp_path: Path):
    store = StudentStorage(tmp_path)
    bundle_zip = tmp_path / "alice_teaching.zip"
    _write_teaching_zip(bundle_zip, "alice", [_make_sample_item("item_1")])

    imported = store.import_teaching_bundle("alice", bundle_zip)
    assert len(imported) == 1
    assert store.list_teaching_items("alice")[0].item_id == "item_1"

    decision = AuditDecision(item_id="item_1", status="approved", reviewer_note="checked no fallacy")
    store.save_audit_decision("alice", "item_1", decision)
    decisions = store.get_audit_decisions("alice")
    assert decisions["item_1"].status == "approved"


def test_import_teaching_bundle_rejects_corrupt_or_cross_student_zip(tmp_path: Path):
    store = StudentStorage(tmp_path)
    valid_zip = tmp_path / "alice_valid.zip"
    _write_teaching_zip(valid_zip, "alice", [_make_sample_item("existing_item")])
    store.import_teaching_bundle("alice", valid_zip)

    corrupt_zip = tmp_path / "corrupt.zip"
    corrupt_zip.write_bytes(b"not-a-valid-zip-file")
    with pytest.raises(BundleValidationError):
        store.import_teaching_bundle("alice", corrupt_zip)

    bob_zip = tmp_path / "bob_bundle.zip"
    _write_teaching_zip(bob_zip, "bob", [_make_sample_item("bob_item")])
    with pytest.raises(BundleValidationError):
        store.import_teaching_bundle("alice", bob_zip)

    # Existing valid data for alice must remain completely untouched
    items = store.list_teaching_items("alice")
    assert [i.item_id for i in items] == ["existing_item"]


def test_student_id_path_traversal_rejected(tmp_path: Path):
    store = StudentStorage(tmp_path)
    with pytest.raises(ValueError):
        store.list_traces("../escape")
