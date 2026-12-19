from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from mat139_tutor.analytics import (
    compute_experiment_metrics,
    export_experiment_csv,
    export_experiment_markdown,
)
from mat139_tutor.byo_chat import (
    build_byo_profile_prompt,
    build_byo_teaching_prompt,
    import_byo_teaching_json,
)
from mat139_tutor.capture_service import (
    distill_student_profile,
    generate_cued_recall_questions,
    generate_micro_probes,
    transcribe_scratchpad_image,
)
from mat139_tutor.judge_and_augment import (
    build_sft_dataset,
    evaluate_proof_two_stage,
    generate_minimal_edit_repair,
)
from mat139_tutor.schemas import (
    AlignmentRating,
    AuditDecision,
    IfThenPatch,
    META_SKILL_CATEGORIES,
    ProofProblem,
    RawTrace,
    StudentProfile,
    TeachingItem,
    ThinkingDiffStep,
    TraceEvent,
    VariantSubmission,
)
from mat139_tutor.storage import StudentStorage
from mat139_tutor.teaching_service import (
    build_patchbook,
    build_teaching_item,
    evaluate_cloze_and_hint,
)


class SpyLLM:
    """Records every prompt sent to complete_json and complete_vision_json."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def complete_json(self, tier: str, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append(
            {
                "method": "complete_json",
                "tier": tier,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        sp = system_prompt.lower()
        if "cued recall" in sp:
            return {"questions": ["Why did you check closure first?"]}
        if "micro-probe" in sp:
            return {
                "probes": [
                    {
                        "probe_id": "p1",
                        "question": "Which subspace axiom comes first?",
                        "options": ["Non-empty (contains 0)", "Skip directly to closure"],
                    }
                ]
            }
        if "student profile" in sp:
            return {
                "dominant_intuitions": ["checks_closure_directly"],
                "common_blindspots": ["forgets_zero_vector"],
                "preferred_tone": "concise_step_by_step",
                "summary": "Direct algebraic intuition; sometimes skips non-emptiness.",
            }
        if "fast screen" in sp:
            return {"passed": True, "reason": "Complete proof structure"}
        if "strict step-level" in sp:
            return {
                "is_rigorous": True,
                "first_error_step": None,
                "error_reason": "",
                "style_alignment_score": 0.9,
                "edit_distance_score": 0.2,
            }
        if "minimal-edit repair" in sp:
            return {
                "repaired_cot": "Step 1: Check 0 in W. Step 2: Check closure under linear combinations.",
                "formal_proof": "Since T(0)=0, 0 in ker(T), and closure holds by linearity.",
            }
        if "augment" in sp:
            return {
                "draft_cot": "Checked T(u+v)=T(u)+T(v) but forgot 0 in ker(T).",
                "aligned_correct_cot": "Step 1: Show 0 in ker(T). Step 2: Show linear combination closure.",
            }
        if "thinking diff" in sp:
            return {
                "thinking_diff": [
                    {
                        "step_index": 1,
                        "kind": "keep",
                        "student_segment": "Used linearity T(u+v)=T(u)+T(v)",
                        "master_segment": "Keep linearity check",
                        "rationale": "Valid intuition",
                    },
                    {
                        "step_index": 2,
                        "kind": "minimal_edit",
                        "student_segment": "Skipped non-emptiness",
                        "master_segment": "Show 0_V in ker(T) explicitly",
                        "rationale": "Required subspace criterion",
                    },
                ],
                "if_then_patch": {
                    "patch_id": "patch_subspace_zero",
                    "trigger_when": "When proving a subset is a subspace",
                    "avoid_habit": "Jumping straight to closure",
                    "do_instead": "Verify the zero vector lies in the subset first",
                    "skill_category": "structure_and_definitions",
                },
                "think_column": ["Verify zero vector", "Verify linear combination closure"],
                "formal_column": ["Since T(0_V)=0_W, 0_V in ker(T).", "For u,v in ker(T), T(au+bv)=0."],
                "cloze_prompt": "Which subspace condition must be shown besides closure?",
                "cloze_expected_concept": "Non-emptiness / zero vector in ker(T)",
            }
        if "cloze" in sp:
            return {"is_correct": True, "feedback": "Accurate!"}
        return {}

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        self.calls.append(
            {
                "method": "complete_vision_json",
                "tier": "vision",
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        return {
            "transcription": "T(au+bv) = aT(u)+bT(v) = 0",
            "crossed_out_notes": ["assumed dim ker(T) > 0"],
            "hesitation_clues": ["paused before checking 0"],
        }


def _linalg_core_and_variant() -> tuple[ProofProblem, ProofProblem]:
    core = ProofProblem(
        problem_id="la_core_01",
        title="Kernel Is a Subspace",
        role="core",
        latex_statement=r"Let $T: V \to W$ be a linear map. Prove that $\ker(T)$ is a subspace of $V$.",
        answer_type="proof",
        valid_strategies=["subspace_test", "definition_unfolding"],
        proof_methods=["direct_proof"],
        reference_proof=r"Since $T(0_V) = 0_W$, $0_V \in \ker(T)$. For $u,v \in \ker(T)$ and $a,b \in \mathbb{F}$, $T(au+bv)=aT(u)+bT(v)=0_W$, so $au+bv \in \ker(T)$.",
        common_misconceptions=["Forgetting to verify non-emptiness via the zero vector"],
        patch_family="subspace_zero_check",
        unit_id="linear_algebra_pack",
        domain="Linear Algebra",
        assumptions=[r"$T: V \to W$ is linear", r"$V, W$ are vector spaces over $\mathbb{F}$"],
        goal=r"$\ker(T)$ is a subspace of $V$",
        mandatory_checks=[
            "Verify zero vector belongs to ker(T)",
            "Verify closure under vector addition and scalar multiplication",
        ],
        skill_category="structure_and_definitions",
        reference_status="user_provided",
        source="custom_intake",
    )
    variant = ProofProblem(
        problem_id="la_var_01",
        title="Image Is a Subspace",
        role="variant",
        paired_core_id="la_core_01",
        latex_statement=r"Let $T: V \to W$ be a linear map. Prove that $\operatorname{im}(T)$ is a subspace of $W$.",
        answer_type="proof",
        valid_strategies=["subspace_test"],
        reference_proof=r"Since $T(0_V)=0_W$, $0_W \in \operatorname{im}(T)$. Closure follows from linearity of $T$.",
        unit_id="linear_algebra_pack",
        domain="Linear Algebra",
        mandatory_checks=["Verify zero vector belongs to im(T)"],
        skill_category="structure_and_definitions",
        reference_status="user_provided",
        source="custom_intake",
    )
    return core, variant


def _assert_no_mat139_hardcoding(text: str, label: str) -> None:
    lowered = text.lower()
    assert "mat139" not in lowered, f"Found MAT139 hardcoding in {label}: {text}"
    assert "infinite series" not in lowered, f"Found 'infinite series' hardcoding in {label}: {text}"


def test_prompts_inject_problem_domain_and_mandatory_checks_without_mat139_hardcoding():
    core, variant = _linalg_core_and_variant()
    spy = SpyLLM()
    profile = StudentProfile(
        student_id="lin_student",
        dominant_intuitions=["linearity_first"],
        common_blindspots=["skips_zero_vector"],
    )
    events = [TraceEvent(timestamp_ms=10000, kind="pause", payload="9500")]
    draft = "T(u+v) = T(u) + T(v) = 0 so it is closed"
    master_cot = "Step 1: Show T(0)=0 so 0 in ker(T). Step 2: Check closure under au+bv."

    transcribe_scratchpad_image(core, "data:image/png;base64,AA==", spy)
    generate_cued_recall_questions(core, draft, events, spy)
    generate_micro_probes(core, draft, spy)
    evaluate_proof_two_stage(core, master_cot, draft, spy)
    generate_minimal_edit_repair(core, draft, profile, spy)
    item = build_teaching_item(core, variant, draft, master_cot, profile, spy)
    byo_prompt = build_byo_teaching_prompt(core, variant, draft, profile)

    # Also exercise profile distillation, SFT augmentation, and cloze grading
    trace = RawTrace(trace_id="t_la_1", student_id="lin_student", problem_id=core.problem_id, draft_text=draft)
    distill_student_profile("lin_student", [trace], spy)
    build_sft_dataset(profile, [trace], [core], spy, target_size=2)
    evaluate_cloze_and_hint(item, "zero vector", spy)

    assert len(spy.calls) >= 8
    for idx, call in enumerate(spy.calls):
        combined = f"{call['system_prompt']}\n{call['user_prompt']}"
        _assert_no_mat139_hardcoding(combined, f"call[{idx}] {call['method']}")
        sp_low = call["system_prompt"].lower()
        if "student profile" in sp_low:
            continue
        if "cloze" in sp_low and "thinking diff" not in sp_low:
            assert core.domain in combined
            payload = json.loads(call["user_prompt"])
            assert payload["domain"] == core.domain
            assert payload["cloze_expected_concept"] == item.cloze_expected_concept
            assert payload["student_fill"] == "zero vector"
            continue
        assert core.domain in combined, f"call[{idx}] missing domain: {combined}"
        for check in core.mandatory_checks:
            assert check in combined, f"call[{idx}] missing mandatory_check '{check}': {combined}"
        if call["method"] == "complete_json":
            payload = json.loads(call["user_prompt"])
            for key in (
                "domain",
                "title",
                "valid_strategies",
                "mandatory_checks",
                "common_misconceptions",
                "skill_category",
            ):
                assert key in payload, f"call[{idx}] user_prompt missing key '{key}'"

    # Verify BYO teaching prompt
    _assert_no_mat139_hardcoding(byo_prompt, "build_byo_teaching_prompt")
    assert "级数题" not in byo_prompt
    assert core.domain in byo_prompt
    byo_payload = json.loads(byo_prompt.split("题目与学生上下文：\n", 1)[1])
    assert byo_payload["domain"] == core.domain
    assert byo_payload["skill_category"] == core.skill_category
    assert byo_payload["assumptions"] == core.assumptions
    assert byo_payload["goal"] == core.goal
    assert byo_payload["mandatory_checks"] == core.mandatory_checks

    # Verify metadata populated on TeachingItem and IfThenPatch from build_teaching_item
    assert item.unit_id == core.unit_id
    assert item.domain == core.domain
    assert item.reference_status == core.reference_status
    assert item.if_then_patch.unit_id == core.unit_id
    assert item.if_then_patch.skill_category == "structure_and_definitions"

    # Empty-draft fallbacks should also be generic (no 级数题 / 判别法)
    empty_qs = generate_cued_recall_questions(core, "", [], spy)
    assert all("级数" not in q and "判别法" not in q for q in empty_qs)
    empty_probes = generate_micro_probes(core, "", spy)
    assert all("级数" not in p["question"] and "判别法" not in p["question"] for p in empty_probes)


def test_build_patchbook_filters_by_unit_and_meta_skill_category():
    legacy_item = TeachingItem(
        item_id="item_ser_legacy",
        problem_id="ser_core_01",
        variant_problem_id="ser_var_01",
        student_draft="d",
        master_cot="m",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(
            patch_id="patch_legacy",
            trigger_when="legacy trigger",
            avoid_habit="legacy habit",
            do_instead="legacy fix",
            skill_category="",
            unit_id="",
        ),
        formal_proof="f",
        cloze_prompt="c",
        cloze_expected_concept="LCT",
        unit_id="",
    )
    la_item = TeachingItem(
        item_id="item_la_01",
        problem_id="la_core_01",
        variant_problem_id="la_var_01",
        student_draft="d",
        master_cot="m",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(
            patch_id="patch_shared_check",
            trigger_when="check hypotheses",
            avoid_habit="skip checks",
            do_instead="verify definitions",
            skill_category="structure_and_definitions",
            unit_id="universal_showcase",
        ),
        formal_proof="f",
        cloze_prompt="c",
        cloze_expected_concept="zero vector",
        unit_id="universal_showcase",
        domain="Linear Algebra",
    )
    ra_item = TeachingItem(
        item_id="item_ra_01",
        problem_id="ra_core_01",
        variant_problem_id="ra_var_01",
        student_draft="d",
        master_cot="m",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(
            patch_id="patch_shared_check",
            trigger_when="check hypotheses",
            avoid_habit="skip checks",
            do_instead="verify definitions",
            skill_category="structure_and_definitions",
            unit_id="real_analysis_unit",
        ),
        formal_proof="f",
        cloze_prompt="c",
        cloze_expected_concept="continuity",
        unit_id="real_analysis_unit",
        domain="Real Analysis",
    )
    custom_skill_item = TeachingItem(
        item_id="item_nt_01",
        problem_id="nt_core_01",
        variant_problem_id="nt_var_01",
        student_draft="d",
        master_cot="m",
        thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
        if_then_patch=IfThenPatch(
            patch_id="patch_custom_skill",
            trigger_when="parity",
            avoid_habit="converse",
            do_instead="contrapositive",
            skill_category="custom_parity_skill",
            unit_id="universal_showcase",
        ),
        formal_proof="f",
        cloze_prompt="c",
        cloze_expected_concept="contrapositive",
        unit_id="universal_showcase",
        domain="Number Theory",
    )

    items = [legacy_item, la_item, ra_item, custom_skill_item]

    all_book = build_patchbook(items, unit_id="all", skill_category="all")
    assert len(all_book) == 3
    by_id = {entry["patch_id"]: entry for entry in all_book}

    assert by_id["patch_shared_check"]["count"] == 2
    assert by_id["patch_shared_check"]["unit_ids"] == ["universal_showcase", "real_analysis_unit"]
    assert by_id["patch_shared_check"]["skill_category"] == "structure_and_definitions"
    assert by_id["patch_shared_check"]["skill_label"] == META_SKILL_CATEGORIES["structure_and_definitions"]

    assert by_id["patch_legacy"]["unit_ids"] == ["mat139_series"]
    assert by_id["patch_legacy"]["skill_category"] == "general_proof_strategy"
    assert by_id["patch_legacy"]["skill_label"] == META_SKILL_CATEGORIES["general_proof_strategy"]

    assert by_id["patch_custom_skill"]["skill_label"] == "custom_parity_skill"

    # Filter by legacy unit
    legacy_only = build_patchbook(items, unit_id="mat139_series")
    assert [e["patch_id"] for e in legacy_only] == ["patch_legacy"]

    # Filter by unit + skill category
    filtered = build_patchbook(
        items,
        unit_id="universal_showcase",
        skill_category="structure_and_definitions",
    )
    assert len(filtered) == 1
    assert filtered[0]["patch_id"] == "patch_shared_check"
    assert filtered[0]["count"] == 1
    assert filtered[0]["unit_ids"] == ["universal_showcase"]


def test_analytics_filters_by_unit_and_appends_universal_csv_columns(tmp_path: Path):
    store = StudentStorage(tmp_path)

    # Legacy MAT139 problem + data
    store.save_trace(
        "alice",
        RawTrace(trace_id="t_ser", student_id="alice", problem_id="ser_core_01", draft_text="lct"),
    )
    store.upsert_teaching_item(
        "alice",
        TeachingItem(
            item_id="item_ser_core_01",
            problem_id="ser_core_01",
            variant_problem_id="ser_var_01",
            student_draft="d",
            master_cot="m",
            thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
            if_then_patch=IfThenPatch(patch_id="p_ser", trigger_when="t", avoid_habit="a", do_instead="d"),
            formal_proof="f",
            cloze_prompt="c",
            cloze_expected_concept="LCT",
        ),
    )
    store.upsert_teaching_item(
        "alice",
        TeachingItem(
            item_id="item_la_core_01",
            problem_id="la_core_01",
            variant_problem_id="la_var_01",
            student_draft="d",
            master_cot="m",
            thinking_diff=[ThinkingDiffStep(step_index=1, kind="minimal_edit", student_segment="s", master_segment="m")],
            if_then_patch=IfThenPatch(
                patch_id="p_la",
                trigger_when="t",
                avoid_habit="a",
                do_instead="d",
                skill_category="=structure_and_definitions",
                unit_id="+linalg_unit",
            ),
            formal_proof="f",
            cloze_prompt="c",
            cloze_expected_concept="zero vector",
            unit_id="+linalg_unit",
            domain="@Linear Algebra",
        ),
    )
    store.save_trace(
        "alice",
        RawTrace(trace_id="t_la", student_id="alice", problem_id="la_core_01", draft_text="ker"),
    )
    store.save_audit_decision(
        "alice",
        "item_ser_core_01",
        AuditDecision(item_id="item_ser_core_01", status="rejected_fallacy", reviewer_note="bad"),
    )
    store.save_audit_decision(
        "alice",
        "item_la_core_01",
        AuditDecision(item_id="item_la_core_01", status="approved", reviewer_note="ok"),
    )
    store.save_variant_submission(
        "alice",
        VariantSubmission(
            submission_id="sub_ser",
            student_id="alice",
            item_id="item_ser_core_01",
            variant_problem_id="ser_var_01",
            mode="control",
            student_proof="bad",
            is_rigorous=False,
        ),
    )
    store.save_variant_submission(
        "alice",
        VariantSubmission(
            submission_id="sub_la",
            student_id="alice",
            item_id="item_la_core_01",
            variant_problem_id="la_var_01",
            mode="treatment",
            student_proof="good",
            is_rigorous=True,
            time_spent_sec=90,
        ),
    )
    store.save_alignment_rating(
        "alice",
        AlignmentRating(
            student_id="alice",
            item_id="item_ser_core_01",
            mode="control",
            feels_like_my_thinking=1,
            clarity_score=2,
        ),
    )
    store.save_alignment_rating(
        "alice",
        AlignmentRating(
            student_id="alice",
            item_id="item_la_core_01",
            mode="treatment",
            feels_like_my_thinking=5,
            clarity_score=5,
        ),
    )

    problem_unit_map = {"ser_core_01": "mat139_series", "la_core_01": "+linalg_unit"}
    ser_meta = ProofProblem(
        problem_id="ser_core_01",
        title="Series",
        role="core",
        latex_statement="sum",
        valid_strategies=["lct"],
        reference_proof="ref",
        unit_id="mat139_series",
        domain="Calculus / Infinite Series",
        skill_category="inequality_and_bounds",
    )

    # Unfiltered aggregates everything
    m_all = compute_experiment_metrics(store)
    assert m_all["total_traces"] == 2
    assert m_all["total_teaching_items"] == 2
    assert m_all["audit"]["total_reviewed"] == 2

    # Filtered to +linalg_unit
    m_la = compute_experiment_metrics(store, unit_id="+linalg_unit", problem_unit_map=problem_unit_map)
    assert m_la["total_traces"] == 1
    assert m_la["total_teaching_items"] == 1
    assert m_la["audit"]["total_reviewed"] == 1
    assert m_la["audit"]["approved_count"] == 1
    assert m_la["audit"]["rejected_fallacy_count"] == 0
    assert m_la["alignment"]["treatment_mean_feels_like_my_thinking"] == 5.0
    assert m_la["alignment"]["control_mean_feels_like_my_thinking"] is None
    assert m_la["transfer"]["treatment"]["pass_rate"] == 1.0
    assert m_la["transfer"]["control"]["unique_item_count"] == 0

    # Filtered to legacy mat139_series
    m_ser = compute_experiment_metrics(store, unit_id="mat139_series", problem_unit_map=problem_unit_map)
    assert m_ser["total_traces"] == 1
    assert m_ser["total_teaching_items"] == 1
    assert m_ser["audit"]["rejected_fallacy_count"] == 1
    assert m_ser["transfer"]["control"]["pass_rate"] == 0.0

    # CSV: exact 15 original cols + 3 appended universal cols, formula-sanitized
    csv_all = export_experiment_csv(store, problem_meta_map={"ser_core_01": ser_meta})
    rows = list(csv.reader(io.StringIO(csv_all)))
    expected_header = [
        "student_id",
        "item_id",
        "variant_problem_id",
        "mode",
        "attempt_index",
        "is_rigorous",
        "first_error_step",
        "used_patch_hint",
        "time_spent_sec",
        "feels_like_my_thinking",
        "clarity_score",
        "comment",
        "readiness_score",
        "audit_status",
        "submitted_at",
        "unit_id",
        "domain",
        "skill_category",
    ]
    assert rows[0] == expected_header
    assert len(rows) == 3

    by_item = {row[1]: row for row in rows[1:]}
    assert by_item["item_ser_core_01"][15:] == [
        "mat139_series",
        "Calculus / Infinite Series",
        "inequality_and_bounds",
    ]
    assert by_item["item_la_core_01"][15:] == [
        "'+linalg_unit",
        "'@Linear Algebra",
        "'=structure_and_definitions",
    ]

    csv_la = export_experiment_csv(store, unit_id="+linalg_unit", problem_meta_map={"ser_core_01": ser_meta})
    rows_la = list(csv.reader(io.StringIO(csv_la)))
    assert len(rows_la) == 2
    assert rows_la[1][1] == "item_la_core_01"

    # Markdown report title generalized and unit scope annotated
    md = export_experiment_markdown(store, unit_id="+linalg_unit", problem_unit_map=problem_unit_map)
    assert md.startswith("# 通用数学证明思维蒸馏受控实验报告")
    assert "+linalg_unit" in md
    assert "MAT139" not in md
    assert "- 原始采集轨迹数：**1**" in md


def test_byo_profile_and_teaching_import_populate_universal_metadata():
    core, variant = _linalg_core_and_variant()
    trace = RawTrace(trace_id="t1", student_id="alice", problem_id=core.problem_id, draft_text="linearity")

    prof_prompt = build_byo_profile_prompt(
        "alice",
        [trace],
        domains=["Linear Algebra", "Number Theory"],
    )
    _assert_no_mat139_hardcoding(prof_prompt, "build_byo_profile_prompt")
    assert "级数" not in prof_prompt
    assert "Linear Algebra" in prof_prompt and "Number Theory" in prof_prompt

    # Valid override skill_category in pasted JSON
    pasted_override = json.dumps(
        {
            "master_cot": "Step 1: Verify zero vector. Step 2: Check closure.",
            "thinking_diff": [
                {
                    "step_index": 1,
                    "kind": "minimal_edit",
                    "student_segment": "skipped 0",
                    "master_segment": "show T(0)=0",
                    "rationale": "non-empty requirement",
                }
            ],
            "if_then_patch": {
                "patch_id": "patch_la_byo",
                "trigger_when": "Subspace proof",
                "avoid_habit": "Skipping 0",
                "do_instead": "Check 0 first",
                "skill_category": "hypothesis_verification",
            },
            "think_column": ["Check 0"],
            "formal_column": ["T(0_V)=0_W"],
            "cloze_prompt": "What must be checked first?",
            "cloze_expected_concept": "zero vector",
        },
        ensure_ascii=False,
    )
    item = import_byo_teaching_json(pasted_override, core, variant, "linearity")
    assert item.unit_id == core.unit_id
    assert item.domain == core.domain
    assert item.reference_status == core.reference_status
    assert item.if_then_patch.unit_id == core.unit_id
    assert item.if_then_patch.skill_category == "hypothesis_verification"

    # Invalid/missing skill_category and missing patch fall back cleanly without 级数 wording
    pasted_fallback = json.dumps(
        {
            "master_cot": "Step 1: Check 0.",
            "if_then_patch": {"skill_category": "not_a_real_category"},
        }
    )
    item_fb = import_byo_teaching_json(pasted_fallback, core, variant, "linearity")
    assert item_fb.if_then_patch.skill_category == "structure_and_definitions"
    assert item_fb.if_then_patch.unit_id == core.unit_id
    assert "级数" not in item_fb.if_then_patch.trigger_when
    assert "级数" not in item_fb.if_then_patch.avoid_habit
    assert "级数" not in item_fb.if_then_patch.do_instead
