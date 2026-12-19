from __future__ import annotations

import json
import re

import pytest

from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.problem_intake import (
    InvalidProblemInputError,
    build_byo_intake_prompt,
    import_byo_intake_json,
    ocr_problem_statement,
    sanitize_balanced_latex,
    synthesize_custom_problem,
)
from mat139_tutor.schemas import META_SKILL_CATEGORIES, ProofProblem


def _count_unescaped_dollars(text: str) -> int:
    count = 0
    backslashes = 0
    for ch in text:
        if ch == "\\":
            backslashes += 1
            continue
        if ch == "$" and backslashes % 2 == 0:
            count += 1
        backslashes = 0
    return count


class _CriticRewriteFakeLLM:
    """Fake LLM that forces one critic issue -> rewrite -> residual warning."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.critic_calls = 0

    def complete_json(self, tier, system_prompt, user_prompt):
        sp = system_prompt.lower()
        if "problem intake" in sp:
            self.calls.append("intake")
            return {
                "title": "Even Square Implies Even",
                "domain": "Number Theory",
                "answer_type": "proof",
                "assumptions": ["$n \\in \\mathbb{Z}$", "$n^2$ is even$"],
                "goal": "$n$ is even",
                "proof_methods": ["contrapositive"],
                "valid_strategies": ["contrapositive", "contradiction"],
                "mandatory_checks": ["Explicitly state the contrapositive before substituting $n = 2k+1$"],
                "common_misconceptions": ["Assuming $n$ is even while proving $n$ is even"],
                "skill_category": "nonexistent_category_should_fallback",
                "patch_family": "contrapositive_parity",
                "prerequisite_cards": [
                    {
                        "card_id": "def_even_odd",
                        "title": "Definition of Even and Odd",
                        "kind": "definition",
                        "statement_latex": "Even: $n = 2k$; Odd: $n = 2k+1$",
                        "when_to_use": "Parity proofs",
                        "mandatory_hypotheses": ["$k \\in \\mathbb{Z}$"],
                        "common_trap": "Forgetting to specify $k$ is an integer",
                    }
                ],
                "ai_reference_proof": "Assume $n$ is odd, so $n=2k+1$. Then $n^2 = 4k^2+4k+1$ is odd$",
                "variant": {
                    "title": "Odd Square Implies Odd",
                    "latex_statement": "Prove that if $n^2$ is odd then $n$ is odd$ for $n \\in \\mathbb{Z}$.",
                    "assumptions": ["$n \\in \\mathbb{Z}$", "$n^2$ is odd"],
                    "goal": "$n$ is odd",
                    "reference_proof": "Contrapositive: if $n=2k$, then $n^2 = 2(2k^2)$ is even$.",
                    "mandatory_checks": ["State contrapositive clearly", "Verify $2k^2 \\in \\mathbb{Z}$"],
                },
            }
        if "adversarial critic" in sp:
            self.calls.append("critic")
            self.critic_calls += 1
            if self.critic_calls == 1:
                return {
                    "has_issues": True,
                    "warnings": ["Missing explicit statement that $2k^2+2k$ is an integer$"],
                }
            return {
                "has_issues": True,
                "warnings": ["Residual: consider explicitly checking $n = 0$ boundary case$"],
            }
        if "rewrite proof" in sp:
            self.calls.append("rewrite")
            return {
                "revised_proof": (
                    "Proof by contrapositive: suppose $n$ is odd, so $n = 2k+1$ for some $k \\in \\mathbb{Z}$. "
                    "Then $n^2 = 2(2k^2+2k)+1$, where $2k^2+2k \\in \\mathbb{Z}$, so $n^2$ is odd$."
                )
            }
        raise AssertionError(f"Unexpected prompt: {system_prompt}")

    def complete_vision_json(self, image_data_url, system_prompt, user_prompt):
        return {
            "latex_statement": "Prove that $x^2 \\ge 0$ for all $x \\in \\mathbb{R}$",
            "extracted_reference_proof": "Case split on sign of $x$. Price note \\$5$",
            "domain_hint": "Real Analysis",
        }


def test_synthesize_custom_problem_offline_produces_paired_core_variant_and_prereq_cards():
    llm = OfflineMockLLMClient()
    core, variant = synthesize_custom_problem(
        "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
        llm,
        domain_hint="Number Theory",
        title_hint="Even Square Parity",
        unit_id="my_custom_unit",
        created_by_student_id="stu_01",
    )

    assert isinstance(core, ProofProblem)
    assert isinstance(variant, ProofProblem)
    assert re.fullmatch(r"custom_[0-9a-f]{8}_core", core.problem_id)
    slug = core.problem_id.split("_")[1]
    assert variant.problem_id == f"custom_{slug}_var"
    assert core.role == "core"
    assert variant.role == "variant"
    assert variant.paired_core_id == core.problem_id
    assert core.source == "custom_intake"
    assert variant.source == "custom_intake"
    assert core.unit_id == "my_custom_unit"
    assert variant.unit_id == "my_custom_unit"
    assert core.created_by_student_id == "stu_01"
    assert core.reference_status == "ai_generated_unverified"
    assert variant.reference_status == "ai_generated_unverified"
    assert core.skill_category in META_SKILL_CATEGORIES
    assert len(core.mandatory_checks) >= 2
    assert len(core.prerequisite_cards) >= 2
    assert _count_unescaped_dollars(core.latex_statement) % 2 == 0
    assert _count_unescaped_dollars(core.reference_proof) % 2 == 0
    assert _count_unescaped_dollars(variant.latex_statement) % 2 == 0
    assert _count_unescaped_dollars(variant.reference_proof) % 2 == 0
    for card in core.prerequisite_cards:
        assert _count_unescaped_dollars(card.statement_latex) % 2 == 0


def test_synthesize_custom_problem_with_user_reference_marks_user_provided():
    class _SpyLLM(OfflineMockLLMClient):
        def __init__(self) -> None:
            self.seen_critic = False

        def complete_json(self, tier, system_prompt, user_prompt):
            if "adversarial critic" in system_prompt.lower():
                self.seen_critic = True
            return super().complete_json(tier, system_prompt, user_prompt)

    llm = _SpyLLM()
    user_ref = "Contrapositive: if $n=2k+1$ with $k \\in \\mathbb{Z}$, then $n^2=4k^2+4k+1$ is odd$."
    core, variant = synthesize_custom_problem(
        "Prove that for every integer $n$, if $n^2$ is even then $n$ is even.",
        llm,
        reference_proof=user_ref,
        domain_hint="Number Theory",
    )

    assert not llm.seen_critic
    assert core.reference_status == "user_provided"
    assert variant.reference_status == "user_provided"
    assert core.critic_warnings == []
    assert variant.critic_warnings == []
    assert _count_unescaped_dollars(core.reference_proof) % 2 == 0
    assert "Contrapositive" in core.reference_proof


def test_adversarial_critic_triggers_rewrite_and_persists_residual_warnings():
    llm = _CriticRewriteFakeLLM()
    core, variant = synthesize_custom_problem(
        "Prove that if $n^2$ is even then $n$ is even$ for integer $n$.",
        llm,
    )

    assert llm.calls == ["intake", "critic", "rewrite", "critic"]
    assert core.reference_status == "ai_generated_unverified"
    assert variant.reference_status == "ai_generated_unverified"
    assert core.skill_category == "general_proof_strategy"
    assert len(core.prerequisite_cards) >= 2
    assert len(core.mandatory_checks) >= 2
    assert len(core.critic_warnings) == 1
    assert "Residual" in core.critic_warnings[0]
    assert variant.critic_warnings == core.critic_warnings
    assert "2(2k^2+2k)+1" in core.reference_proof

    for text in (
        core.latex_statement,
        core.reference_proof,
        variant.latex_statement,
        variant.reference_proof,
        core.critic_warnings[0],
    ):
        assert _count_unescaped_dollars(text) % 2 == 0
    for card in core.prerequisite_cards:
        assert _count_unescaped_dollars(card.statement_latex) % 2 == 0

    # Stray mid-sentence $ must be dropped instead of breaking a later valid $...$ span
    assert r"$n \in \mathbb{Z}$" in variant.latex_statement
    assert "odd for " in variant.latex_statement
    assert "even for integer $n$" in core.latex_statement
    assert "$n^2$" in variant.latex_statement

    # Escaped \$ must be preserved while unpaired trailing $ is removed
    balanced = sanitize_balanced_latex(r"Cost \$5 and prove $n^2$ is even$")
    assert r"\$5" in balanced
    assert "$n^2$" in balanced
    assert _count_unescaped_dollars(balanced) == 2

    # Direct check: stray $ before whitespace preserves later valid math span
    stray_fixed = sanitize_balanced_latex(r"Prove that if $n^2$ is odd then $n$ is odd$ for $n \in \mathbb{Z}$.")
    assert stray_fixed == r"Prove that if $n^2$ is odd then $n$ is odd for $n \in \mathbb{Z}$."


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   \n\t  ",
        "x=1",
        "1234567890",
        "!@#$%^&*()_+",
        "$$$ $$$ $$$",
        "??????",
        "aaaaaa",
    ],
)
def test_intake_rejects_empty_or_non_proof_input(bad_input: str):
    llm = OfflineMockLLMClient()
    with pytest.raises(InvalidProblemInputError):
        synthesize_custom_problem(bad_input, llm)
    with pytest.raises(InvalidProblemInputError):
        build_byo_intake_prompt(bad_input)


def test_byo_intake_prompt_and_import_roundtrip():
    statement = "Prove that the intersection of two subspaces $U$ and $W$ of $V$ is a subspace."
    prompt = build_byo_intake_prompt(statement, domain_hint="Linear Algebra")
    assert "JSON" in prompt
    assert "prerequisite_cards" in prompt
    assert "mandatory_checks" in prompt
    assert "variant" in prompt
    assert "Linear Algebra" in prompt

    raw_json = (
        "以下是生成结果：\n```json\n"
        + json.dumps(
            {
                "title": "Intersection of Subspaces",
                "domain": "Linear Algebra",
                "answer_type": None,
                "assumptions": "$U, W \\le V$",
                "goal": "$U \\cap W \\le V$",
                "proof_methods": ["subspace_test"],
                "valid_strategies": "three_step_subspace_test",
                "mandatory_checks": ["Check $0 \\in U \\cap W$"],
                "common_misconceptions": None,
                "skill_category": "structure_and_definitions",
                "patch_family": "subspace_closure",
                "prerequisite_cards": [
                    {
                        "card_id": "subspace_def",
                        "title": "Subspace Test",
                        "kind": "invalid_kind",
                        "statement_latex": "$0 \\in H$, closed under $+$ and scalar mult$",
                    }
                ],
                "ai_reference_proof": "Verify zero vector and closure under addition/scalar multiplication$",
                "variant": {
                    "title": "Kernel is a Subspace",
                    "latex_statement": "Prove $\\ker(T)$ is a subspace for linear $T: V \\to W$.",
                    "assumptions": ["$T$ is linear"],
                    "goal": "$\\ker(T) \\le V$",
                    "reference_proof": "Check $T(0)=0$, $T(u+v)=0$, $T(cu)=0$.",
                    "mandatory_checks": ["Use linearity of $T$"],
                },
            },
            ensure_ascii=False,
        )
        + "\n```"
    )

    core, variant = import_byo_intake_json(
        raw_json,
        statement,
        unit_id="la_custom",
        created_by_student_id="stu_byo",
    )
    assert re.fullmatch(r"custom_[0-9a-f]{8}_core", core.problem_id)
    assert variant.paired_core_id == core.problem_id
    assert core.reference_status == "ai_generated_unverified"
    assert variant.reference_status == "ai_generated_unverified"
    assert core.domain == "Linear Algebra"
    assert core.skill_category == "structure_and_definitions"
    assert core.answer_type == "proof"
    assert len(core.mandatory_checks) >= 2
    assert len(core.prerequisite_cards) >= 2
    assert core.prerequisite_cards[0].kind == "theorem"
    assert _count_unescaped_dollars(core.reference_proof) % 2 == 0
    assert _count_unescaped_dollars(core.prerequisite_cards[0].statement_latex) % 2 == 0

    core_user, variant_user = import_byo_intake_json(
        raw_json,
        statement,
        reference_proof="My verified proof using $0 \\in U \\cap W$ and closure.",
    )
    assert core_user.reference_status == "user_provided"
    assert variant_user.reference_status == "user_provided"
    assert core_user.reference_proof.startswith("My verified proof")


def test_ocr_problem_statement_extracts_statement_and_optional_solution():
    mock = OfflineMockLLMClient()
    res = ocr_problem_statement("data:image/png;base64,AA==", mock)
    assert res["latex_statement"] == "Prove that for every integer $n$, if $n^2$ is even then $n$ is even."
    assert res["extracted_reference_proof"] == ""
    assert res["domain_hint"] == "Number Theory"

    # Existing scratchpad OCR behavior must stay untouched
    scratch = mock.complete_vision_json(
        "data:image/png;base64,AA==",
        "You are a math scratchpad vision transcriber.",
        "Transcribe draft",
    )
    assert "transcription" in scratch
    assert "crossed_out_notes" in scratch

    # Unbalanced $ in OCR output must be repaired while preserving escaped \$
    fake = _CriticRewriteFakeLLM()
    res2 = ocr_problem_statement("data:image/png;base64,BB==", fake)
    assert res2["domain_hint"] == "Real Analysis"
    assert r"\$5" in res2["extracted_reference_proof"]
    assert _count_unescaped_dollars(res2["extracted_reference_proof"]) % 2 == 0

    class _OddDomainHintOCR:
        def complete_json(self, tier, system_prompt, user_prompt):
            return {}

        def complete_vision_json(self, image_data_url, system_prompt, user_prompt):
            return {
                "latex_statement": "Prove $x = y$",
                "extracted_reference_proof": "",
                "domain_hint": "Real Analysis$",
            }

    res3 = ocr_problem_statement("data:image/png;base64,CC==", _OddDomainHintOCR())
    assert res3["domain_hint"] == "Real Analysis"
    assert _count_unescaped_dollars(res3["domain_hint"]) == 0


def test_offline_mock_handles_non_series_linear_algebra_problem_without_lct_patch():
    llm = OfflineMockLLMClient()
    la_ctx = {
        "domain": "Linear Algebra",
        "title": "Intersection of Two Subspaces",
        "problem": "Prove that $U \\cap W$ is a subspace of $V$.",
        "valid_strategies": ["subspace_three_step_test"],
        "mandatory_checks": ["Show $0 \\in U \\cap W$", "Verify closure under linear combinations"],
        "common_misconceptions": ["Forgetting to show the intersection is nonempty"],
        "skill_category": "structure_and_definitions",
        "reference_proof": "Since $0 \\in U$ and $0 \\in W$, $0 \\in U \\cap W$. Closed under $+, c$.",
        "student_draft": "Both are closed under addition so maybe intersection is subspace.",
    }

    repair = llm.complete_json("strong", "You are a minimal-edit repair specialist.", json.dumps(la_ctx))
    assert "lct" not in repair["repaired_cot"].lower()
    assert "dct" not in repair["repaired_cot"].lower()
    assert "Linear Algebra" in repair["repaired_cot"] or "subspace" in repair["repaired_cot"].lower()

    diff = llm.complete_json("strong", "You build a Thinking Diff and If-Then cognitive patch.", json.dumps(la_ctx))
    patch_id = diff["if_then_patch"]["patch_id"]
    assert patch_id not in ("patch_lct_pivot", "patch_dct_oscillation")
    assert "lct" not in json.dumps(diff, ensure_ascii=False).lower()
    assert "dct" not in json.dumps(diff, ensure_ascii=False).lower()

    cued = llm.complete_json("fast", "You are conducting retrospective cued recall.", json.dumps(la_ctx))
    assert len(cued["questions"]) >= 1
    assert "级数" not in "".join(cued["questions"])

    probes = llm.complete_json("fast", "You are generating diagnostic micro-probe questions.", json.dumps(la_ctx))
    assert len(probes["probes"]) >= 1
    assert "lct" not in json.dumps(probes, ensure_ascii=False).lower()

    cloze_ok = llm.complete_json(
        "fast",
        "You grade a student's cloze fill-in.",
        json.dumps(
            {
                "cloze_prompt": "How to verify subspace?",
                "expected_concept": "subspace closure and zero vector",
                "student_fill": "先验证 0 在交集中，再验证 subspace 线性组合封闭性",
            },
            ensure_ascii=False,
        ),
    )
    assert cloze_ok["is_correct"] is True

    cloze_expected = llm.complete_json(
        "fast",
        "You grade a student's cloze fill-in.",
        json.dumps(
            {
                "cloze_prompt": "Which property?",
                "expected_concept": "eigenvalue orthogonality",
                "student_fill": "Use orthogonality of eigenvectors",
            },
            ensure_ascii=False,
        ),
    )
    assert cloze_expected["is_correct"] is True

    cloze_fail_non_series = llm.complete_json(
        "fast",
        "You grade a student's cloze fill-in.",
        json.dumps(
            {
                "domain": "Linear Algebra",
                "expected_concept": "subspace closure",
                "student_fill": "不清楚",
            },
            ensure_ascii=False,
        ),
    )
    assert cloze_fail_non_series["is_correct"] is False
    assert "关键策略与前提" in cloze_fail_non_series["feedback"]

    cloze_fail_series = llm.complete_json(
        "fast",
        "You grade a student's cloze fill-in.",
        json.dumps(
            {
                "expected_concept": "limit comparison",
                "student_fill": "不清楚",
            },
            ensure_ascii=False,
        ),
    )
    assert cloze_fail_series["is_correct"] is False
    assert "关键判别法与前提" in cloze_fail_series["feedback"]
