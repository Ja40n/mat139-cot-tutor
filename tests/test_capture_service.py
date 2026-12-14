from mat139_tutor.capture_service import (
    distill_student_profile,
    extract_hotspots,
    generate_cued_recall_questions,
    generate_micro_probes,
    transcribe_scratchpad_image,
)
from mat139_tutor.llm_client import parse_json_payload
from mat139_tutor.schemas import ProofProblem, RawTrace, TraceEvent


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, tier: str, system_prompt: str, user_prompt: str) -> dict:
        self.calls.append((tier, user_prompt))
        sp = system_prompt.lower()
        if "student profile" in sp:
            return {
                "dominant_intuitions": ["tries_direct_inequality_first"],
                "common_blindspots": ["forgets_nonnegativity_check", "sign_flip_in_denominator"],
                "preferred_tone": "concise_intuitive",
                "summary": "Prefers bounding expressions directly before checking asymptotic tests.",
            }
        if "cued recall" in sp:
            return {"questions": ["Why did you erase the inequality bound at that step?"]}
        if "micro-probe" in sp:
            return {
                "probes": [
                    {
                        "probe_id": "probe_1",
                        "question": "Which next move feels more natural to you?",
                        "options": ["Limit Comparison with 1/n^2", "Direct inequality bound"],
                    }
                ]
            }
        return {}

    def complete_vision_json(
        self, image_data_url: str, system_prompt: str, user_prompt: str
    ) -> dict:
        self.calls.append(("vision", image_data_url[:24]))
        return {
            "transcription": "Tried (n+1)/(n^3-n) <= (n+1)/n^3 then got stuck",
            "crossed_out_notes": ["(n+1)/(n^3-n) <= 1/n^2"],
            "hesitation_clues": ["erased denominator bound"],
        }


def _sample_problem() -> ProofProblem:
    return ProofProblem(
        problem_id="ser_core_01",
        title="Rational Series",
        role="core",
        latex_statement="\\sum_{n=2}^{\\infty} \\frac{n+1}{n^3-n}",
        answer_type="converges",
        valid_strategies=["limit_comparison", "direct_comparison"],
        reference_proof="Use LCT with 1/n^2.",
        common_misconceptions=["Wrong inequality direction"],
    )


def test_parse_json_payload_handles_markdown_fences():
    parsed = parse_json_payload('```json\n{"ok": true, "count": 2}\n```')
    assert parsed == {"ok": True, "count": 2}


def test_extract_hotspots_prioritizes_long_pauses_and_deletions():
    events = [
        TraceEvent(timestamp_ms=1000, kind="input", payload="Start"),
        TraceEvent(timestamp_ms=5000, kind="pause", payload="4000"),
        TraceEvent(timestamp_ms=16000, kind="pause", payload="11000"),
        TraceEvent(timestamp_ms=19000, kind="delete", payload="(n+1)/(n^3-n) <= 1/n^2"),
        TraceEvent(timestamp_ms=25000, kind="canvas_erase", payload="erased inequality block"),
        TraceEvent(timestamp_ms=35000, kind="pause", payload="9500"),
    ]
    hotspots = extract_hotspots(events, pause_threshold_ms=8000, max_hotspots=3)
    assert len(hotspots) == 3
    assert all(h["kind"] in {"pause", "delete", "canvas_erase"} for h in hotspots)
    # 4000ms pause must be filtered out
    assert all(h.get("duration_ms", 99999) >= 8000 for h in hotspots if h["kind"] == "pause")


def test_empty_draft_and_no_events_falls_back_to_initial_intuition_probes():
    llm = FakeLLM()
    problem = _sample_problem()
    questions = generate_cued_recall_questions(problem, draft="   ", events=[], llm=llm)
    assert 1 <= len(questions) <= 2
    assert any("第一步" in q or "直觉" in q or "first" in q.lower() for q in questions)

    probes = generate_micro_probes(problem, draft="", llm=llm)
    assert len(probes) >= 1
    assert "question" in probes[0] and len(probes[0]["options"]) >= 2


def test_transcribe_scratchpad_image_extracts_text_and_crossed_out():
    llm = FakeLLM()
    result = transcribe_scratchpad_image(
        problem=_sample_problem(),
        image_data_url="data:image/png;base64,iVBORw0KGgo=",
        llm=llm,
    )
    assert "n^3-n" in result["transcription"]
    assert len(result["crossed_out_notes"]) == 1


def test_distill_student_profile_from_small_sample():
    llm = FakeLLM()
    traces = [
        RawTrace(
            trace_id=f"t{i}",
            student_id="alice",
            problem_id="ser_core_01",
            draft_text=f"attempt {i}",
        )
        for i in range(3)
    ]
    profile = distill_student_profile("alice", traces, llm)
    assert profile.student_id == "alice"
    assert profile.sample_count == 3
    assert "tries_direct_inequality_first" in profile.dominant_intuitions
    assert len(profile.common_blindspots) >= 1


def test_short_draft_falls_back_gracefully_when_llm_fails(monkeypatch):
    from mat139_tutor.llm_client import OpenAICompatLLMClient

    class RaisingLLM:
        def complete_json(self, tier, system_prompt, user_prompt):
            raise RuntimeError("API timeout")

        def complete_vision_json(self, image_data_url, system_prompt, user_prompt):
            raise RuntimeError("API timeout")

    prob = _sample_problem()
    qs = generate_cued_recall_questions(prob, draft="不会写", events=[], llm=RaisingLLM())
    assert len(qs) >= 1
    probes = generate_micro_probes(prob, draft="不会写", llm=RaisingLLM())
    assert len(probes) >= 1 and len(probes[0]["options"]) >= 2

    monkeypatch.setenv("LLM_API_KEY", "REPLACE_WITH_YOUR_API_KEY")
    assert OpenAICompatLLMClient.from_env() is None
