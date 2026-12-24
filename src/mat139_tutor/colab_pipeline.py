from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from mat139_tutor.judge_and_augment import (
    build_sft_dataset,
    evaluate_proof_two_stage,
    generate_minimal_edit_repair,
)
from mat139_tutor.llm_client import LLMClient
from mat139_tutor.schemas import (
    IfThenPatch,
    JudgeResult,
    PreferencePair,
    ProofProblem,
    RawTrace,
    StudentBundleManifest,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    ThinkingDiffStep,
)


def format_proof_prompt(latex_statement: str, domain: str | None = None) -> str:
    """Canonical prompt template shared across SFT, sampling, KL NLL, DPO, and inference."""
    domain_label = (domain or "").strip()
    prefix = f"[{domain_label}] " if domain_label else ""
    return f"### Problem\n{prefix}Prove rigorously: {latex_statement}\n### Thinking\n"


def _extract_trace_draft(trace: RawTrace | None) -> str:
    if trace is None:
        return ""
    return "\n".join(
        part for part in [trace.draft_text.strip(), (trace.ocr_transcription or "").strip()] if part
    )


@dataclass
class ColabTrainConfig:
    gpu_tier: Literal["T4_16G", "L4_24G"] = "L4_24G"
    base_model_id: str = "Qwen/Qwen2.5-Math-7B-Instruct"
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    beta_schedule: list[float] = field(default_factory=lambda: [0.3, 0.15, 0.08])
    samples_per_problem: int = 4
    dpo_rounds: int = 2
    sft_target_size: int = 80
    min_correct_ratio: float = 0.5
    min_win_rate: float = 0.25

    @classmethod
    def for_gpu_tier(cls, gpu_tier: Literal["T4_16G", "L4_24G"]) -> ColabTrainConfig:
        if gpu_tier == "T4_16G":
            return cls(
                gpu_tier="T4_16G",
                base_model_id="Qwen/Qwen3-4B",
                load_in_4bit=True,
                lora_r=16,
                lora_alpha=32,
            )
        return cls(
            gpu_tier="L4_24G",
            base_model_id="Qwen/Qwen2.5-Math-7B-Instruct",
            load_in_4bit=True,
            lora_r=16,
            lora_alpha=32,
        )


def next_beta(
    current_beta: float,
    win_rate: float,
    schedule: list[float],
    min_win_rate: float = 0.25,
) -> float:
    """Relax KL penalty beta one notch down the schedule if win_rate falls below threshold."""
    if not schedule:
        return current_beta
    if win_rate >= min_win_rate:
        return current_beta
    ordered = sorted(set(schedule), reverse=True)
    for idx, val in enumerate(ordered):
        if abs(val - current_beta) < 1e-9:
            return ordered[min(idx + 1, len(ordered) - 1)]
    smaller = [v for v in ordered if v < current_beta]
    return smaller[0] if smaller else ordered[-1]


def select_preference_pairs(
    problem: ProofProblem,
    candidates: list[str],
    judge_results: list[JudgeResult],
    kl_scores: list[float],
    fallback_repair: PreferencePair | None,
) -> list[PreferencePair]:
    """Select minimal-KL rigorous chosen vs flawed/high-KL rejected pairs, with cold-start fallback."""
    if not (len(candidates) == len(judge_results) == len(kl_scores)):
        raise ValueError("candidates, judge_results, and kl_scores must have equal length")

    rigorous: list[tuple[float, str]] = []
    flawed: list[tuple[float, str]] = []
    for cand, judge, kl in zip(candidates, judge_results, kl_scores):
        if judge.is_rigorous:
            rigorous.append((kl, cand))
        else:
            flawed.append((kl, cand))

    if not rigorous:
        return [fallback_repair] if fallback_repair is not None else []

    rigorous.sort(key=lambda item: item[0])
    best_kl, best_cot = rigorous[0]
    prompt = format_proof_prompt(problem.latex_statement, problem.domain)

    pairs: list[PreferencePair] = []
    if flawed:
        # Prefer rejecting the lowest-KL plausible fallacy first (hardest negative)
        flawed.sort(key=lambda item: item[0])
        pairs.append(
            PreferencePair(
                problem_id=problem.problem_id,
                prompt=prompt,
                chosen=best_cot,
                rejected=flawed[0][1],
                source="dpo_sampling",
                kl_score=best_kl,
            )
        )
    elif len(rigorous) >= 2:
        # All rigorous -> prefer lowest-KL student-aligned path over highest-KL distinct path
        distinct_worse = [cand for _kl, cand in reversed(rigorous[1:]) if cand.strip() != best_cot.strip()]
        if distinct_worse:
            pairs.append(
                PreferencePair(
                    problem_id=problem.problem_id,
                    prompt=prompt,
                    chosen=best_cot,
                    rejected=distinct_worse[0],
                    source="dpo_sampling",
                    kl_score=best_kl,
                )
            )
    return pairs


def load_student_bundle(student_bundle_zip: Path) -> tuple[StudentBundleManifest, list[RawTrace], StudentProfile]:
    with zipfile.ZipFile(student_bundle_zip, "r") as zf:
        manifest = StudentBundleManifest.model_validate_json(zf.read("manifest.json").decode("utf-8"))
        traces = [
            RawTrace.model_validate(item)
            for item in json.loads(zf.read("traces.json").decode("utf-8"))
        ]
        profile = StudentProfile.model_validate_json(zf.read("student_profile.json").decode("utf-8"))
    return manifest, traces, profile


def load_problems_snapshot_from_bundle(student_bundle_zip: Path) -> list[ProofProblem] | None:
    """Load embedded problems_snapshot.json from a student bundle ZIP, or return None if absent/empty."""
    with zipfile.ZipFile(student_bundle_zip, "r") as zf:
        if "problems_snapshot.json" not in zf.namelist():
            return None
        raw = json.loads(zf.read("problems_snapshot.json").decode("utf-8"))
    if not isinstance(raw, list):
        raise ValueError("problems_snapshot.json must contain a JSON list")
    if not raw:
        return None
    return [ProofProblem.model_validate(item) for item in raw]


def package_teaching_bundle(
    student_id: str,
    items: list[TeachingItem],
    out_teaching_zip: Path,
    base_model_id: str,
    final_beta: float,
) -> Path:
    manifest = TeachingBundleManifest(
        student_id=student_id,
        item_count=len(items),
        base_model_id=base_model_id,
        final_beta=final_beta,
    )
    out_path = Path(out_teaching_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest.model_dump_json(indent=2))
        zf.writestr(
            "teaching_items.json",
            json.dumps([item.model_dump() for item in items], ensure_ascii=False, indent=2),
        )
    return out_path


def _default_teaching_item(
    problem: ProofProblem,
    variant: ProofProblem,
    student_draft: str,
    master_cot: str,
    kl_score: float,
) -> TeachingItem:
    methods = problem.proof_methods or problem.valid_strategies
    methods_text = ", ".join(methods)
    checks_text = (
        "; ".join(problem.mandatory_checks)
        if problem.mandatory_checks
        else "all required definitions, hypotheses, and boundary cases"
    )
    domain_label = problem.domain.strip() or "General Mathematics"
    return TeachingItem(
        item_id=f"item_{problem.problem_id}",
        problem_id=problem.problem_id,
        variant_problem_id=variant.problem_id,
        student_draft=student_draft,
        master_cot=master_cot,
        thinking_diff=[
            ThinkingDiffStep(
                step_index=1,
                kind="keep",
                student_segment=student_draft or "Initial observation",
                master_segment=f"Keep your opening observation on the {domain_label} problem structure.",
                rationale="Valid intuition anchor.",
            ),
            ThinkingDiffStep(
                step_index=2,
                kind="minimal_edit",
                student_segment="Stuck point in draft",
                master_segment=master_cot,
                rationale=f"Minimal pivot to complete a rigorous {domain_label} proof.",
            ),
        ],
        if_then_patch=IfThenPatch(
            patch_id=f"patch_{problem.patch_family or problem.problem_id}",
            trigger_when=f"When solving {domain_label} problems like {problem.title}",
            avoid_habit="Skipping definitions, logical transitions, or mandatory hypotheses",
            do_instead=f"Pivot using {methods_text} and verify: {checks_text}",
            skill_category=problem.skill_category.strip() or "general_proof_strategy",
            unit_id=problem.unit_id,
        ),
        think_column=[line for line in master_cot.splitlines() if line.strip()],
        formal_column=[problem.reference_proof],
        formal_proof=problem.reference_proof,
        cloze_prompt=f"Fill in the key pivot step for {problem.title}.",
        cloze_expected_concept=methods_text,
        kl_score=kl_score,
        unit_id=problem.unit_id,
        domain=problem.domain,
        reference_status=problem.reference_status,
    )


def run_colab_pipeline_dry_run(
    student_bundle_zip: Path,
    bank_path: Path | None,
    out_teaching_zip: Path,
    llm: LLMClient,
    config: ColabTrainConfig | None = None,
    max_problems: int = 4,
    teaching_item_builder: Callable[..., TeachingItem] | None = None,
    *,
    lang: str = "zh",
) -> Path:
    """CPU-safe end-to-end simulation of the Colab SFT -> DPO -> batch teaching bundle pipeline."""
    cfg = config or ColabTrainConfig.for_gpu_tier("T4_16G")
    manifest, traces, profile = load_student_bundle(student_bundle_zip)
    snapshot_bank = load_problems_snapshot_from_bundle(student_bundle_zip)
    if snapshot_bank is not None:
        bank = snapshot_bank
    elif bank_path is not None:
        bank = [
            ProofProblem.model_validate(item)
            for item in json.loads(Path(bank_path).read_text(encoding="utf-8"))
        ]
    else:
        raise ValueError(
            "No problems_snapshot.json found in student_bundle_zip and bank_path is None."
        )
    all_cores = [p for p in bank if p.role == "core"]
    attempted_ids = {t.problem_id for t in traces}
    prioritized_cores = [p for p in all_cores if p.problem_id in attempted_ids] + [
        p for p in all_cores if p.problem_id not in attempted_ids
    ]
    cores = prioritized_cores[:max_problems]
    variant_by_core = {p.paired_core_id: p for p in bank if p.role == "variant" and p.paired_core_id}
    trace_by_problem = {t.problem_id: t for t in traces}

    # Stage 1: Build anti-degradation SFT dataset
    _sft_rows = build_sft_dataset(
        profile=profile,
        traces=traces,
        bank=cores,
        llm=llm,
        target_size=min(cfg.sft_target_size, max(8, len(cores) * 4)),
        min_correct_ratio=cfg.min_correct_ratio,
        lang=lang,
    )

    # Stage 2: Simulated staggered sampling + two-stage judge + cold-start fallback + beta schedule
    beta = cfg.beta_schedule[0]
    teaching_items: list[TeachingItem] = []
    wins = 0
    for core in cores:
        trace = trace_by_problem.get(core.problem_id)
        draft = _extract_trace_draft(trace) or "Attempted initial proof step and paused."
        repair = generate_minimal_edit_repair(core, draft, profile, llm, lang=lang)
        repair.prompt = format_proof_prompt(core.latex_statement, core.domain)
        candidates = [repair.chosen, draft]
        judges = [evaluate_proof_two_stage(core, cand, draft, llm) for cand in candidates]
        kl_scores = [0.25, 0.05]
        pairs = select_preference_pairs(core, candidates, judges, kl_scores, fallback_repair=repair)
        chosen_cot = pairs[0].chosen if pairs else repair.chosen
        chosen_kl = pairs[0].kl_score if pairs and pairs[0].kl_score is not None else 0.25
        if any(j.is_rigorous for j in judges):
            wins += 1

        variant = variant_by_core.get(core.problem_id, core)
        if teaching_item_builder is not None:
            try:
                item = teaching_item_builder(core, variant, draft, chosen_cot, profile, llm, lang=lang)
            except TypeError:
                item = teaching_item_builder(core, variant, draft, chosen_cot, profile, llm)
            item.kl_score = chosen_kl
        else:
            item = _default_teaching_item(core, variant, draft, chosen_cot, chosen_kl)
        teaching_items.append(item)

    win_rate = wins / max(1, len(cores))
    final_beta = next_beta(beta, win_rate, cfg.beta_schedule, cfg.min_win_rate)

    return package_teaching_bundle(
        student_id=manifest.student_id,
        items=teaching_items,
        out_teaching_zip=out_teaching_zip,
        base_model_id=cfg.base_model_id,
        final_beta=final_beta,
    )
