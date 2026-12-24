from __future__ import annotations

import csv
import io
from collections import defaultdict
from statistics import mean

from mat139_tutor.i18n import normalize_lang
from mat139_tutor.schemas import ProofProblem, TeachingItem
from mat139_tutor.storage import StudentStorage

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_LEGACY_UNIT_ID = "mat139_series"


def _normalize_unit_filter(unit_id: str | None) -> str | None:
    if isinstance(unit_id, str):
        cleaned = unit_id.strip()
        if cleaned and cleaned != "all":
            return cleaned
    return None


def _resolve_item_unit(
    item: TeachingItem | None,
    item_id: str,
    problem_unit_map: dict[str, str] | None,
    variant_problem_id: str = "",
) -> str:
    pmap = problem_unit_map or {}
    if item is not None:
        if item.unit_id.strip():
            return item.unit_id.strip()
        if item.if_then_patch.unit_id.strip():
            return item.if_then_patch.unit_id.strip()
        mapped = pmap.get(item.problem_id, "").strip()
        if mapped:
            return mapped
    if variant_problem_id and pmap.get(variant_problem_id, "").strip():
        return pmap[variant_problem_id].strip()
    if item_id.startswith("item_") and pmap.get(item_id[5:], "").strip():
        return pmap[item_id[5:]].strip()
    return _LEGACY_UNIT_ID


def _resolve_row_meta(
    item: TeachingItem | None,
    item_id: str,
    variant_problem_id: str,
    problem_meta_map: dict[str, ProofProblem] | None,
) -> tuple[str, str, str]:
    meta_map = problem_meta_map or {}
    prob_meta = (
        meta_map.get(variant_problem_id)
        or (meta_map.get(item.problem_id) if item is not None else None)
        or (meta_map.get(item_id[5:]) if item_id.startswith("item_") else None)
    )
    row_unit = (
        (item.unit_id.strip() if item is not None and item.unit_id.strip() else "")
        or (
            item.if_then_patch.unit_id.strip()
            if item is not None and item.if_then_patch.unit_id.strip()
            else ""
        )
        or (prob_meta.unit_id.strip() if prob_meta is not None and prob_meta.unit_id.strip() else "")
        or _LEGACY_UNIT_ID
    )
    row_domain = (
        (item.domain.strip() if item is not None and item.domain.strip() else "")
        or (prob_meta.domain.strip() if prob_meta is not None and prob_meta.domain.strip() else "")
    )
    item_skill = (
        item.if_then_patch.skill_category.strip()
        if item is not None and item.if_then_patch.skill_category.strip()
        else ""
    )
    meta_skill = (
        prob_meta.skill_category.strip()
        if prob_meta is not None and prob_meta.skill_category.strip()
        else ""
    )
    if item_skill and item_skill != "general_proof_strategy":
        row_skill = item_skill
    elif meta_skill:
        row_skill = meta_skill
    else:
        row_skill = item_skill or "general_proof_strategy"
    return row_unit, row_domain, row_skill


def _safe_mean(values: list[float | int]) -> float | None:
    return round(float(mean(values)), 4) if values else None


def _sanitize_csv_cell(value: object) -> object:
    if isinstance(value, str) and value:
        stripped = value.lstrip(" ")
        if value[0] in _FORMULA_PREFIXES or (stripped and stripped[0] in _FORMULA_PREFIXES):
            return "'" + value
    return value


def _summarize_group(group_subs: list) -> dict:
    """Group retries by (student_id, item_id) to separate first-attempt vs eventual pass rates."""
    total_attempts = len(group_subs)
    by_item: dict[tuple[str, str], list] = defaultdict(list)
    for sub in group_subs:
        by_item[(sub.student_id, sub.item_id)].append(sub)

    unique_count = len(by_item)
    first_passes = 0
    eventual_passes = 0
    canonical_times: list[int] = []
    attempt_counts: list[int] = []

    for _key, attempts in by_item.items():
        attempts.sort(key=lambda s: (s.submitted_at, s.submission_id))
        attempt_counts.append(len(attempts))
        if attempts[0].is_rigorous:
            first_passes += 1
        first_rigorous = next((a for a in attempts if a.is_rigorous), None)
        if first_rigorous is not None:
            eventual_passes += 1
            pass_idx = attempts.index(first_rigorous)
            times_until_pass = [
                a.time_spent_sec for a in attempts[: pass_idx + 1] if a.time_spent_sec is not None
            ]
            if times_until_pass:
                canonical_times.append(sum(times_until_pass))
        else:
            all_times = [a.time_spent_sec for a in attempts if a.time_spent_sec is not None]
            if all_times:
                canonical_times.append(sum(all_times))

    first_rate = round(first_passes / unique_count, 4) if unique_count else None
    eventual_rate = round(eventual_passes / unique_count, 4) if unique_count else None

    return {
        "unique_item_count": unique_count,
        "attempt_count": total_attempts,
        "pass_count": eventual_passes,
        "first_attempt_pass_count": first_passes,
        "first_attempt_pass_rate": first_rate,
        "eventual_pass_rate": eventual_rate,
        "pass_rate": eventual_rate,
        "avg_attempts": _safe_mean(attempt_counts),
        "avg_time_sec": _safe_mean(canonical_times),
    }


def compute_experiment_metrics(
    storage: StudentStorage,
    student_ids: list[str] | None = None,
    *,
    unit_id: str | None = None,
    problem_unit_map: dict[str, str] | None = None,
) -> dict:
    """Aggregate Spec §6 evaluation metrics across all pilot students (Treatment vs Control)."""
    students = student_ids if student_ids is not None else storage.list_students()
    target_unit = _normalize_unit_filter(unit_id)
    pmap = problem_unit_map or {}

    total_traces = 0
    total_teaching_items = 0
    approved = 0
    rejected_fallacy = 0
    rejected_off_style = 0
    reviewed = 0

    kl_scores: list[float] = []
    treat_feels: list[int] = []
    ctrl_feels: list[int] = []
    clarity_scores: list[int] = []

    treat_subs = []
    ctrl_subs = []
    per_student: list[dict] = []

    for sid in students:
        traces = storage.list_traces(sid)
        items = storage.list_teaching_items(sid)
        decisions = storage.get_audit_decisions(sid)
        subs = storage.list_variant_submissions(sid)
        ratings = storage.list_alignment_ratings(sid)
        cfg = storage.load_student_config(sid)

        if target_unit is not None:
            items_by_id = {item.item_id: item for item in items}
            traces = [
                t
                for t in traces
                if (pmap.get(t.problem_id, "").strip() or _LEGACY_UNIT_ID) == target_unit
            ]
            items = [
                item
                for item in items
                if _resolve_item_unit(item, item.item_id, pmap) == target_unit
            ]
            decisions = {
                item_id: dec
                for item_id, dec in decisions.items()
                if _resolve_item_unit(items_by_id.get(item_id), item_id, pmap) == target_unit
            }
            subs = [
                s
                for s in subs
                if _resolve_item_unit(items_by_id.get(s.item_id), s.item_id, pmap, s.variant_problem_id)
                == target_unit
            ]
            ratings = [
                r
                for r in ratings
                if _resolve_item_unit(items_by_id.get(r.item_id), r.item_id, pmap) == target_unit
            ]

        total_traces += len(traces)
        total_teaching_items += len(items)
        for item in items:
            if item.kl_score is not None:
                kl_scores.append(item.kl_score)

        for dec in decisions.values():
            if dec.status != "pending":
                reviewed += 1
            if dec.status == "approved":
                approved += 1
            elif dec.status == "rejected_fallacy":
                rejected_fallacy += 1
            elif dec.status == "rejected_off_style":
                rejected_off_style += 1

        for r in ratings:
            clarity_scores.append(r.clarity_score)
            if r.mode == "treatment":
                treat_feels.append(r.feels_like_my_thinking)
            else:
                ctrl_feels.append(r.feels_like_my_thinking)

        s_treat = [s for s in subs if s.mode == "treatment"]
        s_ctrl = [s for s in subs if s.mode == "control"]
        treat_subs.extend(s_treat)
        ctrl_subs.extend(s_ctrl)

        st_sum = _summarize_group(s_treat)
        sc_sum = _summarize_group(s_ctrl)

        per_student.append(
            {
                "student_id": sid,
                "experiment_group": cfg.experiment_group if cfg else "treatment",
                "trace_count": len(traces),
                "teaching_item_count": len(items),
                "treatment_pass": f"{st_sum['pass_count']}/{st_sum['unique_item_count']}",
                "control_pass": f"{sc_sum['pass_count']}/{sc_sum['unique_item_count']}",
                "rating_count": len(ratings),
            }
        )

    treat_summary = _summarize_group(treat_subs)
    ctrl_summary = _summarize_group(ctrl_subs)
    transfer_lift = (
        round(treat_summary["pass_rate"] - ctrl_summary["pass_rate"], 4)
        if treat_summary["pass_rate"] is not None and ctrl_summary["pass_rate"] is not None
        else None
    )
    first_attempt_lift = (
        round(
            treat_summary["first_attempt_pass_rate"] - ctrl_summary["first_attempt_pass_rate"], 4
        )
        if treat_summary["first_attempt_pass_rate"] is not None
        and ctrl_summary["first_attempt_pass_rate"] is not None
        else None
    )

    zero_fallacy_rate = (
        round((reviewed - rejected_fallacy) / reviewed, 4) if reviewed > 0 else None
    )

    return {
        "total_students": len(students),
        "total_traces": total_traces,
        "total_teaching_items": total_teaching_items,
        "audit": {
            "total_reviewed": reviewed,
            "approved_count": approved,
            "rejected_fallacy_count": rejected_fallacy,
            "rejected_off_style_count": rejected_off_style,
            "zero_fallacy_rate": zero_fallacy_rate,
        },
        "alignment": {
            "mean_kl_score": _safe_mean(kl_scores),
            "treatment_mean_feels_like_my_thinking": _safe_mean(treat_feels),
            "control_mean_feels_like_my_thinking": _safe_mean(ctrl_feels),
            "mean_clarity_score": _safe_mean(clarity_scores),
        },
        "transfer": {
            "treatment": treat_summary,
            "control": ctrl_summary,
            "transfer_lift": transfer_lift,
            "first_attempt_lift": first_attempt_lift,
        },
        "per_student": per_student,
    }


def export_experiment_csv(
    storage: StudentStorage,
    *,
    unit_id: str | None = None,
    problem_meta_map: dict[str, ProofProblem] | None = None,
) -> str:
    """Export per-submission experiment rows as CSV with formula-injection protection and de-duplicated ratings."""
    target_unit = _normalize_unit_filter(unit_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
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
    )
    for sid in storage.list_students():
        items_by_id = {item.item_id: item for item in storage.list_teaching_items(sid)}
        decisions = storage.get_audit_decisions(sid)
        ratings = {(r.item_id, r.mode): r for r in storage.list_alignment_ratings(sid)}
        readiness = storage.load_readiness_attempt(sid)
        readiness_str = f"{readiness.score}/{readiness.total}" if readiness else ""
        subs = storage.list_variant_submissions(sid)

        if target_unit is not None:
            subs = [
                sub
                for sub in subs
                if _resolve_row_meta(
                    items_by_id.get(sub.item_id),
                    sub.item_id,
                    sub.variant_problem_id,
                    problem_meta_map,
                )[0]
                == target_unit
            ]
            ratings = {
                key: rating
                for key, rating in ratings.items()
                if _resolve_row_meta(
                    items_by_id.get(rating.item_id),
                    rating.item_id,
                    "",
                    problem_meta_map,
                )[0]
                == target_unit
            }

        last_idx_by_key: dict[tuple[str, str], int] = {}
        for idx, sub in enumerate(subs):
            last_idx_by_key[(sub.item_id, sub.mode)] = idx

        attempt_counter: dict[tuple[str, str], int] = defaultdict(int)
        emitted_rating_keys: set[tuple[str, str]] = set()
        for idx, sub in enumerate(subs):
            key = (sub.item_id, sub.mode)
            attempt_counter[key] += 1
            attach_rating = last_idx_by_key.get(key) == idx and key in ratings
            rating = ratings[key] if attach_rating else None
            if attach_rating:
                emitted_rating_keys.add(key)
            dec = decisions.get(sub.item_id)
            row_unit, row_domain, row_skill = _resolve_row_meta(
                items_by_id.get(sub.item_id),
                sub.item_id,
                sub.variant_problem_id,
                problem_meta_map,
            )
            writer.writerow(
                [
                    _sanitize_csv_cell(sid),
                    _sanitize_csv_cell(sub.item_id),
                    _sanitize_csv_cell(sub.variant_problem_id),
                    sub.mode,
                    attempt_counter[key],
                    sub.is_rigorous,
                    sub.first_error_step if sub.first_error_step is not None else "",
                    sub.used_patch_hint,
                    sub.time_spent_sec if sub.time_spent_sec is not None else "",
                    rating.feels_like_my_thinking if rating else "",
                    rating.clarity_score if rating else "",
                    _sanitize_csv_cell(rating.comment) if rating else "",
                    readiness_str,
                    dec.status if dec else "pending",
                    sub.submitted_at,
                    _sanitize_csv_cell(row_unit),
                    _sanitize_csv_cell(row_domain),
                    _sanitize_csv_cell(row_skill),
                ]
            )

        for key, rating in ratings.items():
            if key in emitted_rating_keys:
                continue
            dec = decisions.get(rating.item_id)
            row_unit, row_domain, row_skill = _resolve_row_meta(
                items_by_id.get(rating.item_id),
                rating.item_id,
                "",
                problem_meta_map,
            )
            writer.writerow(
                [
                    _sanitize_csv_cell(sid),
                    _sanitize_csv_cell(rating.item_id),
                    "",
                    rating.mode,
                    "",
                    "",
                    "",
                    "",
                    "",
                    rating.feels_like_my_thinking,
                    rating.clarity_score,
                    _sanitize_csv_cell(rating.comment),
                    readiness_str,
                    dec.status if dec else "pending",
                    rating.rated_at,
                    _sanitize_csv_cell(row_unit),
                    _sanitize_csv_cell(row_domain),
                    _sanitize_csv_cell(row_skill),
                ]
            )
    return buf.getvalue()


def export_experiment_markdown(
    storage: StudentStorage,
    *,
    unit_id: str | None = None,
    problem_unit_map: dict[str, str] | None = None,
    lang: str = "zh",
) -> str:
    """Generate a concise Markdown pilot experiment report comparing Treatment vs Control."""
    resolved_lang = normalize_lang(lang, default="zh")
    target_unit = _normalize_unit_filter(unit_id)
    m = compute_experiment_metrics(
        storage,
        unit_id=unit_id,
        problem_unit_map=problem_unit_map,
    )

    def _pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "N/A"

    def _num(val: float | None) -> str:
        return f"{val:.2f}" if val is not None else "N/A"

    t = m["transfer"]["treatment"]
    c = m["transfer"]["control"]
    if resolved_lang == "en":
        lines = [
            "# UTM MAT137 / MAT139 Proof Studio — Controlled Experiment Report",
            "",
        ]
        if target_unit is not None:
            lines.extend([f"> Scope: Unit `{target_unit}`", ""])
        lines.extend([
            f"- Participating Students: **{m['total_students']}**",
            f"- Captured Raw Traces: **{m['total_traces']}**",
            f"- Generated Teaching Items: **{m['total_teaching_items']}**",
            "",
            "## 1. Transfer Variant Performance (Treatment vs Control)",
            "",
            "| Group | Items | First-Attempt Pass | Eventual Pass | Avg Attempts | Avg Time (s) | Feels-Like-My-Thinking (1-5) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **Treatment (Thinking Diff + If-Then Patch)** | {t['unique_item_count']} | {_pct(t['first_attempt_pass_rate'])} | {_pct(t['eventual_pass_rate'])} | {_num(t['avg_attempts'])} | {_num(t['avg_time_sec'])} | {_num(m['alignment']['treatment_mean_feels_like_my_thinking'])} |",
            f"| **Control (Reference Proof Only)** | {c['unique_item_count']} | {_pct(c['first_attempt_pass_rate'])} | {_pct(c['eventual_pass_rate'])} | {_num(c['avg_attempts'])} | {_num(c['avg_time_sec'])} | {_num(m['alignment']['control_mean_feels_like_my_thinking'])} |",
            "",
            f"- **First-Attempt Lift**: **{_pct(m['transfer']['first_attempt_lift'])}**",
            f"- **Eventual Transfer Lift**: **{_pct(m['transfer']['transfer_lift'])}**",
            "",
            "## 2. Rigor & Minimal-Edit Alignment",
            "",
            f"- Human-Audited Items: {m['audit']['total_reviewed']} (Approved {m['audit']['approved_count']} / Rejected Fallacy {m['audit']['rejected_fallacy_count']} / Rejected Off-Style {m['audit']['rejected_off_style_count']})",
            f"- **Zero-Fallacy Rate**: **{_pct(m['audit']['zero_fallacy_rate'])}**",
            f"- **Mean KL Score**: {_num(m['alignment']['mean_kl_score'])}",
            f"- **Mean Clarity Score**: {_num(m['alignment']['mean_clarity_score'])} / 5",
            "",
            "## 3. Per-Student Breakdown",
            "",
            "| Student ID | Group | Traces | Teaching Items | Treatment Pass | Control Pass | Ratings |",
            "| :--- | :---: | ---: | ---: | :---: | :---: | ---: |",
        ])
        for row in m["per_student"]:
            lines.append(
                f"| `{row['student_id']}` | {row['experiment_group']} | {row['trace_count']} | {row['teaching_item_count']} | {row['treatment_pass']} | {row['control_pass']} | {row['rating_count']} |"
            )
        return "\n".join(lines) + "\n"

    lines = [
        "# 通用数学证明思维蒸馏受控实验报告",
        "",
    ]
    if target_unit is not None:
        lines.extend([f"> 统计范围：单元 `{target_unit}`", ""])
    lines.extend([
        f"- 参与学生数：**{m['total_students']}**",
        f"- 原始采集轨迹数：**{m['total_traces']}**",
        f"- 生成教学项数：**{m['total_teaching_items']}**",
        "",
        "## 1. 变体迁移效果（实验组 vs 对照组）",
        "",
        "| 组别 | 题数 | 首次通过率 | 最终通过率 | 平均尝试次数 | 平均耗时 (秒) | 主观“像我的思路”评分 (1-5) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **实验组 (Treatment · Diff+补丁)** | {t['unique_item_count']} | {_pct(t['first_attempt_pass_rate'])} | {_pct(t['eventual_pass_rate'])} | {_num(t['avg_attempts'])} | {_num(t['avg_time_sec'])} | {_num(m['alignment']['treatment_mean_feels_like_my_thinking'])} |",
        f"| **对照组 (Control · 标准证明)** | {c['unique_item_count']} | {_pct(c['first_attempt_pass_rate'])} | {_pct(c['eventual_pass_rate'])} | {_num(c['avg_attempts'])} | {_num(c['avg_time_sec'])} | {_num(m['alignment']['control_mean_feels_like_my_thinking'])} |",
        "",
        f"- **首次独立通过率净提升（First-Attempt Lift）**：**{_pct(m['transfer']['first_attempt_lift'])}**",
        f"- **最终通过率净提升（Transfer Lift）**：**{_pct(m['transfer']['transfer_lift'])}**",
        "",
        "## 2. 严谨性与最小修改度",
        "",
        f"- 人工抽检已审数量：{m['audit']['total_reviewed']}（通过 {m['audit']['approved_count']} / 伪证驳回 {m['audit']['rejected_fallacy_count']} / 偏离风格 {m['audit']['rejected_off_style_count']}）",
        f"- **零伪证率**：**{_pct(m['audit']['zero_fallacy_rate'])}**",
        f"- **平均 KL 偏离度**：{_num(m['alignment']['mean_kl_score'])}",
        f"- **平均清晰度评分**：{_num(m['alignment']['mean_clarity_score'])} / 5",
        "",
        "## 3. 分学生明细",
        "",
        "| 学生 ID | 分组 | 采集题数 | 教学项数 | 实验组变体通过 | 对照组变体通过 | 评分数 |",
        "| :--- | :---: | ---: | ---: | :---: | :---: | ---: |",
    ])
    for row in m["per_student"]:
        lines.append(
            f"| `{row['student_id']}` | {row['experiment_group']} | {row['trace_count']} | {row['teaching_item_count']} | {row['treatment_pass']} | {row['control_pass']} | {row['rating_count']} |"
        )
    return "\n".join(lines) + "\n"
