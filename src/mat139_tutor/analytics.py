from __future__ import annotations

import csv
import io
from statistics import mean

from mat139_tutor.storage import StudentStorage


def _safe_mean(values: list[float | int]) -> float | None:
    return round(float(mean(values)), 4) if values else None


def compute_experiment_metrics(
    storage: StudentStorage, student_ids: list[str] | None = None
) -> dict:
    """Aggregate Spec §6 evaluation metrics across all pilot students (Treatment vs Control)."""
    students = student_ids if student_ids is not None else storage.list_students()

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

        s_treat_pass = 0
        s_treat_total = 0
        s_ctrl_pass = 0
        s_ctrl_total = 0
        for sub in subs:
            if sub.mode == "treatment":
                treat_subs.append(sub)
                s_treat_total += 1
                if sub.is_rigorous:
                    s_treat_pass += 1
            else:
                ctrl_subs.append(sub)
                s_ctrl_total += 1
                if sub.is_rigorous:
                    s_ctrl_pass += 1

        per_student.append(
            {
                "student_id": sid,
                "trace_count": len(traces),
                "teaching_item_count": len(items),
                "treatment_pass": f"{s_treat_pass}/{s_treat_total}",
                "control_pass": f"{s_ctrl_pass}/{s_ctrl_total}",
                "rating_count": len(ratings),
            }
        )

    def _summarize_group(group_subs) -> dict:
        total = len(group_subs)
        passed = sum(1 for s in group_subs if s.is_rigorous)
        times = [s.time_spent_sec for s in group_subs if s.time_spent_sec is not None]
        return {
            "attempt_count": total,
            "pass_count": passed,
            "pass_rate": round(passed / total, 4) if total else None,
            "avg_time_sec": _safe_mean(times),
        }

    treat_summary = _summarize_group(treat_subs)
    ctrl_summary = _summarize_group(ctrl_subs)
    transfer_lift = (
        round(treat_summary["pass_rate"] - ctrl_summary["pass_rate"], 4)
        if treat_summary["pass_rate"] is not None and ctrl_summary["pass_rate"] is not None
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
        },
        "per_student": per_student,
    }


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value: object) -> object:
    if isinstance(value, str) and value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def export_experiment_csv(storage: StudentStorage) -> str:
    """Export per-submission experiment rows as CSV with formula-injection protection and de-duplicated ratings."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "student_id",
            "item_id",
            "variant_problem_id",
            "mode",
            "is_rigorous",
            "first_error_step",
            "used_patch_hint",
            "time_spent_sec",
            "feels_like_my_thinking",
            "clarity_score",
            "audit_status",
            "submitted_at",
        ]
    )
    for sid in storage.list_students():
        decisions = storage.get_audit_decisions(sid)
        ratings = {(r.item_id, r.mode): r for r in storage.list_alignment_ratings(sid)}
        subs = storage.list_variant_submissions(sid)

        # Find the last submission index per (item_id, mode) so each rating is attached only once
        last_idx_by_key: dict[tuple[str, str], int] = {}
        for idx, sub in enumerate(subs):
            last_idx_by_key[(sub.item_id, sub.mode)] = idx

        emitted_rating_keys: set[tuple[str, str]] = set()
        for idx, sub in enumerate(subs):
            key = (sub.item_id, sub.mode)
            attach_rating = last_idx_by_key.get(key) == idx and key in ratings
            rating = ratings[key] if attach_rating else None
            if attach_rating:
                emitted_rating_keys.add(key)
            dec = decisions.get(sub.item_id)
            writer.writerow(
                [
                    _sanitize_csv_cell(sid),
                    _sanitize_csv_cell(sub.item_id),
                    _sanitize_csv_cell(sub.variant_problem_id),
                    sub.mode,
                    sub.is_rigorous,
                    sub.first_error_step if sub.first_error_step is not None else "",
                    sub.used_patch_hint,
                    sub.time_spent_sec if sub.time_spent_sec is not None else "",
                    rating.feels_like_my_thinking if rating else "",
                    rating.clarity_score if rating else "",
                    dec.status if dec else "pending",
                    sub.submitted_at,
                ]
            )

        # Emit rating-only rows for rated items without a variant submission so CSV aligns with metrics
        for key, rating in ratings.items():
            if key in emitted_rating_keys:
                continue
            dec = decisions.get(rating.item_id)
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
                    rating.feels_like_my_thinking,
                    rating.clarity_score,
                    dec.status if dec else "pending",
                    rating.rated_at,
                ]
            )
    return buf.getvalue()


def export_experiment_markdown(storage: StudentStorage) -> str:
    """Generate a concise Markdown pilot experiment report comparing Treatment vs Control."""
    m = compute_experiment_metrics(storage)

    def _pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "N/A"

    def _num(val: float | None) -> str:
        return f"{val:.2f}" if val is not None else "N/A"

    t = m["transfer"]["treatment"]
    c = m["transfer"]["control"]
    lines = [
        "# UTM MAT139H5 思维蒸馏受控实验报告",
        "",
        f"- 参与学生数：**{m['total_students']}**",
        f"- 原始采集轨迹数：**{m['total_traces']}**",
        f"- 生成教学项数：**{m['total_teaching_items']}**",
        "",
        "## 1. 变体迁移效果（实验组 vs 对照组）",
        "",
        "| 组别 | 作答数 | 严谨通过数 | 独立通过率 | 平均耗时 (秒) | 主观“像我的思路”评分 (1-5) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **实验组 (Treatment · Diff+补丁)** | {t['attempt_count']} | {t['pass_count']} | {_pct(t['pass_rate'])} | {_num(t['avg_time_sec'])} | {_num(m['alignment']['treatment_mean_feels_like_my_thinking'])} |",
        f"| **对照组 (Control · 标准证明)** | {c['attempt_count']} | {c['pass_count']} | {_pct(c['pass_rate'])} | {_num(c['avg_time_sec'])} | {_num(m['alignment']['control_mean_feels_like_my_thinking'])} |",
        "",
        f"- **实验组净提升（Transfer Lift）**：**{_pct(m['transfer']['transfer_lift'])}**",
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
        "| 学生 ID | 采集题数 | 教学项数 | 实验组变体通过 | 对照组变体通过 | 评分数 |",
        "| :--- | ---: | ---: | :---: | :---: | ---: |",
    ]
    for row in m["per_student"]:
        lines.append(
            f"| `{row['student_id']}` | {row['trace_count']} | {row['teaching_item_count']} | {row['treatment_pass']} | {row['control_pass']} | {row['rating_count']} |"
        )
    return "\n".join(lines) + "\n"
