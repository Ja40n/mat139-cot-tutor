from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.i18n import (
    META_SKILL_CATEGORIES_EN,
    META_SKILL_CATEGORIES_ZH,
    get_meta_skill_categories,
    normalize_lang,
)
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.unit_registry import UnitRegistry

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

BUILTIN_UNITS = [
    "mat139_darboux",
    "mat139_ftc_and_inequalities",
    "mat139_improper_and_taylor",
    "mat139_series",
    "mat137_logic_and_limits",
    "mat137_continuity_and_bounds",
    "mat137_derivatives_and_mvt",
]


def _assert_no_cjk(text: str, label: str) -> None:
    assert not _CJK_RE.search(text or ""), f"Unexpected CJK in EN field {label}: {text[:120]!r}"


def _count_unescaped_dollars(text: str) -> int:
    count = 0
    bs = 0
    for ch in text:
        if ch == "\\":
            bs += 1
            continue
        if ch == "$" and bs % 2 == 0:
            count += 1
        bs = 0
    return count


def _assert_balanced_latex(text: str, label: str) -> None:
    assert _count_unescaped_dollars(text) % 2 == 0, f"Unbalanced '$' in {label}: {text[:120]!r}"
    for span in re.findall(r"(?<!\\)\$([^$]+)(?<!\\)\$", text):
        cleaned = span.replace(r"\{", "").replace(r"\}", "")
        assert cleaned.count("{") == cleaned.count("}"), f"Unbalanced braces in {label}: {span!r}"


def test_i18n_helpers_and_meta_skills():
    assert normalize_lang("en") == "en"
    assert normalize_lang("en-US") == "en"
    assert normalize_lang("zh") == "zh"
    assert normalize_lang("zh-CN") == "zh"
    assert set(META_SKILL_CATEGORIES_EN.keys()) == set(META_SKILL_CATEGORIES_ZH.keys())
    for k, v in get_meta_skill_categories("en").items():
        _assert_no_cjk(v, f"meta_skill_en.{k}")


def test_all_7_units_english_metadata_primers_and_worked_examples_have_zero_cjk(tmp_path: Path):
    reg = UnitRegistry(tmp_path / "data")
    en_units = {u["unit_id"]: u for u in reg.list_units(lang="en")}

    for uid in [*BUILTIN_UNITS, "custom_intake"]:
        assert uid in en_units
        _assert_no_cjk(en_units[uid]["title"], f"{uid}.title_en")
        _assert_no_cjk(en_units[uid]["description"], f"{uid}.description_en")
        meta = reg.get_unit_meta(uid)
        assert meta is not None
        assert meta.title_en.strip(), f"{uid} missing title_en"
        assert meta.description_en.strip(), f"{uid} missing description_en"
        assert len(meta.default_checks_en) >= 2, f"{uid} missing default_checks_en"
        for chk in meta.default_checks_en:
            _assert_no_cjk(chk, f"{uid}.default_checks_en")
            _assert_balanced_latex(chk, f"{uid}.default_checks_en")

    for uid in BUILTIN_UNITS:
        p_zh = reg.get_primer(uid, lang="zh")
        p_en = reg.get_primer(uid, lang="en")
        assert p_en != p_zh, f"{uid} missing dedicated English primer"
        _assert_no_cjk(json.dumps(p_en, ensure_ascii=False), f"{uid}.primer_en")

        # Quiz question_ids, correct_index, and blindspot_tags MUST match 1-to-1 across EN & ZH
        q_zh = p_zh["readiness_quiz"]
        q_en = p_en["readiness_quiz"]
        assert len(q_en) == len(q_zh) == 4
        for a, b in zip(q_zh, q_en):
            assert a["question_id"] == b["question_id"]
            assert a["correct_index"] == b["correct_index"]
            assert a["blindspot_tag"] == b["blindspot_tag"]
            assert len(a["options"]) == len(b["options"])
            _assert_balanced_latex(b["prompt_latex"], f"{uid}.en.{b['question_id']}")
            _assert_balanced_latex(b["explanation"], f"{uid}.en.{b['question_id']}.exp")
            for opt in b["options"]:
                _assert_balanced_latex(opt, f"{uid}.en.{b['question_id']}.opt")

        for section in ("definitions", "benchmarks", "tool_cards"):
            assert len(p_en.get(section, [])) == len(p_zh.get(section, []))
            for item in p_en[section]:
                for k, v in item.items():
                    if isinstance(v, str):
                        _assert_balanced_latex(v, f"{uid}.en.{section}.{k}")
                    elif isinstance(v, list):
                        for s in v:
                            if isinstance(s, str):
                                _assert_balanced_latex(s, f"{uid}.en.{section}.{k}")

        # All 48 core worked_examples MUST have pure-English title_en and key_idea_en (and English stmt/proof)
        for prob in reg.list_problems(uid):
            if prob.role == "core":
                assert len(prob.worked_examples) >= 1
                for idx, ex in enumerate(prob.worked_examples):
                    assert ex.title_en.strip(), f"{prob.problem_id}.ex{idx} missing title_en"
                    assert ex.key_idea_en.strip(), f"{prob.problem_id}.ex{idx} missing key_idea_en"
                    _assert_no_cjk(ex.title_en, f"{prob.problem_id}.ex{idx}.title_en")
                    _assert_no_cjk(ex.key_idea_en, f"{prob.problem_id}.ex{idx}.key_idea_en")
                    _assert_no_cjk(ex.statement_latex, f"{prob.problem_id}.ex{idx}.statement_latex")
                    _assert_no_cjk(ex.short_proof, f"{prob.problem_id}.ex{idx}.short_proof")
                    _assert_balanced_latex(ex.title_en, f"{prob.problem_id}.ex{idx}.title_en")
                    _assert_balanced_latex(ex.key_idea_en, f"{prob.problem_id}.ex{idx}.key_idea_en")


def test_full_english_api_workflow_has_zero_cjk_across_all_endpoints(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data", llm=OfflineMockLLMClient())
    client = TestClient(app)
    en_headers = {"X-App-Lang": "en"}

    # 1. Status exposes bilingual config
    st = client.get("/api/status").json()
    assert st["default_lang"] in ("en", "zh")
    assert set(st["supported_langs"]) == {"en", "zh"}
    assert set(st["meta_skill_categories_by_lang"].keys()) == {"en", "zh"}
    _assert_no_cjk(json.dumps(st["meta_skill_categories_by_lang"]["en"], ensure_ascii=False), "status.skills.en")

    # 2. Units & Primers in English
    units = client.get("/api/units?lang=en").json()
    for u in units:
        _assert_no_cjk(u["title"], f"api.units.{u['unit_id']}.title")
        _assert_no_cjk(u["description"], f"api.units.{u['unit_id']}.description")

    primer = client.get("/api/units/mat139_darboux/primer?lang=en").json()
    _assert_no_cjk(json.dumps(primer, ensure_ascii=False), "api.primer.darboux.en")

    # 3. Readiness check in English
    answers = {q["question_id"]: 0 for q in primer["readiness_quiz"]}
    rc = client.post(
        "/api/students/en_stu/readiness-check?unit_id=mat139_darboux",
        json={"answers": answers},
        headers=en_headers,
    )
    assert rc.status_code == 200
    _assert_no_cjk(json.dumps(rc.json(), ensure_ascii=False), "api.readiness_check.en")

    # 4. Trace submission (cued recall + micro-probes) in English
    probs = client.get("/api/units/mat139_darboux/problems").json()
    core = next(p for p in probs if p["role"] == "core")
    tr = client.post(
        "/api/students/en_stu/traces",
        json={
            "trace_id": "tr_en_1",
            "problem_id": core["problem_id"],
            "draft_text": "I want to use Darboux upper and lower sums with a partition P.",
            "events": [{"timestamp_ms": 9500, "kind": "pause", "payload": "9500ms"}],
        },
        headers=en_headers,
    )
    assert tr.status_code == 200
    _assert_no_cjk(json.dumps(tr.json(), ensure_ascii=False), "api.traces.en")

    # 5. Dry-run generation + Audit + Teaching view + Cloze + Variant + Patchbook in English
    dr = client.post(
        "/api/students/en_stu/dry-run-generate?unit_id=mat139_darboux&max_problems=2",
        headers=en_headers,
    )
    assert dr.status_code == 200
    assert dr.json()["imported_count"] == 2

    items = client.get("/api/students/en_stu/teaching-items?unit_id=mat139_darboux").json()
    item_id = items[0]["item_id"]

    tv = client.get(f"/api/students/en_stu/teaching/{item_id}?mode=treatment", headers=en_headers)
    assert tv.status_code == 200
    _assert_no_cjk(json.dumps(tv.json(), ensure_ascii=False), "api.teaching_view.en")

    cloze_bad = client.post(
        f"/api/students/en_stu/teaching/{item_id}/cloze",
        json={"student_fill": "not sure"},
        headers=en_headers,
    )
    assert cloze_bad.status_code == 200
    _assert_no_cjk(json.dumps(cloze_bad.json(), ensure_ascii=False), "api.cloze_bad.en")

    cloze_ok = client.post(
        f"/api/students/en_stu/teaching/{item_id}/cloze",
        json={"student_fill": "Use Darboux criterion with partition P so U(f,P) - L(f,P) < epsilon"},
        headers=en_headers,
    )
    assert cloze_ok.status_code == 200
    assert cloze_ok.json()["is_correct"] is True
    _assert_no_cjk(json.dumps(cloze_ok.json(), ensure_ascii=False), "api.cloze_ok.en")

    var_fail = client.post(
        f"/api/students/en_stu/teaching/{item_id}/variant-submit",
        json={"mode": "treatment", "student_proof": "stuck"},
        headers=en_headers,
    )
    assert var_fail.status_code == 200
    _assert_no_cjk(json.dumps(var_fail.json(), ensure_ascii=False), "api.variant_fail.en")

    var_ok = client.post(
        f"/api/students/en_stu/teaching/{item_id}/variant-submit",
        json={
            "mode": "treatment",
            "student_proof": "Since f is bounded on [a,b], given epsilon > 0 choose a Darboux partition P so U(f,P) - L(f,P) < epsilon.",
        },
        headers=en_headers,
    )
    assert var_ok.status_code == 200
    assert var_ok.json()["is_rigorous"] is True
    _assert_no_cjk(json.dumps(var_ok.json(), ensure_ascii=False), "api.variant_ok.en")

    pb = client.get("/api/students/en_stu/patchbook?lang=en")
    assert pb.status_code == 200
    assert len(pb.json()) >= 1
    _assert_no_cjk(json.dumps(pb.json(), ensure_ascii=False), "api.patchbook.en")

    # 6. Similar problem + Custom intake + BYO prompts + Markdown report in English
    sim = client.post(f"/api/problems/{core['problem_id']}/similar", headers=en_headers)
    assert sim.status_code == 200
    _assert_no_cjk(json.dumps(sim.json(), ensure_ascii=False), "api.similar.en")

    intake = client.post(
        "/api/problems/intake",
        json={
            "latex_statement": "Prove that for every invertible matrix $A$, $(A^{-1})^{-1} = A$.",
            "domain_hint": "Linear Algebra",
        },
        headers=en_headers,
    )
    assert intake.status_code == 200
    _assert_no_cjk(json.dumps(intake.json(), ensure_ascii=False), "api.intake.en")

    byo_intake = client.post(
        "/api/problems/intake/byo-prompt",
        json={"latex_statement": "Prove that $\\sqrt{2}$ is irrational."},
        headers=en_headers,
    )
    assert byo_intake.status_code == 200
    _assert_no_cjk(byo_intake.json()["prompt"], "api.byo_intake_prompt.en")

    byo_prof = client.post("/api/students/en_stu/byo/profile-prompt", headers=en_headers)
    assert byo_prof.status_code == 200
    _assert_no_cjk(byo_prof.json()["prompt"], "api.byo_profile_prompt.en")

    byo_teach = client.post(
        "/api/students/en_stu/byo/teaching-prompt",
        json={"problem_id": core["problem_id"]},
        headers=en_headers,
    )
    assert byo_teach.status_code == 200
    _assert_no_cjk(byo_teach.json()["prompt"], "api.byo_teaching_prompt.en")

    md = client.get("/api/analytics/export.md?lang=en")
    assert md.status_code == 200
    assert "Controlled Experiment Report" in md.text
    _assert_no_cjk(md.text, "api.analytics_md.en")

    ocr = client.post(
        "/api/ocr-scratchpad",
        json={"problem_id": core["problem_id"], "image_data_url": "data:image/png;base64,AA=="},
        headers=en_headers,
    )
    assert ocr.status_code == 200
    _assert_no_cjk(json.dumps(ocr.json(), ensure_ascii=False), "api.ocr_scratchpad.en")


def test_all_7_units_english_dry_run_produces_zero_cjk(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data", llm=OfflineMockLLMClient())
    client = TestClient(app)
    for uid in BUILTIN_UNITS:
        sid = f"stu_{uid}"
        dr = client.post(
            f"/api/students/{sid}/dry-run-generate?unit_id={uid}&max_problems=2&lang=en"
        )
        assert dr.status_code == 200
        items = client.get(f"/api/students/{sid}/teaching-items?unit_id={uid}").json()
        assert len(items) == 2
        for row in items:
            tv = client.get(f"/api/students/{sid}/teaching/{row['item_id']}?lang=en").json()
            _assert_no_cjk(json.dumps(tv, ensure_ascii=False), f"{uid}.{row['item_id']}.en")


def test_frontend_index_html_bilingual_contract_and_zero_hardcoded_cjk():
    html_path = Path(__file__).resolve().parents[1] / "src" / "mat139_tutor" / "static" / "index.html"
    text = html_path.read_text(encoding="utf-8")
    for token in (
        'id="langToggle"',
        'id="langBtnEn"',
        'id="langBtnZh"',
        "function setLanguage(",
        "const I18N = {",
        "X-App-Lang",
        "status.default_lang",
        "MAT139H5 · Integral Calculus & Series",
        "MAT137H5 · Differential Calculus & Limits",
        "MAT139H5 · 积分与级数证明",
        "MAT137H5 · 微分与极限证明",
    ):
        assert token in text, f"Missing frontend i18n contract token: {token}"

    # Verify zero hardcoded CJK outside the I18N.zh dictionary and the '中文' switcher button
    lines = text.splitlines()
    zh_start = next(i for i, l in enumerate(lines) if "      zh: {" in l)
    zh_end = next(i for i in range(zh_start, len(lines)) if lines[i].strip() == "};")
    stray = [
        (i + 1, l.strip()[:120])
        for i, l in enumerate(lines)
        if _CJK_RE.search(l) and not (zh_start <= i <= zh_end) and 'id="langBtnZh"' not in l and 'const sep = currentLang === "zh"' not in l
    ]
    assert not stray, f"Found hardcoded CJK outside I18N.zh: {stray}"


def test_bilingual_docs_exist_cross_link_and_english_docs_clean():
    root = Path(__file__).resolve().parents[1]
    readme_en = (root / "README.md").read_text(encoding="utf-8")
    readme_zh = (root / "README.zh-CN.md").read_text(encoding="utf-8")
    cheat_en = (root / "docs" / "mat139-reviewer-cheat-sheet.en.md").read_text(encoding="utf-8")
    cheat_zh = (root / "docs" / "mat139-reviewer-cheat-sheet.md").read_text(encoding="utf-8")

    assert "README.zh-CN.md" in readme_en
    assert "README.md" in readme_zh
    assert "docs/mat139-reviewer-cheat-sheet.en.md" in readme_en
    assert "docs/mat139-reviewer-cheat-sheet.md" in readme_zh
    assert "mat139-reviewer-cheat-sheet.md" in cheat_en
    assert "mat139-reviewer-cheat-sheet.en.md" in cheat_zh

    # English docs should have zero stray Chinese outside explicit language-switcher labels
    for label, content in (("README.md", readme_en), ("cheat_en", cheat_en)):
        stripped = content.replace("简体中文", "").replace("中文", "")
        _assert_no_cjk(stripped, label)
