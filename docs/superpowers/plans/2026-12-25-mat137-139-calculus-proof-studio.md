# UTM MAT137H5 & MAT139H5 Proof Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refocus `mat139-cot-tutor` into a dedicated UTM MAT137H5 (Differential Calculus) & MAT139H5 (Integral Calculus & Series) Proof Studio with 7 curated chapter units (48 core + 48 variant = 96 rigorous proof problems), calculus-aware offline/intake engines, no-spoiler worked examples, a Tab 1 LaTeX symbol quick-insert bar, and an expanded zero-fallacy reviewer cheat sheet.

**Architecture:** Extend `UnitPackMeta` with optional `course` and `display_order` fields so `UnitRegistry` serves 4 MAT139 units followed by 3 MAT137 units in natural curriculum order while preserving full backwards compatibility with `mat139_series` and imported/custom packs. Author 6 new builtin units under `data/units/`, enrich `data/mat139_series_bank.json`, harden `llm_client.py` (LaTeX JSON repair + draft-immune calculus routing) and `index.html` (`<optgroup>` unit selector, no-spoiler worked examples, cursor-aware LaTeX toolbar), then retire `data/units/universal_showcase/` and update legacy tests.

**Tech Stack:** Python 3.10+, FastAPI, Pydantic v2, vanilla HTML/CSS/JS + KaTeX (`index.html`), pytest.

**Spec:** [2026-12-23-mat137-139-calculus-proof-studio-design.md](file:///C:/Users/Adaptation/.gemini/antigravity/scratch/mat139-cot-tutor/docs/superpowers/specs/2026-12-23-mat137-139-calculus-proof-studio-design.md)

## Global Constraints

- Preserve `BUILTIN_SERIES_UNIT_ID = "mat139_series"`, file paths `data/mat139_series_bank.json` and `data/mat139_primer.json`, and all 24 existing IDs (`ser_core_01..12`, `ser_var_01..12`) with unchanged `latex_statement` and `reference_proof`.
- Keep zero-build single-file frontend (`src/mat139_tutor/static/index.html`) and existing `data/students/<id>/` storage & Colab bundle compatibility.
- Every curated problem (`96` total) must have balanced unescaped `$` delimiters and balanced `{}` inside math spans, `reference_status="curated"`, ≥2 `mandatory_checks`, ≥2 `common_misconceptions`, ≥1 `prerequisite_cards`, valid `skill_category` in `META_SKILL_CATEGORIES`; every `core` problem (`48` total) must have ≥1 `worked_examples` distinct from both the core and paired variant statement.
- Never leak `reference_proof` in Tab 1 hints or Tab 0 worked examples when `worked_examples` exists; preserve `student_view=1` blinded control isolation and zero phantom-student creation on read-only `GET` endpoints.
- All user-facing UI copy, primer materials, and docs in Simplified Chinese (with accurate math terms and LaTeX).

## Review Focus

1. **Legacy unit packs without `course` / `display_order`:** Existing imported JSON/ZIP packs omitting `course` and `display_order` must still validate cleanly and sort after builtin units (pinned in Task 1).
2. **Draft-phrase hijacking of offline strategy routing:** A student writing `"I tried direct comparison"` or `"I tried Darboux"` on a Ratio/Root/FTC/MVT problem must never override the problem's true strategy (pinned in Task 5).
3. **LaTeX JSON escape edge cases:** Unescaped `\bigl`, `\boldsymbol`, `\ne`, `\notin`, `\nexists`, `\textstyle` must not corrupt into control chars, while real JSON newlines/tabs in English prose (`\nStep`, `\ni.e.`, `\tan example`) must remain real whitespace (pinned in Task 5).
4. **No-spoiler Tab 0 examples & cursor-safe LaTeX insertion:** Builtin units with `worked_examples` must render the worked example (not `core.reference_proof`) in Tab 0, and clicking a Tab 1 LaTeX chip must preserve cursor selection, update `#draftPreview`, and trigger draft event tracking (pinned in Task 6).
5. **Backwards compatibility after retiring `universal_showcase`:** Custom unit pack import (e.g., `group_theory_basics`), `GET /api/primer` without `unit_id` (defaults to `mat139_series`), and `POST /api/problems/{id}/similar` must all continue working with zero regressions and zero phantom students (pinned in Task 7).

---

### Task 1: Schema & UnitRegistry Course/Order Support + Dynamic Default Unit

**Files:**
- Modify: `src/mat139_tutor/schemas.py:42-49`
- Modify: `src/mat139_tutor/unit_registry.py:85-98,254-282`
- Modify: `src/mat139_tutor/app.py:276,295-311`
- Test: `tests/test_mat137_139_curriculum_bank.py` (create)

**Interfaces:**
- Produces:
  - `UnitPackMeta.course: str = ""`
  - `UnitPackMeta.display_order: int = 100`
  - `UnitRegistry.list_units() -> list[dict]` (each dict includes `"course"` and `"display_order"`, builtins sorted by `(meta.display_order, meta.unit_id)`)
  - `GET /api/status` returns `"default_unit_id"` as the first ordered builtin unit ID (fallback `BUILTIN_SERIES_UNIT_ID`), while keeping `"problem_count"` / `"core_count"` for `mat139_series` compatibility.

- [ ] **Step 1: Write the failing test in `tests/test_mat137_139_curriculum_bank.py`**

```python
from pathlib import Path
from mat139_tutor.schemas import UnitPackMeta
from mat139_tutor.unit_registry import UnitRegistry

def test_unit_pack_meta_course_and_display_order_defaults_and_sorting(tmp_path: Path):
    # Legacy pack without course/display_order validates with defaults
    legacy = UnitPackMeta(unit_id="legacy_pack", title="Legacy")
    assert legacy.course == ""
    assert legacy.display_order == 100

    # Builtin units sort by (display_order, unit_id) ahead of imported & custom_intake
    units_dir = tmp_path / "builtin_units"
    for uid, order, course in [("u_late", 60, "MAT137H5"), ("u_early", 10, "MAT139H5")]:
        d = units_dir / uid
        d.mkdir(parents=True)
        (d / "unit.json").write_text(
            UnitPackMeta(unit_id=uid, title=uid, course=course, display_order=order, is_builtin=True).model_dump_json(),
            encoding="utf-8",
        )
        (d / "problems.json").write_text("[]", encoding="utf-8")

    reg = UnitRegistry(tmp_path / "data", builtin_units_dir=units_dir)
    rows = reg.list_units()
    ids = [r["unit_id"] for r in rows]
    assert ids == ["u_early", "mat139_series", "u_late", "custom_intake"]
    assert rows[0]["course"] == "MAT139H5"
    assert rows[0]["display_order"] == 10
    assert rows[1]["course"] == "MAT139H5"
    assert rows[1]["display_order"] == 40
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py -v`
Expected: FAIL (`AttributeError` / unexpected field `course` or `display_order`).

- [ ] **Step 3: Implement `course` and `display_order` in `schemas.py`, `unit_registry.py`, and `app.py`**
  - In `src/mat139_tutor/schemas.py`, add `course: str = ""` and `display_order: int = 100` to `UnitPackMeta`.
  - In `src/mat139_tutor/unit_registry.py`:
    - Update `_series_meta()` to set `title="MAT139 · 4. 无穷级数收敛与发散证明"`, `domain="MAT139H5 · Infinite Series"`, `course="MAT139H5"`, `display_order=40`.
    - Update `_ordered_unit_ids()` to sort all `meta.is_builtin` units by `(meta.display_order, meta.unit_id)`, followed by non-builtin imported units sorted by `(meta.display_order, meta.unit_id)`, followed by `CUSTOM_INTAKE_UNIT_ID`.
    - Include `"course": meta.course` and `"display_order": meta.display_order` in `list_units()`.
  - In `src/mat139_tutor/app.py`:
    - Update FastAPI `title="UTM MAT137H5 / MAT139H5 Proof Studio"`.
    - In `get_status()`, compute `builtin_units = [u for u in registry.list_units() if u["is_builtin"]]` and set `"default_unit_id": builtin_units[0]["unit_id"] if builtin_units else BUILTIN_SERIES_UNIT_ID`. Keep `"problem_count"` and `"core_count"` referencing `series_probs` for backward compatibility, and update `"unit"` to `"UTM MAT137H5 & MAT139H5 Proof-Based Calculus"`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py tests/test_app_api.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/schemas.py src/mat139_tutor/unit_registry.py src/mat139_tutor/app.py tests/test_mat137_139_curriculum_bank.py
git commit -m "feat: add course and display_order metadata to UnitPackMeta and UnitRegistry"
```

---

### Task 2: Author MAT139 Integral Units 1 & 2 (`mat139_darboux` + `mat139_ftc_and_inequalities`)

**Files:**
- Create: `data/units/mat139_darboux/unit.json`
- Create: `data/units/mat139_darboux/primer.json`
- Create: `data/units/mat139_darboux/problems.json`
- Create: `data/units/mat139_ftc_and_inequalities/unit.json`
- Create: `data/units/mat139_ftc_and_inequalities/primer.json`
- Create: `data/units/mat139_ftc_and_inequalities/problems.json`
- Modify: `tests/test_mat137_139_curriculum_bank.py`

**Interfaces:**
- Consumes: `UnitPackMeta(course, display_order)`, `ProofProblem`, `WorkedExample`, `PrerequisiteCard`, `META_SKILL_CATEGORIES`.
- Produces:
  - Reusable helper `_assert_curated_unit_integrity(reg, unit_id, expected_core_count, expected_course, id_prefix)` in `tests/test_mat137_139_curriculum_bank.py`.
  - Builtin units `mat139_darboux` (`display_order=10`, `dar_core_01..06` / `dar_var_01..06`) and `mat139_ftc_and_inequalities` (`display_order=20`, `ftc_core_01..06` / `ftc_var_01..06`).

- [ ] **Step 1: Add failing integrity test for `mat139_darboux` and `mat139_ftc_and_inequalities`**
  - Add `_assert_curated_unit_integrity(...)` verifying:
    - Unit exists, `is_builtin is True`, `course == expected_course`.
    - Exact count: `expected_core_count` core + `expected_core_count` variant, 1-to-1 `paired_core_id`, IDs start with `id_prefix`.
    - Every problem has balanced unescaped `$`, balanced `{}` inside every `$...$` span, `reference_status == "curated"`, `len(mandatory_checks) >= 2`, `len(common_misconceptions) >= 2`, `len(prerequisite_cards) >= 1`, `skill_category in META_SKILL_CATEGORIES`, non-empty `assumptions` & `goal`.
    - Every `core` problem has `len(worked_examples) >= 1`, each with balanced `$`, non-empty `title`/`statement_latex`/`key_idea`/`short_proof`, and `statement_latex` different from both the core and its paired variant.
    - `primer.json` has `definitions` (≥3), `benchmarks` (≥2), `tool_cards` (≥4), `readiness_quiz` (4 questions, valid `correct_index`, non-empty `blindspot_tag`, balanced `$`).
  - Add `test_mat139_darboux_and_ftc_units_integrity()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py::test_mat139_darboux_and_ftc_units_integrity -v`
Expected: FAIL (`mat139_darboux` not found).

- [ ] **Step 3: Author `mat139_darboux` (12 paired problems + primer) and `mat139_ftc_and_inequalities` (12 paired problems + primer)**
  - Follow Spec §5.1 items 1 & 2 exactly for the 6+6 topics in each unit, ensuring rigorous UTM MAT139 proof standards (explicit boundedness/continuity hypotheses, partition definitions, $\varepsilon$-allocations, no skipped steps).

- [ ] **Step 4: Run test to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add data/units/mat139_darboux data/units/mat139_ftc_and_inequalities tests/test_mat137_139_curriculum_bank.py
git commit -m "feat: add MAT139 Darboux integrability and FTC/inequalities proof units"
```

---

### Task 3: Author `mat139_improper_and_taylor` + Enrich `mat139_series_bank.json`

**Files:**
- Create: `data/units/mat139_improper_and_taylor/unit.json`
- Create: `data/units/mat139_improper_and_taylor/primer.json`
- Create: `data/units/mat139_improper_and_taylor/problems.json`
- Modify: `data/mat139_series_bank.json`
- Modify: `tests/test_mat137_139_curriculum_bank.py`

**Interfaces:**
- Consumes: `_assert_curated_unit_integrity(...)` from Task 2.
- Produces:
  - Builtin unit `mat139_improper_and_taylor` (`display_order=30`, `imp_core_01..06` / `imp_var_01..06`).
  - Fully enriched `data/mat139_series_bank.json` (all 24 existing IDs/statements/reference_proofs preserved, enriched with `assumptions`, `goal`, `mandatory_checks`, `proof_methods`, `prerequisite_cards`, `skill_category`, and `worked_examples` on all 12 `ser_core_*`).

- [ ] **Step 1: Add failing tests `test_mat139_improper_taylor_and_enriched_series_integrity()`**
  - Call `_assert_curated_unit_integrity` for `mat139_improper_and_taylor` (6 cores, `imp_`) and `mat139_series` (12 cores, `ser_`).

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py::test_mat139_improper_taylor_and_enriched_series_integrity -v`
Expected: FAIL.

- [ ] **Step 3: Author `mat139_improper_and_taylor` (Spec §5.1 item 3) and enrich all 24 entries in `data/mat139_series_bank.json` (Spec §5.1 item 4)**
  - Keep every `ser_core_01..12` and `ser_var_01..12` `problem_id`, `title`, `latex_statement`, `answer_type`, `valid_strategies`, `reference_proof`, `patch_family` intact while adding the v0.2+ fields and 12 distinct `worked_examples`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py tests/test_schemas_and_bank.py tests/test_polish_minors.py tests/test_qa_regressions.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add data/units/mat139_improper_and_taylor data/mat139_series_bank.json tests/test_mat137_139_curriculum_bank.py
git commit -m "feat: add MAT139 improper integrals/Taylor unit and enrich series bank with worked examples"
```

---

### Task 4: Author MAT137 Differential Units 1–3 (`mat137_logic_and_limits`, `mat137_continuity_and_bounds`, `mat137_derivatives_and_mvt`)

**Files:**
- Create: `data/units/mat137_logic_and_limits/{unit.json,primer.json,problems.json}`
- Create: `data/units/mat137_continuity_and_bounds/{unit.json,primer.json,problems.json}`
- Create: `data/units/mat137_derivatives_and_mvt/{unit.json,primer.json,problems.json}`
- Modify: `tests/test_mat137_139_curriculum_bank.py`

**Interfaces:**
- Consumes: `_assert_curated_unit_integrity(...)` from Task 2.
- Produces:
  - 3 builtin MAT137 units (`display_order` 50, 60, 70; IDs `lim_*`, `con_*`, `der_*`; 36 problems total).

- [ ] **Step 1: Add failing test `test_mat137_all_three_units_integrity_and_global_order()`**
  - Validate all 3 MAT137 units via `_assert_curated_unit_integrity` (6 cores each, `course="MAT137H5"`).
  - Assert all 7 MAT139/MAT137 builtin units appear in exact curriculum order (`mat139_darboux`, `mat139_ftc_and_inequalities`, `mat139_improper_and_taylor`, `mat139_series`, `mat137_logic_and_limits`, `mat137_continuity_and_bounds`, `mat137_derivatives_and_mvt`) with 96 unique problems across them.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py::test_mat137_all_three_units_integrity_and_global_order -v`
Expected: FAIL.

- [ ] **Step 3: Author the 3 MAT137 units following Spec §5.1 items 5, 6, 7**
  - Verify strict quantifier ordering ($\forall\varepsilon>0\;\exists\delta>0$), $\delta=\min\{1,\dots\}$ factor bounds, closed/open interval hypotheses for IVT/EVT/Rolle/MVT, and balanced LaTeX on every field.

- [ ] **Step 4: Run test to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add data/units/mat137_logic_and_limits data/units/mat137_continuity_and_bounds data/units/mat137_derivatives_and_mvt tests/test_mat137_139_curriculum_bank.py
git commit -m "feat: add MAT137 differential calculus proof units (limits, continuity, derivatives/MVT)"
```

---

### Task 5: Upgrade `llm_client.py` & `problem_intake.py` (LaTeX Regex Fix, Draft-Immune Routing, Full MAT137/139 Offline Engine)

**Files:**
- Modify: `src/mat139_tutor/llm_client.py`
- Modify: `src/mat139_tutor/problem_intake.py`
- Modify: `tests/test_mat137_139_curriculum_bank.py`

**Interfaces:**
- Consumes: 7 builtin calculus units.
- Produces:
  - Hardened `_LATEX_CONTROL_CMD_RE` in `parse_json_payload(raw_text: str) -> dict`.
  - Draft-immune `_detect_mock_strategy(user_prompt: str) -> str` covering all 7 series strategies + 9 MAT139/MAT137 calculus proof strategies (`darboux_integrability`, `ftc_antiderivative`, `integral_inequality`, `improper_integral`, `taylor_remainder`, `epsilon_delta`, `continuity_ivt_evt`, `mvt_rolle`, `induction_and_sequence`).
  - Expanded `_infer_mock_domain_and_skill` & offline `generate_similar_problem` support for MAT139/MAT137 integral & differential problems.

- [ ] **Step 1: Write failing tests for LaTeX regex, draft-immune routing, calculus mock patches, and similar problem generation**
  - Test `parse_json_payload` on all 17 cases from Review Focus #3 (`\bigl`, `\boldsymbol`, `\ne`, `\notin`, `\nexists`, `\textstyle`, `\lim_{n \to \infty}`, `\nStep 2`, `\ni.e.`, `\tan example`, `\nTo finish`).
  - Test `_detect_mock_strategy` and `dry-run-generate` across representative problems from ALL 7 units (`dar_core_01`, `ftc_core_01`, `imp_core_01`, `ser_core_05`, `ser_core_12`, `lim_core_01`, `con_core_02`, `der_core_02`) WITH student draft `"I tried direct comparison and Darboux sums first"` — asserting zero hijacking and strategy-appropriate `patch_id`s.
  - Test `POST /api/problems/dar_core_02/similar` and `POST /api/problems/ftc_core_01/similar` return valid calculus similar problems with balanced `$` and ≥2 `mandatory_checks`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py -k "latex or routing or similar" -v`
Expected: FAIL on `\bigl`/`\ne`/`\ni.e.` and draft hijacking.

- [ ] **Step 3: Implement upgrades in `src/mat139_tutor/llm_client.py` and `src/mat139_tutor/problem_intake.py`**
  - Replace `_LATEX_CONTROL_CMD_RE` with the verified precision regex (long commands with `(?![A-Za-z])`, short ambiguous commands `bf|rm|nu|to|tan|ne` gated by math-context lookahead, `not(?=[^A-Za-z])`, no `ni`).
  - Refactor `_detect_mock_strategy` to parse JSON and concatenate ONLY `problem` / `latex_statement` + `reference_proof` + `domain` + `valid_strategies` (excluding `student_draft` and `master_cot`), routing MAT139 integral and MAT137 differential proof categories before generic series fallbacks.
  - Add calculus repair/diff/patch/cloze templates and expand offline strict-judge proof keywords for Darboux/FTC/Improper/Taylor/$\varepsilon$-$\delta$/IVT/EVT/MVT.
  - Update `_infer_mock_domain_and_skill` and mock `similar_problem` / `intake` templates so integral/differential proofs get authentic MAT139/MAT137 domains and similar-problem variations.

- [ ] **Step 4: Run test suite to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py tests/test_qa_regressions.py tests/test_domain_agnostic_engine.py tests/test_problem_intake.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/llm_client.py src/mat139_tutor/problem_intake.py tests/test_mat137_139_curriculum_bank.py
git commit -m "fix: harden LaTeX JSON parser and add MAT137/139 draft-immune calculus mock engine"
```

---

### Task 6: Upgrade Proof Studio UI (`index.html`) for MAT137/MAT139 Proof Workflow

**Files:**
- Modify: `src/mat139_tutor/static/index.html`
- Modify: `tests/test_mat137_139_curriculum_bank.py`

**Interfaces:**
- Consumes: `GET /api/status` (`default_unit_id`), `GET /api/units` (`course`, `display_order`), `ProofProblem.worked_examples`, `assumptions`, `goal`, `mandatory_checks`.
- Produces:
  - Grouped `#unitSelect` (`<optgroup>` by `MAT139H5` / `MAT137H5` / `自由录题与导入`).
  - Dynamic initial unit from `/api/status` `default_unit_id` (URL `?unit=` takes precedence).
  - No-spoiler `renderPrimerExamples()` prioritizing `p.worked_examples` on builtin units.
  - Cursor-inserting Tab 1 **LaTeX 快捷符号栏** (`#latexQuickBar`, `insertLatexSnippet(snippet)`) above `#draftText`.

- [ ] **Step 1: Add failing UI contract test in `tests/test_mat137_139_curriculum_bank.py`**
  - Fetch `GET /` HTML and assert presence of `UTM MAT137 / MAT139`, `optgroup`, `latexQuickBar`, `insertLatexSnippet`, `U(f,P)`, `\\int_a^b`, and `status.default_unit_id` initialization; assert `renderPrimerExamples` checks `worked_examples` for builtin units rather than only `custom_intake`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py -k "ui" -v`
Expected: FAIL.

- [ ] **Step 3: Implement UI updates in `src/mat139_tutor/static/index.html`**
  - Update `<title>` and header brand subtitle/title to reflect `UTM MAT137 / MAT139 · Proof Studio`.
  - Update `populateUnitSelectors()` to render `<optgroup>` buckets (`MAT139H5 · 积分与级数证明`, `MAT137H5 · 微分与极限证明`, `自由录题与导入`) using `u.course`.
  - Update `init()` to read `status.default_unit_id` when no `?unit=` URL override is supplied.
  - Update `renderPrimerExamples()` so when builtin unit core problems have `worked_examples`, Tab 0 displays those worked examples (up to 6 collapsible/clean cards) with a `"去做对应练习题"` button to `p.problem_id`, never spoiling `p.reference_proof`.
  - Add `#latexQuickBar` above `#draftText` inside `#workPanelText` with calculus chips (`\int_a^b`, `U(f,P)`, `L(f,P)`, `\sum_{n=1}^{\infty}`, `\lim_{x \to a}`, `\varepsilon`, `\delta`, `\forall`, `\exists`, `\le`, `\ge`, `\implies`, `\frac{}{}`) calling `insertLatexSnippet(snippet)` which inserts at `selectionStart..selectionEnd`, refocuses, and dispatches `input` so `#draftPreview` & draft event tracking update immediately.

- [ ] **Step 4: Run tests to verify pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_mat137_139_curriculum_bank.py tests/test_examples_and_similar.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/mat139_tutor/static/index.html tests/test_mat137_139_curriculum_bank.py
git commit -m "feat: upgrade Proof Studio UI with MAT137/139 optgroups, no-spoiler worked examples, and LaTeX toolbar"
```

---

### Task 7: Retire `universal_showcase`, Migrate Legacy Tests, Upgrade Reviewer Cheat Sheet & Full Verification

**Files:**
- Delete: `data/units/universal_showcase/unit.json`, `primer.json`, `problems.json`
- Modify: `docs/mat139-reviewer-cheat-sheet.md`
- Modify: `tests/test_universal_schemas_and_registry.py`
- Modify: `tests/test_universal_api_and_ui.py`
- Modify: `tests/test_examples_and_similar.py`
- Modify: `tests/test_domain_agnostic_engine.py` (only if it depends on builtin `universal_showcase` files)

**Interfaces:**
- Consumes: All 7 MAT137/MAT139 builtin units + `custom_intake` + dynamic unit-pack import.
- Produces:
  - Clean 8-unit registry (`7` MAT139/MAT137 builtins + `custom_intake`, zero non-calculus builtins).
  - Updated `docs/mat139-reviewer-cheat-sheet.md` covering MAT139 Integral (Darboux, FTC, Improper, Taylor, Series) + MAT137 Differential ($\varepsilon$-$\delta$, IVT/EVT, Uniform Continuity, Rolle/MVT) zero-fallacy checklists.
  - 100% passing full `pytest` suite + Colab AST preflight + real browser smoke check.

- [ ] **Step 1: Delete `data/units/universal_showcase/`**

- [ ] **Step 2: Run full pytest to identify every legacy reference to `universal_showcase` / `uni_core_01` / `unit_count == 3`**

Run: `.\.venv\Scripts\pytest.exe -q`
Expected: Failures limited strictly to legacy `universal_showcase` assertions.

- [ ] **Step 3: Migrate those legacy test assertions**
  - Update `tests/test_universal_schemas_and_registry.py`, `tests/test_universal_api_and_ui.py`, and `tests/test_examples_and_similar.py` to assert the 7 MAT139/MAT137 builtin units (`unit_count == 8`, `default_unit_id == "mat139_darboux"`, `total_problem_count == 96`, multi-unit filtering using `mat139_darboux` + `mat139_series` + `mat137_logic_and_limits`), while keeping the custom `group_theory_basics` dynamic pack import tests intact (Review Focus #5).
  - Also verify `GET /api/primer` (without `unit_id`) returns `mat139_series` primer cleanly and `GET /api/analytics/metrics` shows `total_students == 0` after read-only browsing.

- [ ] **Step 4: Expand `docs/mat139-reviewer-cheat-sheet.md`**
  - Add concise MAT139 Integral (Darboux, FTC I/II, Improper Integrals, Taylor Remainder) and MAT137 Differential ($\varepsilon$-$\delta$, IVT/EVT, Uniform Continuity, Rolle/MVT) mandatory hypotheses tables and top fallacy traps alongside the existing infinite series section.

- [ ] **Step 5: Run full verification suite**

Run:
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts\verify_colab_notebook.py
```
Expected: All tests PASS (0 failures, 0 skipped), Colab AST verifier prints `OK`.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: retire universal_showcase, migrate tests to MAT137/139 curriculum, and expand reviewer cheat sheet"
```
