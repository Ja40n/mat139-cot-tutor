<p align="right">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

# UTM MAT137 / MAT139 · Proof Studio

A bilingual (**English / 简体中文**) proof-training workbench and controlled A/B experiment platform tailored for **UTM MAT139H5 (Integral Calculus & Infinite Series)** and **UTM MAT137H5 (Differential Calculus & Limits)** — shipping with **7 curated calculus proof units (48 core + 48 transfer variant = 96 proof problems)**, plus free custom problem intake and dynamic unit-pack import for any university mathematics subject.

Instead of handing students a textbook solution that ignores how they actually think, Proof Studio captures a student's genuine draft and hesitation signals across three layers (text/LaTeX quick-insert bar + handwriting canvas with undo & pre-erase snapshots + photo/clipboard OCR), supports both **Google Colab low-VRAM GPU training (T4 16G / L4 24G 4-bit QLoRA + iterative DPO)** and **zero-API BYO-Chat web bridging**, and delivers a complete proof mastery loop: **No-Spoiler Worked Examples → Thinking Diff + If-Then Cognitive Patch → Side-by-Side Think-to-Formal → Transfer Variant Check → Cross-Unit Meta-Skill Patchbook → Controlled A/B Analytics**.

---

## 1. Two Pre-Configured Downloads & Live `EN / 中文` Switcher

Every GitHub Release ([Releases](https://github.com/Ja40n/mat139-cot-tutor/releases)) ships two ready-to-run packages plus the Colab training notebook — both share the exact same bilingual codebase and include a live **`EN / 中文`** toggle in the top bar (also overridable via `?lang=en` or `?lang=zh`):

| Download Package | Default Language | Best For |
| :--- | :---: | :--- |
| `mat139-cot-tutor-v0.4.0-en.zip` | **English (`DEFAULT_LANG=en`)** | UTM MAT137H5 / MAT139H5 students, TAs, and English-first sessions |
| `mat139-cot-tutor-v0.4.0-zh.zip` | **Simplified Chinese (`DEFAULT_LANG=zh`)** | Chinese-speaking learners who want Chinese UI/guides on first launch (with original UTM English problem statements) |
| `train_and_generate_v0.4.0.ipynb` | Bilingual Colab Notebook | Optional T4 / L4 GPU QLoRA + DPO personalization pipeline |

---

## 2. Quick Start (Zero GPU Required Locally)

### Windows (One-Click)

```powershell
# Automatically creates .venv, initializes .env from .env.example, starts the server, and opens the browser
.\start.ps1
```

Optional desktop/project shortcut:

```powershell
.\create_shortcut.ps1
# Or project-only / desktop-only:
.\create_shortcut.ps1 -ProjectOnly
.\create_shortcut.ps1 -DesktopOnly
```

### Manual Launch (Windows / macOS / Linux)

```bash
python -m venv .venv
# Windows: .venv\Scripts\pip install -e ".[dev]"
# macOS/Linux: .venv/bin/pip install -e ".[dev]"

# Windows: .venv\Scripts\python -m mat139_tutor.app
# macOS/Linux: .venv/bin/python -m mat139_tutor.app
# Open http://127.0.0.1:8000 (or http://127.0.0.1:8000/?lang=zh)
```

---

## 3. Built-in Curriculum: 7 Proof Units (96 Problems) + Custom Intake

The top-bar course switcher (`#unitSelect`, grouped by `<optgroup>`, defaulting to `mat139_darboux`) organizes all built-in units cleanly:

- **MAT139H5 · Integral Calculus & Series (4 Units / 60 Problems)**:
  1. `mat139_darboux`: Darboux upper/lower sums, partition refinement, and integrability proofs (6 core + 6 variant = 12)
  2. `mat139_ftc_and_inequalities`: Fundamental Theorem of Calculus (FTC Part 1 & 2), MVT for Integrals, symmetry substitution, IBP reduction, and Cauchy-Schwarz (6 core + 6 variant = 12)
  3. `mat139_improper_and_taylor`: Type I/II improper integrals, interior singularity splits, Taylor Lagrange remainder error bounds, and power series endpoint proofs (6 core + 6 variant = 12)
  4. `mat139_series`: Infinite series convergence & divergence proofs (12 core + 12 variant = 24, complete with assumptions, mandatory checks, and non-spoiling worked examples)
- **MAT137H5 · Differential Calculus & Limits (3 Units / 36 Problems)**:
  5. `mat137_logic_and_limits`: $\varepsilon$-$\delta$ / $\varepsilon$-$N$ limits, Squeeze Theorem, Monotone Convergence Theorem (MCT), and mathematical induction (6 core + 6 variant = 12)
  6. `mat137_continuity_and_bounds`: Continuity, IVT/EVT, uniform continuity proofs & counterexamples, and supremum $\varepsilon$-characterization (6 core + 6 variant = 12)
  7. `mat137_derivatives_and_mvt`: Definition of derivative, IVT + Rolle uniqueness, MVT inequalities, Zero Derivative Theorem connectedness, and Fermat/L'Hôpital guards (6 core + 6 variant = 12)
- **Custom & Imported Packs**:
  - `custom_intake`: Stores user-added proof problems and one-click isomorphic **"Similar Problem"** exercises.
  - Top-right `⋯` menu supports importing custom `.json` / `.zip` unit packs (`POST /api/units/import`).

### Proof-Focused UX Highlights

- **No-Spoiler Worked Examples (Tab 0)**: Every core problem is paired with a dedicated, structurally isomorphic worked example (`worked_examples`) with an expandable concise proof and a one-click **"Practice Paired Problem"** button — never spoiling the actual practice problem's reference proof.
- **Calculus LaTeX Quick-Insert Bar & Mandatory Checks (Tab 1)**: One-click cursor-insert chips (`\int_a^b`, `U(f,P)`, `L(f,P)`, `\sum`, `\lim`, `\varepsilon`, `\delta`, `\forall`, `\exists`, `\le`, `\ge`, `\implies`, `\frac{}{}`) above the draft editor, live KaTeX preview, and collapsible **Assumptions / Goal / Mandatory Checks**.
- **Free Problem Intake & Dual-Critic Safeguard (`+ Add Problem`)**:
  - Paste text/LaTeX or upload/`Ctrl+V` a problem photo (`POST /api/problems/ocr-statement`), or use zero-API **Web AI Import (BYO-Chat)**;
  - Problems without a user-supplied proof undergo an **Adversarial Critic** pass and are marked `ai_generated_unverified` (shown as a non-blocking amber banner in Tab 3 until human-verified in Tab 2 via `PATCH /api/problems/{id}/verify-reference`).

---

## 4. API Modes & Zero-Cost BYO-Chat Bridge

- **Offline Mock Mode (Default, zero setup)**: Works immediately out of the box with a strategy-aware 16-pattern calculus/series mock engine in both English and Chinese.
- **Live API Mode**: Copy `.env.example` to `.env` and set `LLM_API_KEY` (Google AI Studio Gemini OpenAI-compatible endpoint recommended, or OpenAI/DeepSeek/OpenRouter). Set `DEFAULT_LANG=en` or `DEFAULT_LANG=zh` to control the server's default UI language.
- **BYO-Chat Zero-API Bridge (Tab 2 & Intake Modal)**: Copy structured prompts into ChatGPT/Gemini web apps and paste the returned JSON back — zero extra API billing required.

---

## 5. Reviewer Zero-Fallacy Cheat Sheet

Before auditing student or AI reasoning chains in Tab 2, review the comprehensive zero-fallacy checklist:

- English: [docs/mat139-reviewer-cheat-sheet.en.md](docs/mat139-reviewer-cheat-sheet.en.md)
- 简体中文: [docs/mat139-reviewer-cheat-sheet.md](docs/mat139-reviewer-cheat-sheet.md)

---

## 6. End-to-End Controlled Experiment Workflow (1–5 Students)

0. **Worked Examples & Warm-up (Tab 0)**: Study non-spoiling worked examples, review concepts & tool cards, and take the 4-question readiness warm-up quiz (blindspots are silently logged).
1. **3-Layer Practice Capture (Tab 1)**: Draft proofs in text/LaTeX or on the canvas (tracks pauses, deletions, erasures, and open-book `theorem_peek` clicks), then answer concise cued-recall & diagnostic micro-probes.
2. **Generate Teaching Patches**:
   - Quick local demo: `⋯ → Generate Teaching Patches`
   - Full Colab GPU training: `⋯ → Export Data Bundle (.zip)` → run `colab/train_and_generate.ipynb` on T4/L4 → import `teaching_bundle.zip` in Tab 2
   - Zero-API manual bridge: Tab 2 **Web AI Manual Bridge (BYO-Chat)**
3. **Human Zero-Fallacy Audit (Tab 2)**: Review every item against `mandatory_checks`, approve or reject fallacies (HTTP `403` hard-blocks `rejected_fallacy` from student view), assign `Treatment` vs `Control`, and copy blinded student links (`?student=...&unit=...&lang=...&student_view=1`).
4. **Learn & Transfer Variant Check (Tab 3)**: Treatment students see Thinking Diff + If-Then Patch + Two-Column Proof + Active Recall Cloze; Control students see only the standard reference proof. Both solve a paired transfer variant independently and rate alignment (1–5).
5. **Cross-Unit Patchbook & Analytics (Tab 4)**: Filter personal patches by unit and 8 meta-skills (printable 1-page exam sheet), and export controlled A/B experiment metrics as CSV or localized Markdown reports.

---

## 7. Automated Tests & Release Verification

```powershell
# Run full unit, API, curriculum, and bilingual zero-CJK test suite
.\.venv\Scripts\pytest.exe tests/ -v

# Static AST & symbol check for the Colab training notebook
.\.venv\Scripts\python.exe scripts\verify_colab_notebook.py

# Build both EN and ZH release ZIPs + Colab notebook into dist/
.\.venv\Scripts\python.exe scripts\build_release.py 0.4.0
```
