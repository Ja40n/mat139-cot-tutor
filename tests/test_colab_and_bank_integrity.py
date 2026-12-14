import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"
CHEAT_SHEET_PATH = ROOT / "docs" / "mat139-reviewer-cheat-sheet.md"
START_PS1_PATH = ROOT / "start.ps1"


def _load_verify_notebook():
    spec = importlib.util.spec_from_file_location(
        "verify_colab_notebook", ROOT / "scripts" / "verify_colab_notebook.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.verify_notebook


def _has_balanced_delimiters(text: str) -> bool:
    stack: list[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    for ch in text:
        if ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0


def test_colab_notebook_passes_ast_and_symbol_preflight():
    verify_notebook = _load_verify_notebook()
    errors = verify_notebook()
    assert errors == []


def test_all_24_bank_latex_statements_have_balanced_delimiters_and_unique_ids():
    raw = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    ids = [p["problem_id"] for p in raw]
    assert len(ids) == len(set(ids)) == 24
    for prob in raw:
        assert _has_balanced_delimiters(prob["latex_statement"]), (
            f"Unbalanced LaTeX in {prob['problem_id']}: {prob['latex_statement']}"
        )
        assert len(prob["reference_proof"].strip()) >= 40
        assert len(prob["common_misconceptions"]) >= 2


def test_reviewer_cheat_sheet_and_windows_launcher_exist():
    sheet = CHEAT_SHEET_PATH.read_text(encoding="utf-8")
    assert "MAT139H5" in sheet
    assert "10 大" in sheet
    launcher = START_PS1_PATH.read_text(encoding="utf-8")
    assert "mat139_tutor.app" in launcher
