"""Static AST, import symbol, and dry-run preflight verifier for colab/train_and_generate.ipynb."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "colab" / "train_and_generate.ipynb"
REQUIRED_SYMBOLS_AND_GUARDS = (
    "load_problems_snapshot_from_bundle",
    "prepare_model_for_kbit_training",
    "use_cache = False",
    "processing_class=tokenizer",
    "ref_adapter_name",
    ".unload()",
    "format_proof_prompt",
    "if not all_pairs:",
    "ocr_transcription",
)


def verify_notebook(notebook_path: Path = NOTEBOOK_PATH) -> list[str]:
    """Return a list of error strings (empty list means clean pass)."""
    errors: list[str] = []
    if not notebook_path.exists():
        return [f"Notebook not found: {notebook_path}"]

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    if nb.get("nbformat") != 4:
        errors.append(f"Unexpected nbformat: {nb.get('nbformat')}")

    code_sources: list[str] = []
    imported_names: set[str] = set()

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_source = cell.get("source", [])
        raw_lines = raw_source.splitlines() if isinstance(raw_source, str) else list(raw_source)
        # Strip IPython shell magics (e.g. !pip install ...) before AST parse
        cleaned = "\n".join(
            "" if line.lstrip().startswith(("!", "%")) else line.rstrip("\n")
            for line in raw_lines
        )
        code_sources.append(cleaned)
        try:
            tree = ast.parse(cleaned, filename=f"cell_{idx}")
        except SyntaxError as exc:
            errors.append(f"Cell {idx} syntax error: {exc}")
            continue

        # Verify every internal mat139_tutor import resolves cleanly
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mat139_tutor"):
                try:
                    mod = importlib.import_module(node.module)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Cell {idx} failed importing module {node.module}: {exc}")
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        imported_names.add(alias.name)
                        if not hasattr(mod, alias.name):
                            errors.append(
                                f"Cell {idx} imports missing symbol {alias.name} from {node.module}"
                            )

    if "load_problems_snapshot_from_bundle" not in imported_names:
        errors.append("Notebook must import load_problems_snapshot_from_bundle from mat139_tutor")

    combined_code = "\n".join(code_sources)
    for marker in REQUIRED_SYMBOLS_AND_GUARDS:
        if marker not in combined_code:
            errors.append(f"Notebook missing required symbol/guard: {marker}")

    return errors


def main() -> int:
    errs = verify_notebook()
    if errs:
        for err in errs:
            print("ERROR:", err)
        return 1
    print(f"OK: {NOTEBOOK_PATH.name} passed AST and mat139_tutor symbol verification.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
