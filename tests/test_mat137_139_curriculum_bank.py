from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from mat139_tutor.app import create_app
from mat139_tutor.llm_client import OfflineMockLLMClient
from mat139_tutor.schemas import META_SKILL_CATEGORIES, UnitPackMeta
from mat139_tutor.unit_registry import UnitRegistry

ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = ROOT / "data" / "mat139_series_bank.json"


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
            UnitPackMeta(
                unit_id=uid,
                title=uid,
                course=course,
                display_order=order,
                is_builtin=True,
            ).model_dump_json(),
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
    assert rows[2]["course"] == "MAT137H5"
    assert rows[2]["display_order"] == 60
