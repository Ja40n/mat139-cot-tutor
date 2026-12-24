from __future__ import annotations

import copy
import json
import re
import zipfile
from pathlib import Path

from pydantic import ValidationError

from mat139_tutor.schemas import ProofProblem, UnitPack, UnitPackMeta
from mat139_tutor.storage import MAX_ZIP_ENTRY_BYTES, _atomic_write_text

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

BUILTIN_SERIES_UNIT_ID = "mat139_series"
CUSTOM_INTAKE_UNIT_ID = "custom_intake"
RESERVED_UNIT_IDS = frozenset({BUILTIN_SERIES_UNIT_ID, CUSTOM_INTAKE_UNIT_ID, "all"})

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = DEFAULT_ROOT / "data"
DEFAULT_BANK_PATH = DEFAULT_DATA_DIR / "mat139_series_bank.json"
DEFAULT_PRIMER_PATH = DEFAULT_DATA_DIR / "mat139_primer.json"
DEFAULT_BUILTIN_UNITS_DIR = DEFAULT_DATA_DIR / "units"


class UnitValidationError(ValueError):
    """Raised when a unit pack or custom problem fails schema or security validation."""


def _validate_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise UnitValidationError(
            f"Invalid {label}: {value!r} (must match ^[A-Za-z0-9_-]{{1,64}}$)"
        )


def _count_unescaped_dollars(text: str) -> int:
    count = 0
    backslashes = 0
    for ch in text:
        if ch == "\\":
            backslashes += 1
            continue
        if ch == "$" and backslashes % 2 == 0:
            count += 1
        backslashes = 0
    return count


def _check_dollar_balance(text: str, field_name: str, problem_id: str) -> None:
    if _count_unescaped_dollars(text) % 2 != 0:
        raise UnitValidationError(
            f"Unbalanced '$' math delimiter in {problem_id}.{field_name}"
        )


def _custom_intake_meta() -> UnitPackMeta:
    return UnitPackMeta(
        unit_id=CUSTOM_INTAKE_UNIT_ID,
        title="自由录题库（任意数学证明题）",
        title_en="Custom Problems (Any Math Proof)",
        domain="All Mathematical Proofs",
        description="用户自由录入的任意数学证明题及其同构变式题库",
        description_en="User-submitted proof problems and auto-paired isomorphic transfer variants",
        default_checks=[
            "明确量词顺序与变量依赖关系",
            "显式核验所用定理或引理的全部硬前提",
            "结论与题设目标严格对齐",
        ],
        default_checks_en=[
            "Verify quantifier order and variable dependencies explicitly",
            "Check every mandatory hypothesis of any cited theorem or lemma",
            "Align the final conclusion rigorously with the target goal",
        ],
        is_builtin=False,
    )


def _custom_intake_primer(lang: str = "zh") -> dict:
    if (lang or "").lower().startswith("en"):
        return {
            "unit_id": CUSTOM_INTAKE_UNIT_ID,
            "title": "Custom Problems: Universal Proof Primer",
            "subtitle": "General proof checklist across mathematical domains (definitions, quantifiers, hypotheses, counterexamples)",
            "definitions": [],
            "benchmarks": [],
            "tool_cards": [],
            "readiness_quiz": [],
        }
    return {
        "unit_id": CUSTOM_INTAKE_UNIT_ID,
        "title": "自由录题库：通用证明起跑线",
        "subtitle": "适用于任意数学领域的证明结构检查清单（定义、量词、前提、反例）",
        "definitions": [],
        "benchmarks": [],
        "tool_cards": [],
        "readiness_quiz": [],
    }


def _series_meta() -> UnitPackMeta:
    return UnitPackMeta(
        unit_id=BUILTIN_SERIES_UNIT_ID,
        title="MAT139 · 4. 无穷级数收敛与发散证明",
        title_en="MAT139 · 4. Infinite Series Convergence Proofs",
        domain="MAT139H5 · Infinite Series",
        description="内置无穷级数收敛与发散核心题库与配对变式题",
        description_en="Curated core and paired variant proof problems on infinite series convergence and divergence",
        default_checks=[
            "使用比较或积分判别法前显式核验正项/非负性/单调递减",
            "显式指出基准级数收敛或发散依据（如 p-级数或几何级数参数）",
            "避免将 lim a_n = 0 误作收敛充分条件",
        ],
        default_checks_en=[
            "Verify positivity, non-negativity, continuity, or monotonicity before Comparison / Integral / AST",
            "State the benchmark p-series or geometric series parameter explicitly",
            "Never treat lim a_n = 0 as sufficient for convergence",
        ],
        is_builtin=True,
        course="MAT139H5",
        display_order=40,
    )


class UnitRegistry:
    """Multi-unit registry managing builtin packs, imported packs, and custom intake problems."""

    def __init__(
        self,
        data_dir: Path,
        *,
        default_bank_path: Path | None = None,
        default_primer_path: Path | None = None,
        builtin_units_dir: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.default_bank_path = (
            Path(default_bank_path) if default_bank_path is not None else DEFAULT_BANK_PATH
        )
        self.default_primer_path = (
            Path(default_primer_path) if default_primer_path is not None else DEFAULT_PRIMER_PATH
        )
        self.builtin_units_dir = (
            Path(builtin_units_dir) if builtin_units_dir is not None else DEFAULT_BUILTIN_UNITS_DIR
        )
        self.custom_units_dir = self.data_dir / "units"
        self.custom_bank_path = self.data_dir / "custom_problems" / "custom_bank.json"

        self._units: dict[str, UnitPackMeta] = {}
        self._primers: dict[str, dict] = {}
        self._primers_en: dict[str, dict] = {}
        self._problems_by_unit: dict[str, list[ProofProblem]] = {}
        self._problem_index: dict[str, ProofProblem] = {}

        self._load_all()

    def _register_unit(
        self,
        meta: UnitPackMeta,
        primer: dict,
        problems: list[ProofProblem],
        primer_en: dict | None = None,
    ) -> None:
        uid = meta.unit_id
        old_problems = self._problems_by_unit.get(uid, [])
        for old in old_problems:
            if self._problem_index.get(old.problem_id) is old:
                del self._problem_index[old.problem_id]

        self._units[uid] = meta
        self._primers[uid] = copy.deepcopy(primer)
        if primer_en is not None:
            self._primers_en[uid] = copy.deepcopy(primer_en)
        self._problems_by_unit[uid] = list(problems)
        for prob in self._problems_by_unit[uid]:
            self._problem_index[prob.problem_id] = prob

    def _ensure_unique_problem_id(
        self,
        problem_id: str,
        seen_ids: set[str],
        source_desc: str,
    ) -> None:
        if problem_id in seen_ids:
            raise UnitValidationError(
                f"Duplicate problem_id {problem_id!r} in {source_desc}"
            )
        existing = self._problem_index.get(problem_id)
        if existing is not None:
            raise UnitValidationError(
                f"problem_id {problem_id!r} in {source_desc} conflicts with existing unit {existing.unit_id!r}"
            )
        seen_ids.add(problem_id)

    def _load_all(self) -> None:
        # 1. Builtin MAT139 series unit
        series_problems: list[ProofProblem] = []
        if self.default_bank_path.exists():
            raw_bank = json.loads(self.default_bank_path.read_text(encoding="utf-8"))
            series_problems = [ProofProblem.model_validate(item) for item in raw_bank]
        series_primer: dict = {}
        if self.default_primer_path.exists():
            series_primer = json.loads(self.default_primer_path.read_text(encoding="utf-8"))
        series_primer_en_path = self.default_primer_path.with_name(
            f"{self.default_primer_path.stem}.en.json"
        )
        series_primer_en = (
            json.loads(series_primer_en_path.read_text(encoding="utf-8"))
            if series_primer_en_path.exists()
            else None
        )
        self._register_unit(_series_meta(), series_primer, series_problems, primer_en=series_primer_en)

        # 2. Scan builtin units first, then imported custom units (deduped by resolved directory)
        loaded_dirs: set[Path] = set()
        self._scan_units_dir(self.builtin_units_dir, is_builtin=True, loaded_dirs=loaded_dirs)
        self._scan_units_dir(self.custom_units_dir, is_builtin=False, loaded_dirs=loaded_dirs)

        # 3. Always expose custom_intake unit (never creates directories on read)
        custom_problems: list[ProofProblem] = []
        if self.custom_bank_path.exists():
            raw_custom = json.loads(self.custom_bank_path.read_text(encoding="utf-8"))
            seen_custom_ids: set[str] = set()
            for item in raw_custom:
                prob = ProofProblem.model_validate(item)
                self._ensure_unique_problem_id(
                    prob.problem_id, seen_custom_ids, f"custom bank {self.custom_bank_path}"
                )
                custom_problems.append(
                    prob.model_copy(
                        update={
                            "unit_id": CUSTOM_INTAKE_UNIT_ID,
                            "source": "custom_intake",
                        }
                    )
                )
        self._register_unit(_custom_intake_meta(), _custom_intake_primer(), custom_problems)

    def _scan_units_dir(
        self,
        units_dir: Path,
        *,
        is_builtin: bool,
        loaded_dirs: set[Path],
    ) -> None:
        if not units_dir.exists() or not units_dir.is_dir():
            return
        for entry in sorted(units_dir.iterdir()):
            if not entry.is_dir():
                continue
            resolved = entry.resolve()
            if resolved in loaded_dirs:
                continue
            unit_file = entry / "unit.json"
            problems_file = entry / "problems.json"
            if not (unit_file.is_file() and problems_file.is_file()):
                continue
            if not _ID_RE.fullmatch(entry.name):
                continue

            raw_meta = json.loads(unit_file.read_text(encoding="utf-8"))
            meta = UnitPackMeta.model_validate(raw_meta).model_copy(update={"is_builtin": is_builtin})
            if (
                not _ID_RE.fullmatch(meta.unit_id)
                or meta.unit_id != entry.name
                or meta.unit_id in RESERVED_UNIT_IDS
                or meta.unit_id in self._units
            ):
                continue
            primer_file = entry / "primer.json"
            primer = json.loads(primer_file.read_text(encoding="utf-8")) if primer_file.is_file() else {}
            primer_en_file = entry / "primer.en.json"
            primer_en = (
                json.loads(primer_en_file.read_text(encoding="utf-8"))
                if primer_en_file.is_file()
                else None
            )
            raw_problems = json.loads(problems_file.read_text(encoding="utf-8"))
            source_label = "builtin" if is_builtin else "imported_pack"
            problems: list[ProofProblem] = []
            seen_unit_ids: set[str] = set()
            for raw_p in raw_problems:
                data = dict(raw_p)
                data["unit_id"] = meta.unit_id
                data["source"] = source_label
                if not data.get("domain"):
                    data["domain"] = meta.domain
                prob = ProofProblem.model_validate(data)
                self._ensure_unique_problem_id(
                    prob.problem_id, seen_unit_ids, f"unit {meta.unit_id!r}"
                )
                problems.append(prob)

            self._register_unit(meta, primer, problems, primer_en=primer_en)
            loaded_dirs.add(resolved)

    def _ordered_unit_ids(self) -> list[str]:
        builtins = sorted(
            (uid for uid, meta in self._units.items() if meta.is_builtin),
            key=lambda uid: (self._units[uid].display_order, uid),
        )
        imported = sorted(
            (
                uid
                for uid, meta in self._units.items()
                if not meta.is_builtin and uid != CUSTOM_INTAKE_UNIT_ID
            ),
            key=lambda uid: (self._units[uid].display_order, uid),
        )
        ordered = [*builtins, *imported, CUSTOM_INTAKE_UNIT_ID]
        return [uid for uid in ordered if uid in self._units]

    def list_units(self, lang: str | None = None) -> list[dict]:
        use_en = bool(lang and lang.strip().lower().startswith("en"))
        rows: list[dict] = []
        for uid in self._ordered_unit_ids():
            meta = self._units[uid]
            probs = self._problems_by_unit.get(uid, [])
            resolved_title = (meta.title_en or meta.title) if use_en else meta.title
            resolved_desc = (meta.description_en or meta.description) if use_en else meta.description
            rows.append(
                {
                    "unit_id": meta.unit_id,
                    "title": resolved_title,
                    "title_en": meta.title_en or meta.title,
                    "title_zh": meta.title,
                    "domain": meta.domain,
                    "description": resolved_desc,
                    "description_en": meta.description_en or meta.description,
                    "description_zh": meta.description,
                    "is_builtin": meta.is_builtin,
                    "course": meta.course,
                    "display_order": meta.display_order,
                    "problem_count": len(probs),
                    "core_count": sum(1 for p in probs if p.role == "core"),
                }
            )
        return rows

    def get_unit_meta(self, unit_id: str) -> UnitPackMeta | None:
        meta = self._units.get(unit_id)
        return meta.model_copy(deep=True) if meta is not None else None

    def get_primer(self, unit_id: str, lang: str = "zh") -> dict:
        if unit_id not in self._units:
            raise KeyError(f"Unknown unit_id: {unit_id!r}")
        if unit_id == CUSTOM_INTAKE_UNIT_ID:
            return _custom_intake_primer(lang=lang)
        if (lang or "").strip().lower().startswith("en"):
            en_primer = self._primers_en.get(unit_id)
            if en_primer:
                return copy.deepcopy(en_primer)
        return copy.deepcopy(self._primers.get(unit_id, {}))

    def list_problems(self, unit_id: str | None = None) -> list[ProofProblem]:
        if unit_id is None or unit_id == "all":
            all_probs: list[ProofProblem] = []
            for uid in self._ordered_unit_ids():
                all_probs.extend(self._problems_by_unit.get(uid, []))
            return all_probs
        if unit_id not in self._units:
            return []
        return list(self._problems_by_unit.get(unit_id, []))

    def get_problem(self, problem_id: str) -> ProofProblem | None:
        return self._problem_index.get(problem_id)

    def get_variant_for_core(self, core_problem_id: str) -> ProofProblem | None:
        for prob in self._problem_index.values():
            if prob.role == "variant" and prob.paired_core_id == core_problem_id:
                return prob
        return None

    def add_custom_problem_pair(
        self,
        core: ProofProblem,
        variant: ProofProblem,
    ) -> tuple[ProofProblem, ProofProblem]:
        _validate_id(core.problem_id, "problem_id")
        _validate_id(variant.problem_id, "problem_id")
        if core.problem_id == variant.problem_id:
            raise UnitValidationError(f"Duplicate problem_id in custom pair: {core.problem_id!r}")
        if core.problem_id in self._problem_index:
            raise UnitValidationError(f"Problem ID already exists: {core.problem_id!r}")
        if variant.problem_id in self._problem_index:
            raise UnitValidationError(f"Problem ID already exists: {variant.problem_id!r}")
        if core.role != "core":
            raise UnitValidationError(f"Expected core problem role='core', got {core.role!r}")
        if variant.role != "variant":
            raise UnitValidationError(
                f"Expected variant problem role='variant', got {variant.role!r}"
            )
        if variant.paired_core_id is not None and variant.paired_core_id != core.problem_id:
            raise UnitValidationError(
                f"Variant paired_core_id {variant.paired_core_id!r} does not match core {core.problem_id!r}"
            )
        _check_dollar_balance(core.latex_statement, "latex_statement", core.problem_id)
        _check_dollar_balance(core.reference_proof, "reference_proof", core.problem_id)
        _check_dollar_balance(variant.latex_statement, "latex_statement", variant.problem_id)
        _check_dollar_balance(variant.reference_proof, "reference_proof", variant.problem_id)

        saved_core = core.model_copy(
            update={
                "unit_id": CUSTOM_INTAKE_UNIT_ID,
                "source": "custom_intake",
                "paired_core_id": None,
            }
        )
        saved_variant = variant.model_copy(
            update={
                "unit_id": CUSTOM_INTAKE_UNIT_ID,
                "source": "custom_intake",
                "paired_core_id": saved_core.problem_id,
            }
        )

        updated_list = [*self._problems_by_unit.get(CUSTOM_INTAKE_UNIT_ID, []), saved_core, saved_variant]
        _atomic_write_text(
            self.custom_bank_path,
            json.dumps([p.model_dump() for p in updated_list], ensure_ascii=False, indent=2),
        )
        self._problems_by_unit[CUSTOM_INTAKE_UNIT_ID] = updated_list
        self._problem_index[saved_core.problem_id] = saved_core
        self._problem_index[saved_variant.problem_id] = saved_variant
        return saved_core, saved_variant

    def verify_or_update_reference(
        self,
        problem_id: str,
        *,
        reference_proof: str | None = None,
        mandatory_checks: list[str] | None = None,
        reference_status: str = "ai_verified_by_human",
    ) -> ProofProblem:
        existing = self._problem_index.get(problem_id)
        if existing is None:
            raise KeyError(f"Unknown problem_id: {problem_id!r}")

        unit_id = existing.unit_id
        meta = self._units.get(unit_id)
        if meta is None or meta.is_builtin:
            raise UnitValidationError(
                f"Cannot modify builtin problem {problem_id!r} in unit {unit_id!r}"
            )

        updates: dict = {"reference_status": reference_status}
        if reference_proof is not None:
            if reference_proof:
                _check_dollar_balance(reference_proof, "reference_proof", problem_id)
            updates["reference_proof"] = reference_proof
        if mandatory_checks is not None:
            updates["mandatory_checks"] = list(mandatory_checks)
        if reference_status in ("ai_verified_by_human", "user_provided", "curated"):
            updates["critic_warnings"] = []

        try:
            updated = ProofProblem.model_validate({**existing.model_dump(), **updates})
        except ValidationError as exc:
            raise UnitValidationError(f"Invalid reference update for {problem_id!r}: {exc}") from exc

        updated_list = [
            updated if p.problem_id == problem_id else p
            for p in self._problems_by_unit.get(unit_id, [])
        ]
        target_path = (
            self.custom_bank_path
            if unit_id == CUSTOM_INTAKE_UNIT_ID
            else self.custom_units_dir / unit_id / "problems.json"
        )
        _atomic_write_text(
            target_path,
            json.dumps([p.model_dump() for p in updated_list], ensure_ascii=False, indent=2),
        )
        self._problems_by_unit[unit_id] = updated_list
        self._problem_index[problem_id] = updated
        return updated

    def import_unit_pack_json(self, raw_payload: dict) -> UnitPackMeta:
        if not isinstance(raw_payload, dict):
            raise UnitValidationError("Unit pack payload must be a JSON object")

        raw_meta = raw_payload.get("meta")
        raw_primer = raw_payload.get("primer", {})
        raw_problems = raw_payload.get("problems", [])
        if not isinstance(raw_meta, dict):
            raise UnitValidationError("Unit pack missing required 'meta' object")
        if not isinstance(raw_primer, dict):
            raise UnitValidationError("Unit pack 'primer' must be a JSON object")
        if not isinstance(raw_problems, list):
            raise UnitValidationError("Unit pack 'problems' must be a JSON list")

        try:
            meta = UnitPackMeta.model_validate(raw_meta).model_copy(update={"is_builtin": False})
        except ValidationError as exc:
            raise UnitValidationError(f"Invalid unit pack metadata: {exc}") from exc

        unit_id = meta.unit_id
        _validate_id(unit_id, "unit_id")
        if unit_id in RESERVED_UNIT_IDS:
            raise UnitValidationError(f"Cannot overwrite reserved unit_id: {unit_id!r}")
        existing_meta = self._units.get(unit_id)
        if existing_meta is not None and existing_meta.is_builtin:
            raise UnitValidationError(f"Cannot overwrite builtin unit_id: {unit_id!r}")

        normalized_problems: list[ProofProblem] = []
        seen_ids: set[str] = set()
        for idx, raw_p in enumerate(raw_problems):
            if not isinstance(raw_p, dict):
                raise UnitValidationError(f"Problem at index {idx} must be a JSON object")
            data = dict(raw_p)
            data["unit_id"] = unit_id
            data["source"] = "imported_pack"
            if not data.get("domain"):
                data["domain"] = meta.domain
            try:
                prob = ProofProblem.model_validate(data)
            except ValidationError as exc:
                raise UnitValidationError(f"Invalid problem at index {idx}: {exc}") from exc

            _validate_id(prob.problem_id, "problem_id")
            if prob.problem_id in seen_ids:
                raise UnitValidationError(f"Duplicate problem_id in unit pack: {prob.problem_id!r}")
            existing_prob = self._problem_index.get(prob.problem_id)
            if existing_prob is not None and existing_prob.unit_id != unit_id:
                raise UnitValidationError(
                    f"problem_id {prob.problem_id!r} conflicts with existing unit {existing_prob.unit_id!r}"
                )
            _check_dollar_balance(prob.latex_statement, "latex_statement", prob.problem_id)
            _check_dollar_balance(prob.reference_proof, "reference_proof", prob.problem_id)

            seen_ids.add(prob.problem_id)
            normalized_problems.append(prob)

        # Validate complete UnitPack contract before writing
        try:
            pack = UnitPack(meta=meta, primer=raw_primer, problems=normalized_problems)
        except ValidationError as exc:
            raise UnitValidationError(f"Invalid unit pack: {exc}") from exc

        units_root = self.custom_units_dir.resolve()
        target_dir = (self.custom_units_dir / unit_id).resolve()
        if target_dir.parent != units_root:
            raise UnitValidationError(f"Invalid target directory for unit_id: {unit_id!r}")

        _atomic_write_text(target_dir / "unit.json", pack.meta.model_dump_json(indent=2))
        _atomic_write_text(
            target_dir / "primer.json",
            json.dumps(pack.primer, ensure_ascii=False, indent=2),
        )
        _atomic_write_text(
            target_dir / "problems.json",
            json.dumps([p.model_dump() for p in pack.problems], ensure_ascii=False, indent=2),
        )

        self._register_unit(pack.meta, pack.primer, pack.problems)
        return pack.meta.model_copy(deep=True)

    def _safe_read_zip_member(self, zf: zipfile.ZipFile, name: str) -> bytes:
        info = zf.getinfo(name)
        if info.file_size > MAX_ZIP_ENTRY_BYTES:
            raise UnitValidationError(
                f"ZIP entry {name!r} exceeds size limit ({MAX_ZIP_ENTRY_BYTES} bytes)"
            )
        with zf.open(name, "r") as fp:
            data = fp.read(MAX_ZIP_ENTRY_BYTES + 1)
        if len(data) > MAX_ZIP_ENTRY_BYTES:
            raise UnitValidationError(f"ZIP entry {name!r} decompressed size exceeds limit")
        return data

    def import_unit_pack_zip(self, zip_path: Path) -> UnitPackMeta:
        path = Path(zip_path)
        if not path.exists() or not zipfile.is_zipfile(path):
            raise UnitValidationError(f"Corrupt or missing ZIP unit pack: {path}")

        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if not {"unit.json", "problems.json"}.issubset(names):
                    raise UnitValidationError(
                        "ZIP unit pack missing required unit.json or problems.json"
                    )
                raw_meta = json.loads(
                    self._safe_read_zip_member(zf, "unit.json").decode("utf-8")
                )
                raw_problems = json.loads(
                    self._safe_read_zip_member(zf, "problems.json").decode("utf-8")
                )
                raw_primer = (
                    json.loads(self._safe_read_zip_member(zf, "primer.json").decode("utf-8"))
                    if "primer.json" in names
                    else {}
                )
        except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UnitValidationError(f"Failed to read unit pack ZIP: {exc}") from exc

        return self.import_unit_pack_json(
            {"meta": raw_meta, "primer": raw_primer, "problems": raw_problems}
        )

    def export_unit_pack_json(self, unit_id: str) -> dict:
        if unit_id not in self._units:
            raise KeyError(f"Unknown unit_id: {unit_id!r}")
        return {
            "meta": self._units[unit_id].model_dump(),
            "primer": self.get_primer(unit_id),
            "problems": [p.model_dump() for p in self._problems_by_unit.get(unit_id, [])],
        }
