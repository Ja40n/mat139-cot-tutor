from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from pydantic import ValidationError

from mat139_tutor.schemas import (
    AlignmentRating,
    AuditDecision,
    ProofProblem,
    RawTrace,
    ReadinessAttempt,
    StudentBundleManifest,
    StudentConfig,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    VariantSubmission,
)

_STUDENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_ZIP_ENTRY_BYTES = 10 * 1024 * 1024  # 10 MB per extracted member


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class BundleValidationError(ValueError):
    """Raised when an imported bundle ZIP is corrupt, incomplete, or mismatched."""


class StudentStorage:
    """Per-student isolated JSON & ZIP storage manager with strict read/write separation."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.students_root = self.base_dir / "students"

    def _validate_student_id(self, student_id: str) -> None:
        if not _STUDENT_ID_RE.match(student_id):
            raise ValueError(f"Invalid student_id: {student_id!r}")

    def _student_dir(self, student_id: str, *, create: bool = False) -> Path:
        self._validate_student_id(student_id)
        student_dir = self.students_root / student_id
        if create:
            student_dir.mkdir(parents=True, exist_ok=True)
        return student_dir

    def _traces_dir(self, student_id: str, *, create: bool = False) -> Path:
        path = self._student_dir(student_id, create=create) / "traces"
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def save_trace(self, student_id: str, trace: RawTrace) -> Path:
        if trace.student_id != student_id:
            raise ValueError(
                f"Trace student_id {trace.student_id!r} does not match target {student_id!r}"
            )
        if not _STUDENT_ID_RE.match(trace.trace_id):
            raise ValueError(f"Invalid trace_id: {trace.trace_id!r}")
        target = self._traces_dir(student_id, create=True) / f"{trace.trace_id}.json"
        target.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        return target

    def list_traces(self, student_id: str) -> list[RawTrace]:
        traces_dir = self._traces_dir(student_id, create=False)
        if not traces_dir.exists():
            return []
        return [
            RawTrace.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(traces_dir.glob("*.json"))
        ]

    def save_profile(self, student_id: str, profile: StudentProfile) -> Path:
        if profile.student_id != student_id:
            raise ValueError(
                f"Profile student_id {profile.student_id!r} does not match target {student_id!r}"
            )
        target = self._student_dir(student_id, create=True) / "student_profile.json"
        target.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        return target

    def load_profile(self, student_id: str) -> StudentProfile | None:
        target = self._student_dir(student_id, create=False) / "student_profile.json"
        if not target.exists():
            return None
        return StudentProfile.model_validate_json(target.read_text(encoding="utf-8"))

    def _readiness_filename(self, unit_id: str) -> str:
        if unit_id == "mat139_series":
            return "readiness.json"
        if not isinstance(unit_id, str) or not _STUDENT_ID_RE.fullmatch(unit_id):
            raise ValueError(f"Invalid unit_id: {unit_id!r}")
        return f"readiness_{unit_id}.json"

    def export_student_bundle(
        self,
        student_id: str,
        out_zip: Path,
        *,
        problems_snapshot: list[ProofProblem] | None = None,
        unit_id: str | None = None,
    ) -> Path:
        traces = self.list_traces(student_id)
        if unit_id is not None:
            # Validate unit_id before reading readiness or filtering traces
            self._readiness_filename(unit_id)
            if problems_snapshot is not None:
                allowed_ids = {p.problem_id for p in problems_snapshot if p.unit_id == unit_id}
                traces = [t for t in traces if t.problem_id in allowed_ids]

        profile = self.load_profile(student_id) or StudentProfile(
            student_id=student_id,
            sample_count=len(traces),
        )
        included_problem_ids = (
            [p.problem_id for p in problems_snapshot] if problems_snapshot is not None else []
        )
        manifest = StudentBundleManifest(
            student_id=student_id,
            trace_count=len(traces),
            included_problem_ids=included_problem_ids,
        )

        readiness_unit = unit_id or "mat139_series"
        readiness = self.load_readiness_attempt(student_id, unit_id=readiness_unit)

        out_path = Path(out_zip)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest.model_dump_json(indent=2))
            zf.writestr(
                "traces.json",
                json.dumps([t.model_dump() for t in traces], ensure_ascii=False, indent=2),
            )
            zf.writestr("student_profile.json", profile.model_dump_json(indent=2))
            if readiness is not None:
                zf.writestr("readiness.json", readiness.model_dump_json(indent=2))
            if problems_snapshot is not None:
                zf.writestr(
                    "problems_snapshot.json",
                    json.dumps(
                        [p.model_dump() for p in problems_snapshot],
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
        return out_path

    def _safe_read_zip_member(self, zf: zipfile.ZipFile, name: str) -> bytes:
        info = zf.getinfo(name)
        if info.file_size > MAX_ZIP_ENTRY_BYTES:
            raise BundleValidationError(f"ZIP entry {name!r} exceeds size limit ({MAX_ZIP_ENTRY_BYTES} bytes)")
        with zf.open(name, "r") as fp:
            data = fp.read(MAX_ZIP_ENTRY_BYTES + 1)
        if len(data) > MAX_ZIP_ENTRY_BYTES:
            raise BundleValidationError(f"ZIP entry {name!r} decompressed size exceeds limit")
        return data

    def import_teaching_bundle(
        self,
        student_id: str,
        bundle_zip: Path,
        *,
        replace_all: bool = False,
    ) -> list[TeachingItem]:
        self._validate_student_id(student_id)
        zip_path = Path(bundle_zip)
        if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
            raise BundleValidationError(f"Corrupt or missing ZIP bundle: {zip_path}")

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                if not {"manifest.json", "teaching_items.json"}.issubset(names):
                    raise BundleValidationError(
                        "ZIP bundle missing required manifest.json or teaching_items.json"
                    )
                manifest = TeachingBundleManifest.model_validate_json(
                    self._safe_read_zip_member(zf, "manifest.json").decode("utf-8")
                )
                if manifest.student_id != student_id:
                    raise BundleValidationError(
                        f"Bundle student_id {manifest.student_id!r} does not match target {student_id!r}"
                    )
                raw_items = json.loads(
                    self._safe_read_zip_member(zf, "teaching_items.json").decode("utf-8")
                )
                if not isinstance(raw_items, list):
                    raise BundleValidationError("teaching_items.json must contain a JSON list")
                items = [TeachingItem.model_validate(item) for item in raw_items]
                if manifest.item_count != len(items):
                    raise BundleValidationError(
                        f"Bundle manifest item_count ({manifest.item_count}) does not match "
                        f"actual teaching_items count ({len(items)})"
                    )
                seen_ids: set[str] = set()
                for item in items:
                    iid = item.item_id.strip()
                    if not iid or len(iid) > 128 or "/" in iid or "\\" in iid:
                        raise BundleValidationError(f"Invalid item_id in bundle: {item.item_id!r}")
                    if iid in seen_ids:
                        raise BundleValidationError(f"Duplicate item_id in bundle: {iid!r}")
                    seen_ids.add(iid)
        except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            raise BundleValidationError(f"Failed to validate teaching bundle: {exc}") from exc

        # Atomic persistence only after full validation succeeds
        student_dir = self._student_dir(student_id, create=True)
        audit_file = student_dir / "audit_decisions.json"
        if replace_all:
            persisted_items = items
        else:
            incoming_by_id = {item.item_id: item for item in items}
            merged: list[TeachingItem] = []
            replaced_ids: set[str] = set()
            for existing in self.list_teaching_items(student_id):
                if existing.item_id in incoming_by_id:
                    merged.append(incoming_by_id[existing.item_id])
                    replaced_ids.add(existing.item_id)
                else:
                    merged.append(existing)
            for item in items:
                if item.item_id not in replaced_ids:
                    merged.append(item)
            persisted_items = merged

        _atomic_write_text(
            student_dir / "teaching_items.json",
            json.dumps([item.model_dump() for item in persisted_items], ensure_ascii=False, indent=2),
        )
        _atomic_write_text(student_dir / "teaching_manifest.json", manifest.model_dump_json(indent=2))

        if replace_all:
            if audit_file.exists():
                audit_file.unlink()
        elif audit_file.exists():
            decisions = self.get_audit_decisions(student_id)
            overwritten_ids = {item.item_id for item in items}
            remaining = {k: v for k, v in decisions.items() if k not in overwritten_ids}
            if len(remaining) != len(decisions):
                _atomic_write_text(
                    audit_file,
                    json.dumps(
                        {k: v.model_dump() for k, v in remaining.items()},
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
        return items

    def list_teaching_items(self, student_id: str) -> list[TeachingItem]:
        target = self._student_dir(student_id, create=False) / "teaching_items.json"
        if not target.exists():
            return []
        raw_items = json.loads(target.read_text(encoding="utf-8"))
        return [TeachingItem.model_validate(item) for item in raw_items]

    def save_audit_decision(self, student_id: str, item_id: str, decision: AuditDecision) -> None:
        if decision.item_id != item_id:
            raise ValueError(
                f"AuditDecision item_id {decision.item_id!r} does not match {item_id!r}"
            )
        decisions = self.get_audit_decisions(student_id)
        decisions[item_id] = decision
        target = self._student_dir(student_id, create=True) / "audit_decisions.json"
        target.write_text(
            json.dumps(
                {k: v.model_dump() for k, v in decisions.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def get_audit_decisions(self, student_id: str) -> dict[str, AuditDecision]:
        target = self._student_dir(student_id, create=False) / "audit_decisions.json"
        if not target.exists():
            return {}
        raw = json.loads(target.read_text(encoding="utf-8"))
        return {k: AuditDecision.model_validate(v) for k, v in raw.items()}

    def list_students(self) -> list[str]:
        if not self.students_root.exists():
            return []
        students: list[str] = []
        for p in sorted(self.students_root.iterdir()):
            if not (p.is_dir() and _STUDENT_ID_RE.match(p.name)):
                continue
            # Ignore stray empty directories with no persisted files
            if any(p.rglob("*.json")):
                students.append(p.name)
        return students

    def save_variant_submission(self, student_id: str, submission: VariantSubmission) -> Path:
        if submission.student_id != student_id:
            raise ValueError(
                f"Submission student_id {submission.student_id!r} does not match {student_id!r}"
            )
        if not _STUDENT_ID_RE.match(submission.submission_id):
            raise ValueError(f"Invalid submission_id: {submission.submission_id!r}")
        target_dir = self._student_dir(student_id, create=True) / "variant_submissions"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{submission.submission_id}.json"
        target.write_text(submission.model_dump_json(indent=2), encoding="utf-8")
        return target

    def list_variant_submissions(self, student_id: str) -> list[VariantSubmission]:
        target_dir = self._student_dir(student_id, create=False) / "variant_submissions"
        if not target_dir.exists():
            return []
        subs = [
            VariantSubmission.model_validate_json(path.read_text(encoding="utf-8"))
            for path in target_dir.glob("*.json")
        ]
        subs.sort(key=lambda s: (s.submitted_at, s.submission_id))
        return subs

    def save_alignment_rating(self, student_id: str, rating: AlignmentRating) -> Path:
        if rating.student_id != student_id:
            raise ValueError(
                f"Rating student_id {rating.student_id!r} does not match {student_id!r}"
            )
        ratings = self.list_alignment_ratings(student_id)
        updated = [r for r in ratings if not (r.item_id == rating.item_id and r.mode == rating.mode)]
        updated.append(rating)
        target = self._student_dir(student_id, create=True) / "alignment_ratings.json"
        target.write_text(
            json.dumps([r.model_dump() for r in updated], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    def list_alignment_ratings(self, student_id: str) -> list[AlignmentRating]:
        target = self._student_dir(student_id, create=False) / "alignment_ratings.json"
        if not target.exists():
            return []
        raw = json.loads(target.read_text(encoding="utf-8"))
        return [AlignmentRating.model_validate(item) for item in raw]

    def upsert_teaching_item(self, student_id: str, item: TeachingItem) -> list[TeachingItem]:
        """Insert or replace a single TeachingItem and reset its audit decision to pending."""
        student_dir = self._student_dir(student_id, create=True)
        items = [existing for existing in self.list_teaching_items(student_id) if existing.item_id != item.item_id]
        items.append(item)
        items_tmp = student_dir / "teaching_items.json.tmp"
        items_tmp.write_text(
            json.dumps([i.model_dump() for i in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        items_tmp.replace(student_dir / "teaching_items.json")

        decisions = self.get_audit_decisions(student_id)
        if item.item_id in decisions:
            del decisions[item.item_id]
            (student_dir / "audit_decisions.json").write_text(
                json.dumps(
                    {k: v.model_dump() for k, v in decisions.items()},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return items

    def save_readiness_attempt(
        self,
        student_id: str,
        attempt: ReadinessAttempt,
        *,
        unit_id: str | None = None,
    ) -> Path:
        if attempt.student_id != student_id:
            raise ValueError(
                f"ReadinessAttempt student_id {attempt.student_id!r} does not match {student_id!r}"
            )
        resolved_unit = unit_id or attempt.unit_id or "mat139_series"
        filename = self._readiness_filename(resolved_unit)
        payload = attempt if attempt.unit_id == resolved_unit else attempt.model_copy(update={"unit_id": resolved_unit})
        target = self._student_dir(student_id, create=True) / filename
        _atomic_write_text(target, payload.model_dump_json(indent=2))
        return target

    def load_readiness_attempt(
        self,
        student_id: str,
        *,
        unit_id: str = "mat139_series",
    ) -> ReadinessAttempt | None:
        filename = self._readiness_filename(unit_id)
        target = self._student_dir(student_id, create=False) / filename
        if not target.exists():
            return None
        return ReadinessAttempt.model_validate_json(target.read_text(encoding="utf-8"))

    def save_student_config(self, student_id: str, config: StudentConfig) -> Path:
        if config.student_id != student_id:
            raise ValueError(
                f"StudentConfig student_id {config.student_id!r} does not match {student_id!r}"
            )
        target = self._student_dir(student_id, create=True) / "config.json"
        target.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        return target

    def load_student_config(self, student_id: str) -> StudentConfig | None:
        target = self._student_dir(student_id, create=False) / "config.json"
        if not target.exists():
            return None
        return StudentConfig.model_validate_json(target.read_text(encoding="utf-8"))
