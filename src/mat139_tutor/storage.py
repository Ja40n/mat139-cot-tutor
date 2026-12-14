from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from pydantic import ValidationError

from mat139_tutor.schemas import (
    AlignmentRating,
    AuditDecision,
    RawTrace,
    ReadinessAttempt,
    StudentBundleManifest,
    StudentProfile,
    TeachingBundleManifest,
    TeachingItem,
    VariantSubmission,
)

_STUDENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class BundleValidationError(ValueError):
    """Raised when an imported bundle ZIP is corrupt, incomplete, or mismatched."""


class StudentStorage:
    """Per-student isolated JSON & ZIP storage manager."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.students_root = self.base_dir / "students"
        self.students_root.mkdir(parents=True, exist_ok=True)

    def _student_dir(self, student_id: str) -> Path:
        if not _STUDENT_ID_RE.match(student_id):
            raise ValueError(f"Invalid student_id: {student_id!r}")
        student_dir = self.students_root / student_id
        student_dir.mkdir(parents=True, exist_ok=True)
        return student_dir

    def _traces_dir(self, student_id: str) -> Path:
        path = self._student_dir(student_id) / "traces"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_trace(self, student_id: str, trace: RawTrace) -> Path:
        if trace.student_id != student_id:
            raise ValueError(
                f"Trace student_id {trace.student_id!r} does not match target {student_id!r}"
            )
        if not _STUDENT_ID_RE.match(trace.trace_id):
            raise ValueError(f"Invalid trace_id: {trace.trace_id!r}")
        target = self._traces_dir(student_id) / f"{trace.trace_id}.json"
        target.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
        return target

    def list_traces(self, student_id: str) -> list[RawTrace]:
        traces_dir = self._traces_dir(student_id)
        traces: list[RawTrace] = []
        for path in sorted(traces_dir.glob("*.json")):
            traces.append(RawTrace.model_validate_json(path.read_text(encoding="utf-8")))
        return traces

    def save_profile(self, student_id: str, profile: StudentProfile) -> Path:
        if profile.student_id != student_id:
            raise ValueError(
                f"Profile student_id {profile.student_id!r} does not match target {student_id!r}"
            )
        target = self._student_dir(student_id) / "student_profile.json"
        target.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        return target

    def load_profile(self, student_id: str) -> StudentProfile | None:
        target = self._student_dir(student_id) / "student_profile.json"
        if not target.exists():
            return None
        return StudentProfile.model_validate_json(target.read_text(encoding="utf-8"))

    def export_student_bundle(self, student_id: str, out_zip: Path) -> Path:
        traces = self.list_traces(student_id)
        profile = self.load_profile(student_id) or StudentProfile(
            student_id=student_id,
            sample_count=len(traces),
        )
        manifest = StudentBundleManifest(student_id=student_id, trace_count=len(traces))

        out_path = Path(out_zip)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest.model_dump_json(indent=2))
            zf.writestr(
                "traces.json",
                json.dumps([t.model_dump() for t in traces], ensure_ascii=False, indent=2),
            )
            zf.writestr("student_profile.json", profile.model_dump_json(indent=2))
            readiness = self.load_readiness_attempt(student_id)
            if readiness is not None:
                zf.writestr("readiness.json", readiness.model_dump_json(indent=2))
        return out_path

    def import_teaching_bundle(self, student_id: str, bundle_zip: Path) -> list[TeachingItem]:
        student_dir = self._student_dir(student_id)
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
                    zf.read("manifest.json").decode("utf-8")
                )
                if manifest.student_id != student_id:
                    raise BundleValidationError(
                        f"Bundle student_id {manifest.student_id!r} does not match target {student_id!r}"
                    )
                raw_items = json.loads(zf.read("teaching_items.json").decode("utf-8"))
                if not isinstance(raw_items, list):
                    raise BundleValidationError("teaching_items.json must contain a JSON list")
                items = [TeachingItem.model_validate(item) for item in raw_items]
                if manifest.item_count != len(items):
                    raise BundleValidationError(
                        f"Bundle manifest item_count ({manifest.item_count}) does not match "
                        f"actual teaching_items count ({len(items)})"
                    )
        except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
            raise BundleValidationError(f"Failed to validate teaching bundle: {exc}") from exc

        # Atomic replacement only after full validation succeeds
        items_tmp = student_dir / "teaching_items.json.tmp"
        manifest_tmp = student_dir / "teaching_manifest.json.tmp"
        items_tmp.write_text(
            json.dumps([item.model_dump() for item in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest_tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        items_tmp.replace(student_dir / "teaching_items.json")
        manifest_tmp.replace(student_dir / "teaching_manifest.json")
        return items

    def list_teaching_items(self, student_id: str) -> list[TeachingItem]:
        target = self._student_dir(student_id) / "teaching_items.json"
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
        target = self._student_dir(student_id) / "audit_decisions.json"
        target.write_text(
            json.dumps(
                {k: v.model_dump() for k, v in decisions.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def get_audit_decisions(self, student_id: str) -> dict[str, AuditDecision]:
        target = self._student_dir(student_id) / "audit_decisions.json"
        if not target.exists():
            return {}
        raw = json.loads(target.read_text(encoding="utf-8"))
        return {k: AuditDecision.model_validate(v) for k, v in raw.items()}

    def list_students(self) -> list[str]:
        if not self.students_root.exists():
            return []
        return sorted(
            p.name
            for p in self.students_root.iterdir()
            if p.is_dir() and _STUDENT_ID_RE.match(p.name)
        )

    def save_variant_submission(self, student_id: str, submission: VariantSubmission) -> Path:
        if submission.student_id != student_id:
            raise ValueError(
                f"Submission student_id {submission.student_id!r} does not match {student_id!r}"
            )
        if not _STUDENT_ID_RE.match(submission.submission_id):
            raise ValueError(f"Invalid submission_id: {submission.submission_id!r}")
        target_dir = self._student_dir(student_id) / "variant_submissions"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{submission.submission_id}.json"
        target.write_text(submission.model_dump_json(indent=2), encoding="utf-8")
        return target

    def list_variant_submissions(self, student_id: str) -> list[VariantSubmission]:
        target_dir = self._student_dir(student_id) / "variant_submissions"
        if not target_dir.exists():
            return []
        return [
            VariantSubmission.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(target_dir.glob("*.json"))
        ]

    def save_alignment_rating(self, student_id: str, rating: AlignmentRating) -> Path:
        if rating.student_id != student_id:
            raise ValueError(
                f"Rating student_id {rating.student_id!r} does not match {student_id!r}"
            )
        ratings = self.list_alignment_ratings(student_id)
        updated = [r for r in ratings if not (r.item_id == rating.item_id and r.mode == rating.mode)]
        updated.append(rating)
        target = self._student_dir(student_id) / "alignment_ratings.json"
        target.write_text(
            json.dumps([r.model_dump() for r in updated], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    def list_alignment_ratings(self, student_id: str) -> list[AlignmentRating]:
        target = self._student_dir(student_id) / "alignment_ratings.json"
        if not target.exists():
            return []
        raw = json.loads(target.read_text(encoding="utf-8"))
        return [AlignmentRating.model_validate(item) for item in raw]

    def upsert_teaching_item(self, student_id: str, item: TeachingItem) -> list[TeachingItem]:
        """Insert or replace a single TeachingItem (used by BYO-Chat manual import)."""
        student_dir = self._student_dir(student_id)
        items = [existing for existing in self.list_teaching_items(student_id) if existing.item_id != item.item_id]
        items.append(item)
        items_tmp = student_dir / "teaching_items.json.tmp"
        items_tmp.write_text(
            json.dumps([i.model_dump() for i in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        items_tmp.replace(student_dir / "teaching_items.json")
        return items

    def save_readiness_attempt(self, student_id: str, attempt: ReadinessAttempt) -> Path:
        if attempt.student_id != student_id:
            raise ValueError(
                f"ReadinessAttempt student_id {attempt.student_id!r} does not match {student_id!r}"
            )
        target = self._student_dir(student_id) / "readiness.json"
        target.write_text(attempt.model_dump_json(indent=2), encoding="utf-8")
        return target

    def load_readiness_attempt(self, student_id: str) -> ReadinessAttempt | None:
        target = self._student_dir(student_id) / "readiness.json"
        if not target.exists():
            return None
        return ReadinessAttempt.model_validate_json(target.read_text(encoding="utf-8"))
