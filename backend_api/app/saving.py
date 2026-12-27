"""Persist an analysis: one report per uploaded file inside a study, or one history row."""
from __future__ import annotations

import logging
import threading
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import exists, text
from sqlalchemy.orm import Session

from .database import (
    Profile,
    Report,
    ReportAnalysis,
    ReportFinding,
    SessionLocal,
    Study,
    create_report,
    replace_findings,
    save_analysis,
)
from .findings import findings_from_records
from .normalization import NORMALIZATION_VERSION, STATUS_NORMAL, normalize_records
from .patients import looks_like_same_person
from .values import derive_status

logger = logging.getLogger(__name__)

EMPTY_INSIGHTS: dict[str, Any] = {
    "health_summary": {"overall_score": 0, "category_scores": {}, "concerns": []},
    "body_systems": [],
}


def normalize_analysis_payload(payload: dict[str, Any], service) -> dict[str, Any]:
    normalized = dict(payload)
    records = normalize_records([row for row in payload.get("records") or [] if isinstance(row, dict)])
    normalized["records"] = records
    normalized["total_records"] = len(records)
    normalized.update(service.get_health_insights(records) if records else EMPTY_INSIGHTS)
    return normalized


def parse_report_date(value: str | None) -> date | None:
    raw = (value or "").strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        pass
    for sep in ("-", "/", "."):
        parts = raw.split(sep)
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            continue
        if len(parts[0]) == 4:
            year, month, day = parts
        else:
            day, month, year = parts
            if len(year) == 2:
                year = f"20{year}"
        try:
            return date(int(year), int(month), int(day))
        except ValueError:
            continue
    return None


def _filename(value: Any) -> str:
    return Path(str(value)).name.strip().lower() if value else ""


def rows_for_file(rows: list[Any], file_name: str, *, fallback_to_all: bool) -> list[dict[str, Any]]:
    """The records extracted from one file, tagged with its name."""
    valid = [row for row in rows if isinstance(row, dict)]
    matched = [row for row in valid if _filename(row.get("Source_Filename")) == _filename(file_name)]
    chosen = matched or (valid if fallback_to_all else [])
    return [{**row, "Source_Filename": row.get("Source_Filename") or file_name} for row in chosen]


NO_DATE = "No report date was found in it, so its results were not saved: they could not be placed in time."
ALREADY_ADDED = "This report is already in the study, so it was not added again."


def _resolve_report_date(rows: list[dict[str, Any]]) -> date | None:
    """The date printed on this file. Never today's or another file's: either silently corrupts the timeline.

    A date still to come was misread. One day is allowed for time zones ahead of the server's.
    """
    latest = date.today() + timedelta(days=1)
    dates = (parse_report_date(str(row.get("Test_Date") or "")) for row in rows)
    return next((day for day in dates if day and day <= latest), None)


def _printed(rows: list[dict[str, Any]], column: str) -> str | None:
    """What this file itself says, from its first row that says anything."""
    values = (str(row.get(column) or "").strip() for row in rows)
    return next((value for value in values if value and value.upper() != "N/A"), None)


def _split_visits(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """One group per lab visit. A PDF is one visit; a spreadsheet has a column for each."""
    visits: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        visits.setdefault((str(row.get("Test_Date") or ""), str(row.get("Lab_Name") or "")), []).append(row)
    return list(visits.values())


def _already_in_study(db: Session, study_id: uuid.UUID, report_date: date, findings: list[ReportFinding]) -> bool:
    """The same results on the same day: the same report, whatever its file is called now."""
    stored: dict[uuid.UUID, set] = {}
    rows = (
        db.query(ReportFinding.report_id, ReportFinding.canonical_test, ReportFinding.result_text)
        .join(Report, Report.id == ReportFinding.report_id)
        .filter(Report.study_id == study_id, Report.report_date == report_date)
    )
    for report_id, test, result in rows:
        stored.setdefault(report_id, set()).add((test, result))
    return {(f.canonical_test, f.result_text) for f in findings} in stored.values()


class NothingSaved(ValueError):
    """Every file in the upload failed; the job fails with the per-file reasons."""


def save_to_study(
    db: Session,
    study: Study,
    analysis: dict[str, Any],
    source_filenames: list[str],
    failed: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Add the readable files to the session. Returns the reason each skipped file was skipped, and notes to check.

    A file that failed extraction, has no report date or is already there is skipped rather than
    failing the batch: the other files' results (and the model quota spent on them) are kept.
    The lab, date and patient come from each file's own rows, never from the rest of the batch.
    The caller commits, so the reports and the job status land in one transaction.
    """
    failed = dict(failed or {})
    notes: list[str] = []
    person = db.query(Profile.full_name).filter(Profile.id == study.profile_id).scalar()
    all_rows = analysis.get("records") or []
    tagged = any(row.get("Source_Filename") for row in all_rows if isinstance(row, dict))
    readable = [name for name in source_filenames if name not in failed]

    saved = 0
    for name in readable:
        rows = rows_for_file(all_rows, name, fallback_to_all=not tagged or len(readable) == 1)
        if not rows:
            failed[name] = "No test results were found in this file."
            continue
        reasons = []
        visits = _split_visits(rows)
        for visit in visits:
            normalized = normalize_records(visit)
            report_date = _resolve_report_date(normalized)
            if report_date is None:
                reasons.append(NO_DATE)
                continue
            findings = findings_from_records(study.profile_id, normalized, name)
            if _already_in_study(db, study.id, report_date, findings):
                reasons.append(ALREADY_ADDED)
                continue
            lab = _printed(normalized, "Lab_Name")
            printed_for = {
                "name": _printed(normalized, "Patient_Name"),
                "age": _printed(normalized, "Age"),
                "gender": _printed(normalized, "Gender"),
                "patient_id": _printed(normalized, "Patient_ID"),
                "date": report_date.strftime("%d-%m-%Y"),
                "lab_name": lab,
            }
            create_report(
                db,
                study_id=study.id,
                file_name=name,
                file_url=f"uploaded://{name}",
                report_date=report_date,
                lab_name=lab,
                analysis_data={
                    **analysis,
                    "patient_info": {key: value or "N/A" for key, value in printed_for.items()},
                    "records": normalized,
                    "total_records": len(normalized),
                },
                normalized_records=normalized,
                normalization_version=NORMALIZATION_VERSION,
                findings=findings,
            )
            db.flush()  # so the next file is compared with this one too
            saved += 1
            if not looks_like_same_person(printed_for["name"], person):
                notes.append(f"{name}: printed for {printed_for['name']}, but added to {person}. Check it is in the right place.")
        if len(reasons) == len(visits):
            failed[name] = reasons[0]

    if not saved:
        raise NothingSaved("None of the uploaded files could be saved. " + "; ".join(warnings_for(failed)))
    return failed, list(dict.fromkeys(notes))


def warnings_for(failed: dict[str, str]) -> list[str]:
    return [f"{name}: {reason}" for name, reason in failed.items()]


def save_to_history(
    db: Session,
    firebase_uid: str,
    analysis: dict[str, Any],
    source_filenames: list[str],
    failed: dict[str, str] | None = None,
) -> ReportAnalysis:
    """Add one history row to the session; the caller commits."""
    failed = failed or {}
    names = [name for name in source_filenames if name not in failed] or source_filenames
    return save_analysis(db, firebase_uid, analysis.get("patient_info") or {}, analysis, names)


def _stored_rows(report: Report) -> list[dict[str, Any]]:
    """The report's normalised rows, re-normalising if they predate the current normaliser."""
    if report.normalization_version == NORMALIZATION_VERSION and isinstance(report.normalized_records, list):
        return report.normalized_records
    payload = report.analysis_data if isinstance(report.analysis_data, dict) else {}
    return normalize_records(rows_for_file(payload.get("records") or [], report.file_name, fallback_to_all=True))


def findings_in_memory(report: Report, profile_id: uuid.UUID) -> list[ReportFinding]:
    """Findings for a report that has no rows yet, built without writing anything.

    Reads never write: two concurrent reads used to insert the same findings twice.
    """
    findings = findings_from_records(profile_id, _stored_rows(report), report.file_name)
    for finding in findings:
        finding.report_id = report.id
    return findings


def rebuild_report(db: Session, report: Report, profile_id: uuid.UUID) -> list[ReportFinding]:
    """Re-normalise a stored report and rewrite its findings; the caller commits."""
    payload = report.analysis_data if isinstance(report.analysis_data, dict) else {}
    normalized = normalize_records(rows_for_file(payload.get("records") or [], report.file_name, fallback_to_all=True))
    for row in normalized:
        if row.get("Status") == STATUS_NORMAL:  # worked out by an older version, which misread some values
            row["Status"] = derive_status(row.get("Result"), row.get("Reference_Range"), STATUS_NORMAL)
    report.normalized_records = normalized
    report.lab_name = _printed(normalized, "Lab_Name") or report.lab_name  # was the lab of the whole upload
    report.is_normalized = True
    report.normalization_version = NORMALIZATION_VERSION
    findings = findings_from_records(profile_id, normalized, report.file_name)
    replace_findings(db, report.id, findings)
    return findings


# Any constant works; it only has to be the same for every process that backfills.
BACKFILL_LOCK_KEY = 4_172_026


def _take_backfill_lock(db: Session, wait: bool) -> bool:
    """One backfill at a time across processes; released when the transaction ends."""
    if db.get_bind().dialect.name != "postgresql":
        return True
    if wait:
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": BACKFILL_LOCK_KEY})
        return True
    return bool(db.execute(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": BACKFILL_LOCK_KEY}).scalar())


def backfill_findings(db: Session, *, rebuild_all: bool = False, wait: bool = False) -> tuple[int, int]:
    """Rebuild findings rows in one transaction. Returns (reports, findings).

    By default only reports with no findings yet, or normalised by an older normaliser, are
    touched, so it is cheap to run at every start and a normaliser change reaches stored
    reports on the next deploy. rebuild_all re-normalises every report.
    """
    if not _take_backfill_lock(db, wait):
        return 0, 0
    query = db.query(Report, Study.profile_id).join(Study, Study.id == Report.study_id)
    if not rebuild_all:
        query = query.filter(
            ~exists().where(ReportFinding.report_id == Report.id)
            | Report.normalization_version.is_distinct_from(NORMALIZATION_VERSION)
        )
    reports = findings = 0
    for report, profile_id in query.all():
        rows = rebuild_report(db, report, profile_id)
        reports += 1
        findings += len(rows)
    db.commit()
    return reports, findings


def start_backfill_in_background() -> None:
    """Missing or outdated findings are rebuilt once, without delaying startup."""

    def _run() -> None:
        try:
            with SessionLocal() as db:
                reports, findings = backfill_findings(db)
            if reports:
                logger.info("Backfilled %d findings across %d reports", findings, reports)
        except Exception:
            logger.exception("Findings backfill failed; it will be retried at the next start")

    threading.Thread(target=_run, name="findings-backfill", daemon=True).start()
