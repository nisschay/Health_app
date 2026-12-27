"""Convert between the record dicts the API speaks and the report_findings rows the database keeps."""
from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from .database import Report, ReportFinding
from .normalization import STATUS_NOT_APPLICABLE
from .units import format_number, to_common_unit
from .values import parse_date_dd_mm_yyyy, parse_reference_range, parse_result_numeric


def _text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] if text and text.upper() != "N/A" else None


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = parse_date_dd_mm_yyyy(str(value)) if value else None
    return parsed.date() if isinstance(parsed, datetime) else parsed


def findings_from_records(profile_id: uuid.UUID, rows: list[dict[str, Any]], source_filename: str) -> list[ReportFinding]:
    findings = []
    for row in rows:
        name = _text(row.get("Test_Name"), 256)
        if not name:
            continue
        value, comparator = parse_result_numeric(row.get("Result"))
        ref_low, ref_high, _ = parse_reference_range(row.get("Reference_Range"))
        printed_result = result_text = _text(row.get("Result"), 256)
        printed_range = reference_text = _text(row.get("Reference_Range"), 256)
        printed_unit = unit = _text(row.get("Unit"), 64)
        common_unit, (common_value, common_low, common_high) = to_common_unit(name, unit, value, ref_low, ref_high)
        if common_unit != unit and common_value is not None:
            # Stored, shown and charted in the common unit; the report's own wording stays in Report.analysis_data.
            unit, value, ref_low, ref_high = common_unit, common_value, common_low, common_high
            result_text = f"{comparator or ''}{format_number(value)}"
            if ref_low is not None and ref_high is not None:
                reference_text = f"{format_number(ref_low)} - {format_number(ref_high)}"
        findings.append(
            ReportFinding(
                profile_id=profile_id,
                canonical_test=name,
                original_test_name=_text(row.get("Original_Test_Name"), 256),
                category=_text(row.get("Test_Category"), 128),
                test_date=_as_date(row.get("Test_Date")),
                result_text=result_text,
                value_numeric=value,
                comparator=comparator,
                unit=unit,
                reference_range=reference_text,
                ref_low=ref_low,
                ref_high=ref_high,
                status=_text(row.get("Status"), 32) or STATUS_NOT_APPLICABLE,
                source_filename=_text(row.get("Source_Filename"), 512) or source_filename,
                aliases=[str(a) for a in row.get("Aliases") or []] or None,
                printed_result=printed_result,
                printed_unit=printed_unit,
                printed_range=printed_range,
            )
        )
    return findings


def record_from_finding(finding: ReportFinding, report: Report | None = None) -> dict[str, Any]:
    """The MedicalRecord shape the frontend renders; the JSON payload is no longer read for this.

    With its report, the record also says which lab printed it and when it was added.
    """
    test_date = finding.test_date.strftime("%d-%m-%Y") if finding.test_date else "N/A"
    return {
        "Source_Filename": finding.source_filename,
        "Lab_Name": _text(report.lab_name, 512) if report is not None else None,
        "Uploaded_At": report.uploaded_at.isoformat() if report is not None and report.uploaded_at else None,
        "Printed_Result": finding.printed_result,
        "Printed_Unit": finding.printed_unit,
        "Printed_Range": finding.printed_range,
        "Test_Date": test_date,
        "Test_Category": finding.category or "Other",
        "Original_Test_Name": finding.original_test_name or finding.canonical_test,
        "Test_Name": finding.canonical_test,
        "Aliases": finding.aliases or [finding.canonical_test],
        "Result": finding.result_text,
        "Unit": finding.unit or "",
        "Reference_Range": finding.reference_range or "",
        "Ref_Low": finding.ref_low,
        "Ref_High": finding.ref_high,
        "Status": finding.status,
        "Result_Numeric": finding.value_numeric,
        "Test_Date_dt": finding.test_date.isoformat() if finding.test_date else None,
    }
