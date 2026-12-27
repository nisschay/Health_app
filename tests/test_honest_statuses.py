"""A status is worked out only when the printed numbers settle it, and a range is shown only if the report has it."""
import uuid
from datetime import date

import pytest

from backend_api.app.database import Report, ReportFinding
from backend_api.app.findings import findings_from_records, record_from_finding
from backend_api.app.grounding import ground_ranges
from backend_api.app.normalization import normalize_records
from backend_api.app.saving import rebuild_report
from backend_api.app.values import derive_status, parse_reference_range, parse_result_numeric


@pytest.mark.parametrize(
    ("result", "reference", "status"),
    [
        ("1:320", "< 1:80", "High"),  # both read as "1", so a high antibody titre was "Normal"
        ("1 : 40", "<1:80", "Normal"),
        ("1:320 speckled", "Negative: < 1:80", "High"),
        ("1:80", "< 1:80", "High"),  # titres come in steps, so landing on the limit is common
        ("1:160", "0 - 5", "N/A"),  # a titre against a plain number says nothing
        ("1.5:1", "1.1 - 2.2", "Normal"),  # a ratio, not a titre
        ("<211", "211 - 911", "Low"),  # below the lowest it can measure, which is the bottom of the range
        (">2000", "211 - 911", "High"),
        ("<10", "5 - 15", "N/A"),  # could be inside or below: was "Normal"
        (">10", "5 - 15", "N/A"),
        ("<0.6", "0.0 - 5.0", "Normal"),
        ("<3", "< 5", "Normal"),
        (">90", ">= 90", "Normal"),
        ("<30", "> 40", "Low"),
    ],
)
def test_status_from_titres_and_limits(result, reference, status):
    assert derive_status(result, reference, "N/A") == status


def test_a_titre_is_its_dilution():
    assert parse_result_numeric("1:320") == (320.0, None)
    assert parse_reference_range("< 1:80") == (None, 80.0, "less_than")


TEXT = "Hemoglobin 11.2 g/dL 12.0 - 15.0\nPlatelets 2.61 lakh 1.5-4.5\nTSH 5.6"


def _row(name, reference, status):
    return {"test_name": name, "result": "1", "reference_range": reference, "status": status}


def test_a_range_the_report_does_not_print_is_not_shown():
    """The model can fill in a textbook range; the app promises the lab's own."""
    rows, invented = ground_ranges(
        [_row("Hb", "12 - 15", "Normal"), _row("Platelets", "150000 - 450000", "Normal"), _row("TSH", "0.4 - 4.2", "Normal"),
         _row("T4", "0.8 - 1.8", "High"), _row("X", "N/A", "Normal")],
        TEXT,
    )
    assert invented == ["TSH", "T4"]
    assert [(r["reference_range"], r["status"]) for r in rows] == [
        ("12 - 15", "Normal"),
        ("150000 - 450000", "Normal"),
        ("N/A", "N/A"),  # "Normal" against an invented range reassures about nothing
        ("N/A", "High"),  # a flag may still be the lab's own
        ("N/A", "Normal"),
    ]


def test_records_carry_the_bounds_the_status_was_worked_out_from():
    """The browser parsed the range again and drew the men's range for everyone."""
    rows = normalize_records([
        {"Test_Name": "Hemoglobin A2", "Result": "2.1", "Reference_Range": "1.5-2.0 Male, 2.2-3.5 Female", "Test_Date": "12-01-2025"},
        {"Test_Name": "Vitamin D", "Result": "18", "Reference_Range": "Deficient <20, Insufficient 20-30, Sufficient 30-100", "Test_Date": "12-01-2025"},
    ])
    records = {r["Original_Test_Name"]: (r["Ref_Low"], r["Ref_High"]) for r in map(record_from_finding, findings_from_records(uuid.uuid4(), rows, "a.pdf"))}
    assert records == {"Hemoglobin A2": (None, None), "Vitamin D": (30.0, 100.0)}


def test_a_stored_wrong_normal_is_corrected_on_rebuild(db):
    from test_schema_and_jobs import _seed_study

    _, profile, study = _seed_study(db, reports=0)
    row = {"Test_Name": "ANA Titre", "Result": "1:320", "Reference_Range": "< 1:80", "Status": "Normal", "Test_Date": "12-01-2025"}
    report = Report(study_id=study.id, file_name="a.pdf", file_url="u", report_date=date(2025, 1, 12), analysis_data={"records": [row]})
    db.add(report)
    db.flush()
    rebuild_report(db, report, profile.id)
    db.flush()
    assert db.query(ReportFinding).one().status == "High"
