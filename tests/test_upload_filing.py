"""Each uploaded file is filed under its own lab, date and person, and nothing is dropped without saying so."""
import io

import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from backend_api.app import jobs, main, services
from backend_api.app.auth import RequestUser
from backend_api.app.database import JOB_DONE, JOB_FAILED, Profile, Report, Study, upsert_user
from backend_api.app.saving import backfill_findings
from backend_api.app.services import MedicalAnalysisService


class _InlinePool:
    def submit(self, fn, *args):
        fn(*args)


def _extracted(name="Meera Rao", date="12-01-2025", lab="Apollo Lab", hb="11.2"):
    return {
        "patient_info": {"name": name, "age": "61", "gender": "F", "patient_id": "1", "date": date, "lab_name": lab},
        "test_results": [
            {"test_name": "Hemoglobin", "result": hb, "unit": "g/dL", "reference_range": "12 - 15", "status": "N/A", "category": "Haematology"}
        ],
        "abnormal_findings_summary_from_report": [],
    }


@pytest.fixture()
def upload(db, engine, monkeypatch):
    """upload({"a.pdf": extracted, ...}) runs the real service and job; only the PDF text and the model are stand-ins."""
    monkeypatch.setattr(jobs, "_pool", _InlinePool())
    monkeypatch.setattr(jobs, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(services, "get_cached_extraction", lambda _hash: None)
    monkeypatch.setattr(services, "store_cached_extraction", lambda *args: None)
    owner = upsert_user(db, "uid-1", "meera@example.com", "Meera Rao")
    study = Study(profile_id=db.query(Profile).one().id, name="s")
    db.add(study)
    db.commit()

    def run(files, sheet=None):
        by_text = {}
        for name, payload in files.items():
            by_text[name] = payload
        monkeypatch.setattr(services, "extract_text_from_pdf", lambda content: content.decode())
        monkeypatch.setattr(services, "analyze_medical_report_with_gemini", lambda text, _key: (by_text[text.split("|")[0]], ""))
        pdfs = [(name, f"{name}|{p['test_results'][0]['result']} 12 - 15".encode()) for name, p in files.items()]
        job = jobs.submit(db, owner, MedicalAnalysisService("k"), pdfs, sheet, False, study.id)
        db.expire_all()
        return job

    run.study = study
    run.view = lambda: main.get_combined_study_report(study_id=study.id, user=RequestUser(user_id="uid-1"), db=db)
    return run


def test_each_report_keeps_its_own_lab(upload):
    """Two PDFs in one upload both used to be credited to whichever lab was more common, or first."""
    upload({"jan.pdf": _extracted(), "jun.pdf": _extracted(date="20-06-2025", lab="Thyro Lab", hb="12.4")})
    assert {r.Source_Filename: r.Lab_Name for r in upload.view().records} == {"jan.pdf": "Apollo Lab", "jun.pdf": "Thyro Lab"}


def test_a_report_without_a_date_never_borrows_another_files_date(upload, db):
    job = upload({"jan.pdf": _extracted(), "undated.pdf": _extracted(date="N/A", hb="13.0")})
    assert job.status == JOB_DONE
    assert [r.file_name for r in db.query(Report)] == ["jan.pdf"]
    assert job.progress["files"]["undated.pdf"]["step"] == "failed", "the upload screen counts this as skipped, not added"
    assert "date" in job.progress["warnings"][0]


def test_a_report_printed_for_someone_else_is_pointed_out(upload):
    job = upload({"mine.pdf": _extracted(name="Mrs. MEERA S RAO"), "dads.pdf": _extracted(name="Suresh Rao", date="02-03-2025")})
    assert job.status == JOB_DONE
    notes = " ".join(job.progress["notes"])
    assert "dads.pdf" in notes and "Suresh Rao" in notes and "mine.pdf" not in notes


def test_the_same_report_is_not_added_twice(upload, db):
    upload({"jan.pdf": _extracted()})
    job = upload({"jan (1).pdf": _extracted(), "jun.pdf": _extracted(date="20-06-2025")})
    assert sorted(r.file_name for r in db.query(Report)) == ["jan.pdf", "jun.pdf"]
    assert "already" in job.progress["warnings"][0]


def test_two_reports_with_one_file_name_stay_two_reports(upload):
    """Labs reuse names like report.pdf; the app tells reports apart by name, so the newer one vanished."""
    upload({"report.pdf": _extracted()})
    upload({"report.pdf": _extracted(date="14-09-2025", hb="12.9")})
    view = upload.view()
    assert view.combined_report_file_names == ["report.pdf", "report (2).pdf"]
    assert {r.Source_Filename: r.Result for r in view.records} == {"report.pdf": "11.2", "report (2).pdf": "12.9"}


def test_reports_already_filed_under_the_wrong_lab_are_corrected_at_the_next_start(upload, db):
    upload({"jan.pdf": _extracted()})
    db.query(Report).update({"lab_name": "Thyro Lab", "normalization_version": 0})
    db.commit()
    backfill_findings(db)
    assert db.query(Report).one().lab_name == "Apollo Lab"


CSV = b"Test_Category,Test_Name,12-01-2024_Old Lab,03-02-2024_New Lab,Reference_Ranges\nHaematology,Hemoglobin,10.9,12.5,12-15\n"


def test_a_spreadsheet_added_with_pdfs_is_saved_too(upload, db):
    """The job said "done" and the spreadsheet's results were gone."""
    job = upload({"jun.pdf": _extracted(name="Suresh Rao", date="20-06-2025")}, sheet=("old.csv", CSV))
    assert job.status == JOB_DONE and job.progress["files"]["old.csv"]["step"] == "done"
    assert not [n for n in job.progress["notes"] if "old.csv" in n], "it names nobody, so there is nothing to compare"
    rows = {(r.Test_Date, r.Lab_Name, r.Result, r.Status) for r in upload.view().records if (r.Source_Filename or "").startswith("old")}
    assert rows == {("12-01-2024", "Old Lab", "10.9", "Low"), ("03-02-2024", "New Lab", "12.5", "Normal")}
    assert sorted(str(r.report_date) for r in db.query(Report)) == ["2024-01-12", "2024-02-03", "2025-06-20"]


def test_an_excel_file_can_be_read(upload):
    """openpyxl was missing from the API image, so no .xlsx could be."""
    out = io.BytesIO()
    pd.DataFrame(
        [["x"], ["", "", "12-01-2024", "Reference Ranges"], ["Test_Category", "Test_Name", "Old Lab", ""], [], ["Haematology", "Hemoglobin", 10.9, "12-15"]]
    ).to_excel(out, header=False, index=False)
    assert upload({}, sheet=("old.xlsx", out.getvalue())).status == JOB_DONE
    assert [(r.Result, r.Lab_Name) for r in upload.view().records] == [("10.9", "Old Lab")]


@pytest.mark.parametrize("name", ["bad.xlsx", "bad.csv", "BAD.CSV"])
def test_an_unreadable_spreadsheet_is_reported(upload, name):
    job = upload({"jun.pdf": _extracted()}, sheet=(name, b"\x00\x01 not a sheet"))
    assert job.status == JOB_DONE and job.progress["files"][name]["step"] == "failed"
    assert name in job.progress["warnings"][0]
    alone = upload({}, sheet=(name, b"\x00\x01 not a sheet"))
    assert alone.status == JOB_FAILED and "spreadsheet" in alone.error and "Unknown" not in alone.error


def test_pages_past_the_limit_are_mentioned(upload, monkeypatch):
    monkeypatch.setattr(services, "pdf_page_count", lambda content: 55 if isinstance(content, bytes) else 0)
    assert "5 more" in upload({"long.pdf": _extracted()}).progress["notes"][0]


@pytest.mark.parametrize(
    ("printed", "person", "same"),
    [
        ("Mr. RAVI KUMAR", "Ravi Kumar", True),
        ("Ravi K", "Ravi Kumar", True),
        ("R Kumar", "Ravi Kumar", True),
        ("Sunitha Sharma", "Sunita Sharma", True),
        ("Ravi", "Ravi Kumar Sharma", True),
        ("Nisha Verma", "Nishaverma", True),
        ("N/A", "Ravi Kumar", True),
        ("Ravi Kumar", "My Profile", True),
        ("Suresh Rao", "Meera Rao", False),
        ("Suresh Iyer", "Ravi Kumar", False),
    ],
)
def test_name_comparison(printed, person, same):
    from backend_api.app.patients import looks_like_same_person

    assert looks_like_same_person(printed, person) is same
