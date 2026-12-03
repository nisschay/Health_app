"""Readings filed under the wrong test or section. Each case is a row from a real report."""
import pytest

from backend_api.app.normalization import (
    TEST_NAME_MAP,
    _known_category,
    normalize_records,
    normalize_test_name,
)


def _row(name, result, unit="", category="Other", reference="", status="N/A", date="03-07-2025"):
    return {"Test_Name": name, "Result": result, "Unit": unit, "Test_Category": category,
            "Reference_Range": reference, "Status": status, "Test_Date": date, "Source_Filename": "a.pdf"}


def _only(row):
    (out,) = normalize_records([row])
    return out["Test_Name"], out["Test_Category"], out["Status"]


@pytest.mark.parametrize(
    ("row", "name", "category"),
    [
        # A urine panel that leaves the specimen out of the name.
        (_row("RBC", "Nil", "/hpf", "Urinalysis", "Nil"), "Red Blood Cells (Urine)", "Urinalysis"),
        (_row("Glucose", "Negative", "", "Urinalysis", "Negative"), "Glucose (Urine)", "Urinalysis"),
        (_row("Blood", "Negative", "", "Urinalysis", "Negative"), "Blood (Urine)", "Urinalysis"),
        (_row("Protein", "Nil", "", "Urinalysis", "Nil"), "Protein (Urine)", "Urinalysis"),
        (_row("Leucocyte (Microscopic)", "1-2", "/HPF", "Urinalysis", "Nil"), "Pus Cells (Urine)", "Urinalysis"),
        # Per-field counts are urine whatever the heading says.
        (_row("Leucocyte (Urine)", "3-4", "/HPF", "Haematology", "Nil"), "Pus Cells (Urine)", "Urinalysis"),
        (_row("pH", "6.5", "", "Haematology", "4.6 - 8"), "pH (Urine)", "Urinalysis"),
        # Blood tests under a Urinalysis heading stay blood tests.
        (_row("Total RBC", "4.21", "mill/cumm", "Urinalysis", "4.5 - 5.5"), "Red Blood Cell Count (RBC)", "Haematology"),
        (_row("Bilirubin Total", "0.60", "mg/dL", "Urinalysis", "0.30 - 1.20"), "Bilirubin Total", "Liver Function"),
        (_row("FASTING BLOOD SUGAR(GLUCOSE)", "109", "mg/dL", "Urinalysis", "70-99"), "Fasting Blood Glucose", "Diabetes & Glucose"),
        # A number under Urinalysis for a test measured in both is left to the heading.
        (_row("Creatinine", "120", "mg/dL", "Urinalysis"), "Creatinine (Urine)", "Urinalysis"),
        (_row("Creatinine", "0.9", "mg/dL", "Kidney Function", "0.6 - 1.3"), "Serum Creatinine", "Kidney Function"),
    ],
)
def test_the_specimen_comes_from_the_whole_reading(row, name, category):
    assert _only(row)[:2] == (name, category)


def test_urine_cells_do_not_join_the_blood_count_on_the_same_report():
    rows = normalize_records([
        _row("RBC (Electrical Impedance)", "4.92", "x 10^6 /uL", "Haematology", "4.50 - 5.50"),
        _row("RBC", "Nil", "/hpf", "Urinalysis", "Nil"),
    ])
    assert {(r["Test_Name"], r["Result"]) for r in rows} == {
        ("Red Blood Cell Count (RBC)", "4.92"),
        ("Red Blood Cells (Urine)", "Nil"),
    }


@pytest.mark.parametrize(
    ("raw", "unit", "result", "name"),
    [
        ("Leucocyte", "", "Negative", "Leucocyte Esterase (Urine)"),
        ("Leucocyte", "", "Trace", "Leucocyte Esterase (Urine)"),
        ("Leucocyte", "", "4-6", "Pus Cells (Urine)"),
        ("Leucocyte (Flowcytometric)", "/uL", "2-3", "Pus Cells, Flow Cytometry (Urine)"),
    ],
)
def test_dipstick_leucocytes_are_not_a_pus_cell_count(raw, unit, result, name):
    assert _only(_row(raw, result, unit, "Urinalysis"))[0] == name


@pytest.mark.parametrize("result", ["Nil", "NIL", "Negative", "Absent", "Not Detected", "none seen", "Nil L", "Nil (L)", "Nil *"])
def test_nothing_found_is_never_low(result):
    assert _only(_row("Leucocyte (Urine)", result, "/HPF", "Urinalysis", "1-2", status="Low"))[2] == "Normal"


def test_a_count_against_a_nil_range_keeps_the_labs_flag():
    assert _only(_row("Pus Cells", "8-10", "/hpf", "Urinalysis", "0 - 5", status="High"))[2] == "High"


@pytest.mark.parametrize(
    ("spellings", "name"),
    [
        (["Urea", "UREA (CALCULATED)", "Blood Urea"], "Urea"),
        (["BUN (Blood Urea Nitrogen)", "BLOOD UREA NITROGEN (BUN)"], "Blood Urea Nitrogen (BUN)"),
        (["HbA1c", "Glyco Hemoglobin (HbA1c)", "HbA1c-Glycosylated Hemoglobin", "HbA1c - (HPLC)"], "Glycated Haemoglobin (HbA1C)"),
        (["Chol/HDL", "TC/ HDL CHOLESTEROL RATIO"], "Total Cholesterol/HDL Ratio"),
        (["Cholesterol", "TOTAL CHOLESTEROL"], "Total Cholesterol"),
        (["Triglyceride", "TRIGLYCERIDES"], "Triglycerides"),
        (["HDL CHOLESTEROL - DIRECT", "HDL Cholesterol"], "HDL Cholesterol"),
        (["Creatinine", "CREATININE - SERUM", "Jaffe S.Creatinine"], "Serum Creatinine"),
        (["25 OH Cholecalciferol (D2+D3)", "Vitamin D (25-OH)", "25-OH VITAMIN D (TOTAL)"], "25-OH Vitamin D (Total)"),
        (["Vitamin B - 12 Level", "VITAMIN B-12"], "Vitamin B12 (Cobalamin)"),
        (["ALANINE TRANSAMINASE (SGPT)", "S.G.P.T.", "SGPT / ALT"], "Alanine Aminotransferase (SGPT/ALT)"),
        (["Basophil (Abs)", "BASOPHILS - ABSOLUTE COUNT"], "Basophils (Absolute)"),
        (["Neutrophil %", "NEUTROPHILS"], "Neutrophils %"),
        (["PCV", "HEMATOCRIT(PCV)"], "Haematocrit (HCT/PCV)"),
        (["Proteins (Total)", "PROTEIN - TOTAL"], "Total Protein"),
        (["TOTAL THYROXINE (T4)", "T4, Total"], "Thyroxine (T4)"),
        (["RDW-CV", "RDW (RBC histogram)"], "RDW (RBC Histogram)"),
    ],
)
def test_one_test_under_many_spellings_is_one_trend_line(spellings, name):
    assert {normalize_test_name(raw) for raw in spellings} == {name}


@pytest.mark.parametrize("canonical", sorted(set(TEST_NAME_MAP.values())))
def test_every_known_test_has_a_category(canonical):
    assert _known_category(canonical)


@pytest.mark.parametrize(
    ("result", "shown"),
    [("Nil L", "Nil"), ("8-10 H", "8-10"), ("Nil (L)", "Nil"), ("Positive *", "Positive"), ("Present ++", "Present ++"), ("H", "H")],
)
def test_a_printed_flag_is_not_part_of_the_result(result, shown):
    (out,) = normalize_records([_row("Pus Cells", result, "/hpf", "Urinalysis", "0 - 5")])
    assert out["Result"] == shown
