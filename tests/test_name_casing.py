import pytest

from backend_api.app.normalization import normalize_test_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Same tests the lab spelled differently: they must share one trend line.
        ("EGFR", "eGFR (Estimated)"),
        ("Sgpt/alt", "Alanine Aminotransferase (SGPT/ALT)"),
        ("Vitamin D 25-OH", "25-OH Vitamin D (Total)"),
        ("TSH Ultrasensitive", "Thyroid Stimulating Hormone (TSH)"),
        ("RBC Count", "Red Blood Cell Count (RBC)"),
        ("T3, Total", "Triiodothyronine (T3)"),
        ("PUS CELLS", "Pus Cells (Urine)"),
        # Names with no alias keep the lab's casing conventions.
        ("HBSAG", "HBsAg"),
        ("Dengue NS1 Antigen", "Dengue NS1 Antigen"),
        ("PLATELET ADEQUACY", "Platelet Adequacy"),
        ("RH Factor", "Rh Factor"),
        ("C-Peptide,Fasting,Serum", "C-Peptide,Fasting,Serum"),
        ("random xyz-ab test", "Random XYZ-AB Test"),
    ],
)
def test_display_names(raw: str, expected: str) -> None:
    assert normalize_test_name(raw) == expected
