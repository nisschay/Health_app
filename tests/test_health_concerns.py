import pandas as pd
import pytest

from backend_api.app.insights import calculate_health_score


@pytest.mark.parametrize("status", ["Abnormal", "Flagged", "Borderline", "Insufficient"])
def test_non_directional_statuses_reach_the_concerns_list(status):
    df = pd.DataFrame(
        [
            {
                "Test_Name": "Haemoglobin (Hb)",
                "Result": "12.4",
                "Unit": "g/dL",
                "Reference_Range": "12 - 15",
                "Status": status,
                "Test_Category": "Haematology",
                "Test_Date": "05-03-2024",
            }
        ]
    )
    summary = calculate_health_score(df)
    assert len(summary["concerns"]) == 1
    assert summary["overall_score"] < 100
