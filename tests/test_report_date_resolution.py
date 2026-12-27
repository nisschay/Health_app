from datetime import date, timedelta

import pytest

from backend_api.app.saving import _resolve_report_date
from backend_api.app.values import parse_date_dd_mm_yyyy


def test_the_files_own_date_is_used():
    assert _resolve_report_date([{"Test_Date": "05-03-2024"}]) == date(2024, 3, 5)
    assert _resolve_report_date([{"Test_Date": "not a date"}, {"Test_Date": "05-03-2024"}]) == date(2024, 3, 5)


def test_a_date_is_never_invented():
    """Unreadable dates used to be stored as today, which corrupted every timeline."""
    assert _resolve_report_date([{"Test_Date": "not a date"}]) is None
    assert _resolve_report_date([]) is None


def test_a_date_still_to_come_is_a_misreading():
    assert _resolve_report_date([{"Test_Date": (date.today() + timedelta(days=40)).strftime("%d-%m-%Y")}]) is None


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("2024-01-12", date(2024, 1, 12)),  # read day-first, this became 1 December
        ("2024-01-12 00:00:00", date(2024, 1, 12)),
        ("12/01/2024", date(2024, 1, 12)),
        ("12-01-24", date(2024, 1, 12)),
        ("12 Jan 2024", date(2024, 1, 12)),
        ("Jan 12, 2024 09:30", date(2024, 1, 12)),
        ("2024", None),  # used to become 1 January
        ("Jan 2024", None),
        ("2024-13-40", None),
    ],
)
def test_dates_are_read_as_printed(printed, expected):
    parsed = parse_date_dd_mm_yyyy(printed)
    assert (parsed.date() if parsed is not None else None) == expected
