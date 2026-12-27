"""Merge patient details across reports, and read a previously exported CSV or Excel file."""
from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd

from .values import derive_status, format_date_dd_mm_yyyy, parse_date_dd_mm_yyyy, parse_result_numeric

logger = logging.getLogger(__name__)


def extract_patient_info_from_excel_filename(filename):
    """Try to extract patient info from Excel filename if possible"""
    # This is a fallback - try to extract patient name from filename
    name_match = re.search(r'medical_reports?_.*?_([^_]+(?:_[^_]+)*)', filename.lower())
    if name_match:
        # Replace underscores with spaces and title case
        extracted_name = name_match.group(1).replace('_', ' ').title()
        return extracted_name
    return "N/A"


def create_consolidated_info_with_smart_selection(patient_info_list):
    """Create consolidated patient info with smart selection for name and age."""
    if not patient_info_list:
        return {}

    # Get all valid data
    names = [pi.get('name') for pi in patient_info_list if pi.get('name') and pi.get('name') not in ['N/A', '']]
    ages = [pi.get('age') for pi in patient_info_list if pi.get('age') and pi.get('age') not in ['N/A', '']]
    genders = [pi.get('gender') for pi in patient_info_list if pi.get('gender') and pi.get('gender') not in ['N/A', '']]
    patient_ids = [pi.get('patient_id') for pi in patient_info_list if pi.get('patient_id') and pi.get('patient_id') not in ['N/A', '']]
    dates = [pi.get('date') for pi in patient_info_list if pi.get('date') and pi.get('date') not in ['N/A', '']]
    lab_names = [pi.get('lab_name') for pi in patient_info_list if pi.get('lab_name') and pi.get('lab_name') not in ['N/A', '']]

    # 1. Smart name selection - prefer the longest, most complete name
    final_name = "N/A"
    if names:
        # Normalize names first
        normalized_names = [normalize_name(name) for name in names]
        normalized_names = [name for name in normalized_names if name]  # Remove empty strings

        if normalized_names:
            # Count occurrences of normalized names
            name_counts = Counter(normalized_names)

            # Get the most frequent names
            max_count = max(name_counts.values())
            most_frequent_names = [name for name, count in name_counts.items() if count == max_count]

            # Among the most frequent names, choose the longest one (most complete)
            final_name = max(most_frequent_names, key=len) if most_frequent_names else normalized_names[0]

    # 2. Age from the PDF with the most recent date
    final_age = "N/A"
    if dates and ages:
        # Create list of (date, patient_info) pairs
        date_info_pairs = []
        for pi in patient_info_list:
            pi_date = pi.get('date')
            pi_age = pi.get('age')
            if pi_date and pi_date not in ['N/A', ''] and pi_age and pi_age not in ['N/A', '']:
                parsed_date = parse_date_dd_mm_yyyy(pi_date)
                if parsed_date is not None:
                    date_info_pairs.append((parsed_date, pi_age))

        if date_info_pairs:
            # Sort by date and get the age from the most recent date
            date_info_pairs.sort(key=lambda x: x[0], reverse=True)
            final_age = date_info_pairs[0][1]  # Age from most recent date
        elif ages:
            # If no valid dates, just use the most common age
            final_age = Counter(ages).most_common(1)[0][0]

    # 3. Other fields: most frequent valid value
    final_gender = Counter(genders).most_common(1)[0][0] if genders else "N/A"
    final_patient_id = Counter(patient_ids).most_common(1)[0][0] if patient_ids else "N/A"
    final_lab_name = Counter(lab_names).most_common(1)[0][0] if lab_names else "N/A"

    # For date, use the most recent one
    parsed_dates = [parse_date_dd_mm_yyyy(d) for d in dates]
    valid_parsed_dates = [d for d in parsed_dates if d is not None]
    final_date = format_date_dd_mm_yyyy(max(valid_parsed_dates)) if valid_parsed_dates else "N/A"

    return {
        'name': final_name,
        'age': final_age,
        'gender': final_gender,
        'patient_id': final_patient_id,
        'date': final_date,
        'lab_name': final_lab_name
    }


def normalize_name(name):
    """Normalize name by removing titles and standardizing format"""
    if not name or name == 'N/A':
        return ''
    name = name.strip()
    titles = ['mr', 'mrs', 'ms', 'dr', 'prof', 'self', 'mr.', 'mrs.', 'ms.', 'dr.', 'prof.']
    name_lower = name.lower()
    for title in titles:
        name_lower = re.sub(rf'\b{title}\b\.?\s*', '', name_lower)
    words = [word for word in name_lower.split() if word]
    return ' '.join(word.title() for word in words)


def are_names_matching(name1, name2):
    name1 = normalize_name(name1)
    name2 = normalize_name(name2)
    if not name1 or not name2:
        return True
    name1_parts = set(name1.split())
    name2_parts = set(name2.split())
    if name1_parts.issubset(name2_parts) or name2_parts.issubset(name1_parts):
        return True
    matching_parts = name1_parts.intersection(name2_parts)
    total_unique_parts = name1_parts.union(name2_parts)
    if len(matching_parts) >= 2 and len(matching_parts) / len(total_unique_parts) >= 0.6:
        return True
    return False


def _same_word(a: str, b: str) -> bool:
    """One name written two ways: equal, an initial, or a spelling variant (Sunita, Sunitha)."""
    if len(a) == 1 or len(b) == 1:
        return a[0] == b[0]
    return a == b or SequenceMatcher(None, a, b).ratio() >= 0.85


def looks_like_same_person(printed: str | None, person: str | None) -> bool:
    """False only when a report is clearly printed for someone else; a missing or partial name passes.

    Every word of the shorter name must appear in the longer one, so a shared surname
    (Suresh Rao, Meera Rao) is not enough.
    """
    a, b = (re.findall(r"[^\W\d_]+", normalize_name(name).lower()) for name in (printed, person))
    if not a or not b or b in (["me"], ["my", "profile"]):
        return True
    if SequenceMatcher(None, "".join(a), "".join(b)).ratio() >= 0.9:  # an account named after an email address
        return True
    short, long = sorted((a, b), key=len)
    return all(any(_same_word(word, other) for other in long) for word in short)


def get_most_common_or_latest(items, is_date=False):
    if not items:
        return "N/A"
    if is_date:
        parsed_dates = [parse_date_dd_mm_yyyy(d) for d in items]
        valid_parsed_dates = [d for d in parsed_dates if d is not None]
        return format_date_dd_mm_yyyy(max(valid_parsed_dates)) if valid_parsed_dates else "N/A"
    return Counter(items).most_common(1)[0][0]


def consolidate_patient_info(patient_info_list):
    if not patient_info_list:
        return {}

    names = [pi.get('name') for pi in patient_info_list if pi.get('name') and pi.get('name') not in ['N/A', '']]
    if len(names) >= 2:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if not are_names_matching(names[i], names[j]):
                    return {
                        'error': 'name_mismatch',
                        'names': names,
                        'conflicting_names': [names[i], names[j]]
                    }

    final_name = "N/A"
    if names:
        normalized_names = [normalize_name(name) for name in names if name]
        if normalized_names:
            name_counts = Counter(normalized_names)
            max_count = max(name_counts.values())
            most_frequent_names = [name for name, count in name_counts.items() if count == max_count]
            final_name = max(most_frequent_names, key=len) if most_frequent_names else normalized_names[0]

    final_age = "N/A"
    ages = [pi.get('age') for pi in patient_info_list if pi.get('age') and pi.get('age') not in ['N/A', '']]
    if ages:
        date_age_pairs = []
        for pi in patient_info_list:
            pi_date_str = pi.get('date')
            pi_age = pi.get('age')
            if pi_date_str and pi_date_str not in ['N/A', ''] and pi_age and pi_age not in ['N/A', '']:
                parsed_date = parse_date_dd_mm_yyyy(pi_date_str)
                if parsed_date is not None:
                    date_age_pairs.append((parsed_date, pi_age))
        if date_age_pairs:
            date_age_pairs.sort(key=lambda x: x[0], reverse=True)
            final_age = date_age_pairs[0][1]
        else:
            final_age = Counter(ages).most_common(1)[0][0]

    return {
        'name': final_name,
        'age': final_age,
        'gender': get_most_common_or_latest([pi.get('gender') for pi in patient_info_list if pi.get('gender') and pi.get('gender') not in ['N/A', '']]),
        'patient_id': get_most_common_or_latest([pi.get('patient_id') for pi in patient_info_list if pi.get('patient_id') and pi.get('patient_id') not in ['N/A', '']]),
        'date': get_most_common_or_latest([pi.get('date') for pi in patient_info_list if pi.get('date') and pi.get('date') not in ['N/A', '']], is_date=True),
        'lab_name': get_most_common_or_latest([pi.get('lab_name') for pi in patient_info_list if pi.get('lab_name') and pi.get('lab_name') not in ['N/A', '']])
    }


def smart_consolidate_patient_info(existing_patient_info, new_patient_info_list):
    """
    Intelligently consolidate patient info from existing Excel and new PDFs
    Priority: New PDF data > Existing Excel data (as PDFs are more detailed and recent)
    """

    if not new_patient_info_list and not existing_patient_info:
        return {}

    if not new_patient_info_list:
        return existing_patient_info

    if not existing_patient_info:
        # Use your existing consolidate_patient_info function that's already in your file
        return consolidate_patient_info(new_patient_info_list)

    # Both exist - merge intelligently
    consolidated = {}

    # Name: prefer from new PDFs if available, otherwise use existing
    new_names = [pi.get('name', '') for pi in new_patient_info_list if pi.get('name') and pi.get('name') != 'N/A']
    if new_names:
        # Use your existing smart name selection logic
        normalized_names = [normalize_name(name) for name in new_names if name]
        if normalized_names:
            name_counts = Counter(normalized_names)
            max_count = max(name_counts.values())
            most_frequent_names = [name for name, count in name_counts.items() if count == max_count]
            consolidated['name'] = max(most_frequent_names, key=len) if most_frequent_names else normalized_names[0]
        else:
            consolidated['name'] = existing_patient_info.get('name', 'N/A')
    else:
        consolidated['name'] = existing_patient_info.get('name', 'N/A')

    # Age: prefer from most recent PDF, otherwise use existing
    new_ages = [(pi.get('date', ''), pi.get('age', '')) for pi in new_patient_info_list if pi.get('age') and pi.get('age') != 'N/A']
    if new_ages:
        # Sort by date and get most recent age
        date_age_pairs = []
        for date_str, age in new_ages:
            if date_str:
                parsed_date = parse_date_dd_mm_yyyy(date_str)
                if parsed_date:
                    date_age_pairs.append((parsed_date, age))

        if date_age_pairs:
            date_age_pairs.sort(key=lambda x: x[0], reverse=True)
            consolidated['age'] = date_age_pairs[0][1]
        else:
            consolidated['age'] = new_ages[0][1]  # Use first available
    else:
        consolidated['age'] = existing_patient_info.get('age', 'N/A')

    # Gender: prefer from new PDFs
    new_genders = [pi.get('gender', '') for pi in new_patient_info_list if pi.get('gender') and pi.get('gender') != 'N/A']
    consolidated['gender'] = Counter(new_genders).most_common(1)[0][0] if new_genders else existing_patient_info.get('gender', 'N/A')

    # Patient ID: prefer from new PDFs
    new_ids = [pi.get('patient_id', '') for pi in new_patient_info_list if pi.get('patient_id') and pi.get('patient_id') != 'N/A']
    consolidated['patient_id'] = Counter(new_ids).most_common(1)[0][0] if new_ids else existing_patient_info.get('patient_id', 'N/A')

    # Lab name: combine both (could be different labs over time)
    new_labs = [pi.get('lab_name', '') for pi in new_patient_info_list if pi.get('lab_name') and pi.get('lab_name') != 'N/A']
    all_labs = new_labs + ([existing_patient_info.get('lab_name', '')] if existing_patient_info.get('lab_name') and existing_patient_info.get('lab_name') != 'N/A' else [])
    consolidated['lab_name'] = Counter(all_labs).most_common(1)[0][0] if all_labs else 'N/A'

    # Date: use most recent from all sources
    all_dates = []
    for pi in new_patient_info_list:
        if pi.get('date') and pi.get('date') != 'N/A':
            all_dates.append(pi.get('date'))
    if existing_patient_info.get('date') and existing_patient_info.get('date') != 'N/A':
        all_dates.append(existing_patient_info.get('date'))

    if all_dates:
        parsed_dates = [parse_date_dd_mm_yyyy(d) for d in all_dates]
        valid_dates = [d for d in parsed_dates if d is not None]
        consolidated['date'] = format_date_dd_mm_yyyy(max(valid_dates)) if valid_dates else 'N/A'
    else:
        consolidated['date'] = 'N/A'

    return consolidated


SPREADSHEET_HELP = (
    "Could not read any results from this spreadsheet. It needs a Test_Name column, and one column of results"
    " per report with the report's date as its heading (for example 12-01-2024, or 12-01-2024_Lab name)."
)


def _cell(value) -> str:
    """A cell as text; empty for a blank one. Excel stores dates as datetimes, so write those the way we read them."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, datetime):
        return format_date_dd_mm_yyyy(value)
    return str(value).strip()


def _excel_table(file) -> pd.DataFrame:
    """The sheet layout: dates in row 2, labs in row 3, results from row 5."""
    sheet = pd.read_excel(file, sheet_name=0, header=None)
    if len(sheet) < 5:
        raise ValueError(SPREADSHEET_HELP)
    columns = ["Test_Category", "Test_Name"]
    for day, lab in zip(sheet.iloc[1, 2:], sheet.iloc[2, 2:], strict=True):
        day, lab = _cell(day), _cell(lab)
        if "reference" in f"{day} {lab}".lower():
            columns.append("Reference_Ranges")
        else:
            columns.append(f"{day}_{lab}" if lab else day)
    table = sheet.iloc[4:].copy()
    table.columns = columns[: table.shape[1]]
    return table


def process_existing_excel_csv(uploaded_excel_file):
    """(rows, patient info) from a spreadsheet with one row per test and one column per report.

    Raises ValueError with a message for the user when nothing can be read: returning nothing
    instead let an upload finish as "done" with the spreadsheet's results missing.
    """
    filename = uploaded_excel_file.name
    try:
        table = pd.read_csv(uploaded_excel_file) if filename.lower().endswith(".csv") else _excel_table(uploaded_excel_file)
    except ValueError as exc:
        raise ValueError(SPREADSHEET_HELP) from exc
    except Exception as exc:
        logger.warning("Could not open spreadsheet %s: %s", filename, exc)
        raise ValueError(SPREADSHEET_HELP) from exc

    if "Test_Name" not in table.columns:
        raise ValueError(SPREADSHEET_HELP)

    # Only a column headed by a date holds results; anything else (notes, a flag) is not a reading.
    reports = []
    for position, column in enumerate(table.columns):
        day, _, lab = str(column).partition("_")
        parsed = parse_date_dd_mm_yyyy(day) if any(ch.isdigit() for ch in day) else None
        if parsed is not None:
            reports.append((position, format_date_dd_mm_yyyy(parsed), lab.strip() or "N/A"))

    patient_name = extract_patient_info_from_excel_filename(filename)

    def named(row, *names) -> str:
        return next((text for name in names if name in table.columns and (text := _cell(row[name]))), "")

    rows = []
    for _, row in table.iterrows():
        test_name = named(row, "Test_Name")
        if not test_name or test_name.lower() == "test_name":
            continue
        reference_range = named(row, "Reference_Ranges", "Reference_Range") or "N/A"
        for position, day, lab in reports:
            result = _cell(row.iloc[position])
            if not result:
                continue
            rows.append({
                "Source_Filename": filename,
                "Patient_ID": "N/A",
                "Patient_Name": patient_name,
                "Age": "N/A",
                "Gender": "N/A",
                "Test_Date": day,
                "Lab_Name": lab,
                "Test_Category": named(row, "Test_Category") or "Other",
                "Original_Test_Name": test_name,
                "Test_Name": test_name,
                "Result": result,
                "Unit": named(row, "Unit", "Units"),
                "Reference_Range": reference_range,
                "Status": derive_status(result, reference_range, "N/A"),
                "Processed_Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Result_Numeric": parse_result_numeric(result)[0],
                "Test_Date_dt": parse_date_dd_mm_yyyy(day),
            })
    if not rows:
        raise ValueError(SPREADSHEET_HELP)
    newest = max(rows, key=lambda r: r["Test_Date_dt"])
    return pd.DataFrame(rows), {
        "name": patient_name,
        "age": "N/A",
        "gender": "N/A",
        "patient_id": "N/A",
        "date": newest["Test_Date"],
        "lab_name": newest["Lab_Name"],
    }
