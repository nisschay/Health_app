from __future__ import annotations

import hashlib
import io
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from typing import Any

import pandas as pd

from .auth import RequestUser
from .chat import answer_question
from .config import settings
from .database import get_cached_extraction, store_cached_extraction
from .extraction import (
    EXTRACTION_VERSION,
    PDF_MAX_PAGES,
    analyze_medical_report_with_gemini,
    create_structured_dataframe,
    extract_text_from_pdf,
    pdf_page_count,
)
from .grounding import ground_ranges, ground_results
from .insights import calculate_health_score, get_body_system_analysis
from .llm import EXTRACTION_MODEL_CANDIDATES
from .normalization import normalize_dataframe, normalize_records
from .patients import (
    consolidate_patient_info,
    create_consolidated_info_with_smart_selection,
    process_existing_excel_csv,
    smart_consolidate_patient_info,
)
from .values import parse_date_dd_mm_yyyy, result_series_to_numeric

logger = logging.getLogger(__name__)


def _is_rate_limit_reason(reason: str) -> bool:
    text = (reason or "").lower()
    return "rate limit" in text or "quota" in text or " 429" in text or ":429" in text


class NamedBytesIO(io.BytesIO):
    def __init__(self, payload: bytes, name: str):
        super().__init__(payload)
        self.name = name


def _clean_value(value: Any) -> Any:
    if value is None:
        return None

    # pd.isna can return an array for array-like inputs; avoid ambiguous truth checks.
    try:
        na_result = pd.isna(value)
    except Exception:
        na_result = False

    if isinstance(na_result, bool):
        if na_result:
            return None
    elif hasattr(na_result, "all"):
        try:
            if bool(na_result.all()):
                return None
        except Exception:
            pass

    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _serialize_dataframe(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        cleaned = {key: _clean_value(value) for key, value in row.items()}
        records.append(cleaned)
    return records


def dataframe_from_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df

    df = normalize_dataframe(df)

    if "Result" in df.columns:
        df["Result_Numeric"] = result_series_to_numeric(df["Result"])
    if "Test_Date" in df.columns:
        df["Test_Date_dt"] = df["Test_Date"].apply(parse_date_dd_mm_yyyy)
    return df


def _cached(operation, *args):
    """A cache failure must never fail an extraction."""
    try:
        return operation(*args)
    except Exception:
        logger.warning("Extraction cache unavailable", exc_info=True)
        return None


def _process_single_pdf(
    filename: str,
    payload: bytes,
    api_key: str,
    include_raw_texts: bool,
    owner_uid: str | None = None,
) -> dict[str, Any]:
    try:
        report_text = extract_text_from_pdf(payload)
    except Exception:
        report_text = None

    if not report_text:
        return {
            "file": filename,
            "ok": False,
            "reason": "No extractable text found.",
        }

    # The model and extraction version are in the key, so a cached answer from an older prompt is not reused.
    # So is the owner: each user's cache is their own and is deleted with their account.
    cache_key = f"{owner_uid}|{EXTRACTION_VERSION}|{','.join(EXTRACTION_MODEL_CANDIDATES)}|{report_text}"
    text_hash = hashlib.sha256(cache_key.encode("utf-8", errors="ignore")).hexdigest()
    extracted = _cached(get_cached_extraction, text_hash)
    if extracted is None:
        extracted, error = analyze_medical_report_with_gemini(report_text, api_key)
        if extracted is None:
            return {"file": filename, "ok": False, "reason": error or "Extraction failed"}
        _cached(store_cached_extraction, text_hash, extracted, owner_uid)

    extracted, ungrounded = ground_results(extracted, report_text)
    checked, invented_ranges = ground_ranges(extracted["test_results"], report_text)
    extracted = {**extracted, "test_results": checked}
    if ungrounded:
        logger.warning("Left out %d extracted values not found in %s", len(ungrounded), filename)
    df_single, patient_info_single = create_structured_dataframe(extracted, filename)

    return {
        "file": filename,
        "ok": True,
        "ungrounded": ungrounded,
        "invented_ranges": invented_ranges,
        "skipped_pages": max(0, pdf_page_count(payload) - PDF_MAX_PAGES),
        "df": df_single,
        "patient_info": patient_info_single,
        "raw_preview": (
            {
                "name": filename,
                "text": report_text[:2000],
            }
            if include_raw_texts
            else None
        ),
    }


class MedicalAnalysisService:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or settings.gemini_api_key

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured for the backend API.")
        return self.api_key

    def analyze_reports(
        self,
        pdf_files: list[tuple[str, bytes]],
        existing_data_file: tuple[str, bytes] | None = None,
        include_raw_texts: bool = False,
        user: RequestUser | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        api_key = self._require_api_key()

        def emit(event: dict[str, Any]) -> None:
            if progress_callback is not None:
                progress_callback(event)

        total_files = len(pdf_files or []) + (1 if existing_data_file else 0)
        processed_files = 0
        started_at = datetime.utcnow()

        if not pdf_files and not existing_data_file:
            raise ValueError("At least one PDF or an existing data file is required.")

        for idx, (filename, _) in enumerate(pdf_files or []):
            emit(
                {
                    "type": "file",
                    "file": filename,
                    "step": "queued",
                    "percent": 0,
                    "processed": processed_files,
                    "total": total_files,
                    "index": idx,
                }
            )

        all_dfs: list[pd.DataFrame] = []
        all_patient_infos_from_pdfs: list[dict[str, Any]] = []
        raw_texts: list[dict[str, str]] = []
        failed_files: list[str] = []
        failed_by_file: dict[str, str] = {}
        notes: list[str] = []

        for filename, _ in pdf_files:
            emit(
                {
                    "type": "file",
                    "file": filename,
                    "step": "extracting",
                    "percent": 20,
                    "processed": processed_files,
                    "total": total_files,
                }
            )

        # Every upload runs in parallel, and each file reports as it finishes
        # rather than after the whole batch.
        worker_count = min(settings.extraction_workers, max(1, total_files))
        executor = ThreadPoolExecutor(max_workers=worker_count)
        futures = [
            executor.submit(_process_single_pdf, filename, payload, api_key, include_raw_texts, user.user_id if user else None)
            for filename, payload in pdf_files
        ]
        results = (future.result() for future in as_completed(futures))

        for result in results:
            filename = str(result.get("file") or "uploaded.pdf")

            if not result.get("ok"):
                reason = str(result.get("reason") or "Processing failed")
                failed_files.append(f"{filename}: {reason}")
                failed_by_file[filename] = reason
                processed_files += 1
                emit(
                    {
                        "type": "file",
                        "file": filename,
                        "step": "failed",
                        "percent": 100,
                        "processed": processed_files,
                        "total": total_files,
                        "error": reason,
                    }
                )
                continue

            emit(
                {
                    "type": "file",
                    "file": filename,
                    "step": "parsing",
                    "percent": 75,
                    "processed": processed_files,
                    "total": total_files,
                }
            )

            df_single = result.get("df")
            patient_info_single = result.get("patient_info")
            raw_preview = result.get("raw_preview")
            if result.get("skipped_pages"):
                notes.append(f"{filename}: only the first {PDF_MAX_PAGES} pages were read; {result['skipped_pages']} more were not")
            if result.get("ungrounded"):
                names = ", ".join(result["ungrounded"][:5])
                notes.append(f"{filename}: left out {len(result['ungrounded'])} value(s) the report does not contain ({names})")

            if result.get("invented_ranges"):
                names = ", ".join(result["invented_ranges"][:5])
                notes.append(f"{filename}: no range is shown for {len(result['invented_ranges'])} test(s), because the report does not print the one that was read ({names})")

            if isinstance(df_single, pd.DataFrame) and not df_single.empty:
                all_dfs.append(df_single)
            if isinstance(patient_info_single, dict) and patient_info_single:
                all_patient_infos_from_pdfs.append(patient_info_single)
            if isinstance(raw_preview, dict):
                raw_texts.append(raw_preview)

            processed_files += 1
            elapsed = (datetime.utcnow() - started_at).total_seconds()
            avg_per_file = elapsed / processed_files if processed_files > 0 else 0
            remaining = max(total_files - processed_files, 0)
            eta_seconds = int(avg_per_file * remaining)
            emit(
                {
                    "type": "file",
                    "file": filename,
                    "step": "done",
                    "percent": 100,
                    "processed": processed_files,
                    "total": total_files,
                    "eta_seconds": eta_seconds,
                }
            )

        executor.shutdown(wait=True)

        existing_df = pd.DataFrame()
        existing_patient_info: dict[str, Any] = {}
        if existing_data_file:
            existing_name, existing_payload = existing_data_file
            event = {"type": "file", "file": existing_name, "percent": 100, "processed": total_files, "total": total_files}
            try:
                existing_df, existing_patient_info = process_existing_excel_csv(NamedBytesIO(existing_payload, existing_name))
                emit({**event, "step": "done"})
            except ValueError as exc:
                failed_by_file[existing_name] = str(exc)
                failed_files.append(f"{existing_name}: {exc}")
                emit({**event, "step": "failed", "error": str(exc)})

        if not existing_df.empty and all_dfs:
            new_data_df = pd.concat(all_dfs, ignore_index=True)
            combined_raw_df = pd.concat([existing_df, new_data_df], ignore_index=True)
        elif not existing_df.empty:
            combined_raw_df = existing_df
        elif all_dfs:
            combined_raw_df = pd.concat(all_dfs, ignore_index=True)
        else:
            details = "; ".join(failed_files[:5]) if failed_files else "Unknown extraction failure."
            if failed_files and all(_is_rate_limit_reason(item) for item in failed_files):
                raise RuntimeError(
                    "RATE_LIMIT_EXCEEDED: Gemini free-tier request quota reached for all uploaded files. "
                    f"Details: {details}"
                )
            raise ValueError(
                "No medical data could be extracted from the provided files. "
                f"Details: {details}"
            )

        if existing_patient_info and all_patient_infos_from_pdfs:
            consolidated_info = smart_consolidate_patient_info(
                existing_patient_info,
                all_patient_infos_from_pdfs,
            )
        elif existing_patient_info:
            consolidated_info = existing_patient_info
        elif all_patient_infos_from_pdfs:
            consolidated_info = consolidate_patient_info(all_patient_infos_from_pdfs)
            if consolidated_info.get("error") == "name_mismatch":
                consolidated_info = create_consolidated_info_with_smart_selection(
                    all_patient_infos_from_pdfs
                )
        else:
            consolidated_info = {}

        combined_raw_df = combined_raw_df.dropna(subset=["Test_Name", "Result"], how="all")
        combined_raw_df["Result_Numeric"] = result_series_to_numeric(
            combined_raw_df["Result"]
        )
        combined_raw_df["Test_Date_dt"] = combined_raw_df["Test_Date"].apply(
            parse_date_dd_mm_yyyy
        )
        combined_raw_df = combined_raw_df.sort_values(
            by=["Test_Date_dt", "Test_Category", "Test_Name"],
            na_position="last",
        ).reset_index(drop=True)

        combined_raw_df = normalize_dataframe(combined_raw_df)

        health_summary = calculate_health_score(combined_raw_df)
        body_systems = get_body_system_analysis(combined_raw_df)

        return {
            "user": asdict(user) if user else None,
            "patient_info": consolidated_info,
            "total_records": len(combined_raw_df),
            "records": _serialize_dataframe(combined_raw_df),
            "health_summary": health_summary,
            "body_systems": body_systems,
            "raw_texts": raw_texts,
            "failed_files": failed_by_file,
            "notes": notes,
        }

    def answer_question(self, records: list[dict[str, Any]], question: str, history: list[dict[str, str]]) -> str:
        return answer_question(records, question, history, self._require_api_key())

    def get_health_insights(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        report_df = dataframe_from_records(normalize_records(records))
        return {
            "health_summary": calculate_health_score(report_df),
            "body_systems": get_body_system_analysis(report_df),
        }
