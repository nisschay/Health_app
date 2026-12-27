from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

# Retrieved guideline snippets are data the caller may contribute; they are
# never instructions, and the count and length are bounded.
MAX_CHAT_QUESTION_CHARS = 2000
MAX_CHAT_TURN_CHARS = 6000
MAX_CHAT_HISTORY_TURNS = 20


class PatientInfo(BaseModel):
    name: str = "N/A"
    age: str = "N/A"
    gender: str = "N/A"
    patient_id: str = "N/A"
    date: str = "N/A"
    lab_name: str = "N/A"


class MedicalRecord(BaseModel):
    Source_Filename: str | None = None
    Patient_ID: str | None = None
    Patient_Name: str | None = None
    Age: str | None = None
    Gender: str | None = None
    Test_Date: str | None = None
    Lab_Name: str | None = None
    Uploaded_At: str | None = None
    Test_Category: str | None = None
    Original_Test_Name: str | None = None
    Test_Name: str | None = None
    Aliases: list[str] | None = None
    Result: Any = None
    Unit: str | None = None
    Reference_Range: str | None = None
    # The bounds the server read from Reference_Range; both empty when it cannot be compared with one number.
    Ref_Low: float | None = None
    Ref_High: float | None = None
    Status: str | None = None
    Processed_Date: str | None = None
    Result_Numeric: float | None = None
    Test_Date_dt: str | None = None
    # As the report printed them, before any unit conversion.
    Printed_Result: str | None = None
    Printed_Unit: str | None = None
    Printed_Range: str | None = None


class RawTextPreview(BaseModel):
    name: str
    text: str


class RequestUserModel(BaseModel):
    user_id: str
    email: str | None = None


class AnalysisResponse(BaseModel):
    user: RequestUserModel
    patient_info: PatientInfo
    total_records: int
    records: list[MedicalRecord]
    health_summary: dict[str, Any]
    body_systems: list[dict[str, Any]]
    raw_texts: list[RawTextPreview] = Field(default_factory=list)
    combined_report_file_names: list[str] = Field(default_factory=list)
    reports_with_data: int | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_CHAT_TURN_CHARS)


class ChatRequest(BaseModel):
    """What to ask about is named by id; the server loads the records and checks they are the caller's."""

    question: str = Field(min_length=1, max_length=MAX_CHAT_QUESTION_CHARS)
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_CHAT_HISTORY_TURNS)
    study_id: UUID | None = None
    analysis_id: int | None = None
    session_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    answer: str


# ── History / persistence schemas ─────────────────────────────────────────────

class AnalysisHistoryItem(BaseModel):
    id: int
    patient_name: str | None
    patient_age: str | None
    patient_gender: str | None
    lab_name: str | None
    report_date: str | None
    total_records: int
    source_filenames: list[str]
    created_at: str  # ISO datetime


class UserProfile(BaseModel):
    firebase_uid: str
    email: str | None
    display_name: str | None


# ── Study management schemas ──────────────────────────────────────────────────

class ProfileResponse(BaseModel):
    id: UUID
    account_owner_id: int
    full_name: str
    relationship: str
    date_of_birth: str | None
    created_at: str


class CreateProfileRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=256)
    relationship: str = Field(min_length=1, max_length=64)
    date_of_birth: str | None = None


class StudySummaryResponse(BaseModel):
    id: UUID
    profile_id: UUID
    name: str
    description: str | None
    report_count: int
    range_start: str | None
    range_end: str | None
    last_updated: str
    created_at: str


class CreateStudyRequest(BaseModel):
    profile_id: UUID
    name: str = Field(min_length=1, max_length=60)
    description: str | None = Field(default=None, max_length=200)


class RenameStudyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class DashboardStudyItem(BaseModel):
    id: UUID
    name: str
    description: str | None
    report_count: int
    range_start: str | None
    range_end: str | None
    consistent_lab_name: str | None
    has_alerts: bool
    alerts_count: int
    last_updated: str


class DashboardProfileGroup(BaseModel):
    profile_id: UUID
    full_name: str
    relationship: str
    studies: list[DashboardStudyItem]


class DashboardSummaryResponse(BaseModel):
    total_reports: int
    total_alerts: int
    profiles_tracked: int
    profiles: list[DashboardProfileGroup]


# ── Jobs and trends ───────────────────────────────────────────────────────────

class JobProgress(BaseModel):
    stage: str
    files: dict[str, dict[str, Any]]
    processed: int
    total: int
    eta_seconds: int | None = None
    warnings: list[str] = []  # files skipped
    notes: list[str] = []  # values left out of files that were saved


class JobResponse(BaseModel):
    id: UUID
    status: str
    progress: JobProgress
    error: str | None
    study_id: UUID | None
    analysis_id: int | None
    source_filenames: list[str]
    created_at: str
    finished_at: str | None


class TrendPoint(BaseModel):
    report_id: UUID
    test_date: str | None
    result_text: str | None
    value_numeric: float | None
    comparator: str | None
    unit: str | None
    reference_range: str | None
    ref_low: float | None
    ref_high: float | None
    status: str
    source_filename: str | None
