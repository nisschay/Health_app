import type { DashboardProfileGroup, MedicalRecord } from "../api";
import { normalizeStatus, parseNumeric, parseRefRange } from "../results";

/** Made-up people, labs and results. The surname and lab names say so wherever they appear, downloads included. */
export const DEMO_NAME = "Arjun Sample";

type Readings = Record<string, string>;
type Test = [category: string, name: string, printedName: string, unit: string, range: string, readings: Readings];
type Visit = { date: string; lab: string };
type DemoStudy = { id: string; name: string; visits: Visit[]; tests: Test[] };

const CITY = "Sample City Lab";
const CARE = "Sample Care Diagnostics";

const sunita: DemoStudy = {
  id: "demo-sunita",
  name: "Diabetes follow-up",
  visits: [
    { date: "2025-02-11", lab: CITY },
    { date: "2025-08-19", lab: CITY },
    { date: "2026-02-10", lab: CARE },
    { date: "2026-06-16", lab: CITY },
    { date: "2026-11-24", lab: CARE },
  ],
  tests: [
    ["Diabetes & Glucose", "Glycated Haemoglobin (HbA1C)", "HbA1c", "%", "4.0 - 5.6", { "2025-02-11": "8.9", "2025-08-19": "8.4", "2026-02-10": "7.8", "2026-06-16": "7.3", "2026-11-24": "6.9" }],
    ["Diabetes & Glucose", "Fasting Blood Glucose", "Glucose, Fasting", "mg/dL", "70 - 100", { "2025-02-11": "178", "2025-08-19": "161", "2026-02-10": "142", "2026-06-16": "128", "2026-11-24": "118" }],
    ["Kidney Function", "Creatinine", "Creatinine, Serum", "mg/dL", "0.6 - 1.1", { "2025-02-11": "0.9", "2025-08-19": "0.9", "2026-02-10": "1.0", "2026-06-16": "1.1", "2026-11-24": "1.2" }],
    ["Kidney Function", "eGFR", "eGFR (CKD-EPI)", "mL/min/1.73m2", "> 60", { "2025-02-11": "71", "2025-08-19": "70", "2026-02-10": "63", "2026-06-16": "61", "2026-11-24": "56" }],
    ["Kidney Function", "Potassium (K)", "Potassium", "mmol/L", "3.5 - 5.1", { "2025-02-11": "4.4", "2026-02-10": "4.6", "2026-11-24": "4.8" }],
    ["Kidney Function", "Sodium (Na)", "Sodium", "mmol/L", "136 - 145", { "2025-02-11": "139", "2026-02-10": "140", "2026-11-24": "138" }],
    ["Haematology", "Haemoglobin (Hb)", "Hemoglobin", "g/dL", "12.0 - 15.0", { "2025-02-11": "10.8", "2025-08-19": "11.4", "2026-02-10": "12.1", "2026-11-24": "12.4" }],
    ["Haematology", "Platelet Count", "PLT", "/µL", "150000 - 450000", { "2025-02-11": "245000", "2026-02-10": "262000", "2026-11-24": "251000" }],
    ["Lipid Profile", "LDL Cholesterol", "LDL Cholesterol, Direct", "mg/dL", "< 100", { "2025-02-11": "148", "2025-08-19": "131", "2026-02-10": "112", "2026-11-24": "94" }],
    ["Lipid Profile", "HDL Cholesterol", "HDL", "mg/dL", "> 50", { "2025-02-11": "41", "2026-02-10": "46", "2026-11-24": "48" }],
    ["Lipid Profile", "Triglycerides", "Triglycerides", "mg/dL", "< 150", { "2025-02-11": "212", "2025-08-19": "184", "2026-02-10": "156", "2026-11-24": "139" }],
    ["Thyroid Function", "Thyroid Stimulating Hormone (TSH)", "TSH, Ultrasensitive", "µIU/mL", "0.4 - 4.2", { "2025-02-11": "3.1", "2026-02-10": "3.4", "2026-11-24": "3.2" }],
    ["Vitamins & Minerals", "Vitamin B12 (Cobalamin)", "Vitamin B12", "pg/mL", "211 - 911", { "2025-08-19": "187", "2026-02-10": "356", "2026-11-24": "402" }],
    ["Vitamins & Minerals", "25-OH Vitamin D (Total)", "Vitamin D 25-OH", "ng/mL", "30 - 100", { "2025-08-19": "16", "2026-02-10": "24", "2026-11-24": "27" }],
    ["Urinalysis", "Urine Protein", "Protein (Urine)", "", "Nil", { "2025-02-11": "Nil", "2026-02-10": "Nil", "2026-11-24": "Present +" }],
  ],
};

const arjun: DemoStudy = {
  id: "demo-arjun",
  name: "Yearly check-up",
  visits: [
    { date: "2025-10-06", lab: CITY },
    { date: "2026-10-12", lab: CITY },
  ],
  tests: [
    ["Haematology", "Haemoglobin (Hb)", "Hemoglobin", "g/dL", "13.0 - 17.0", { "2025-10-06": "15.1", "2026-10-12": "15.3" }],
    ["Haematology", "Total WBC Count", "TLC", "/µL", "4000 - 11000", { "2025-10-06": "7200", "2026-10-12": "6800" }],
    ["Diabetes & Glucose", "Fasting Blood Glucose", "Glucose, Fasting", "mg/dL", "70 - 100", { "2025-10-06": "92", "2026-10-12": "96" }],
    ["Lipid Profile", "LDL Cholesterol", "LDL Cholesterol, Direct", "mg/dL", "< 100", { "2025-10-06": "96", "2026-10-12": "118" }],
    ["Lipid Profile", "HDL Cholesterol", "HDL", "mg/dL", "> 40", { "2025-10-06": "47", "2026-10-12": "46" }],
    ["Liver Function", "SGPT/ALT", "SGPT (ALT)", "U/L", "< 45", { "2025-10-06": "52", "2026-10-12": "38" }],
    ["Vitamins & Minerals", "25-OH Vitamin D (Total)", "Vitamin D 25-OH", "ng/mL", "30 - 100", { "2025-10-06": "19", "2026-10-12": "33" }],
    ["Thyroid Function", "Thyroid Stimulating Hormone (TSH)", "TSH, Ultrasensitive", "µIU/mL", "0.4 - 4.2", { "2025-10-06": "2.2", "2026-10-12": "2.0" }],
  ],
};

const people = [
  { profile_id: "demo-person-arjun", full_name: DEMO_NAME, relationship: "self", studies: [arjun] },
  { profile_id: "demo-person-sunita", full_name: "Sunita Sample", relationship: "mother", studies: [sunita] },
];

const dayFirst = (iso: string) => iso.split("-").reverse().join("-");
const fileName = (visit: Visit) => `sample-report-${visit.date}.pdf`;

/** The status the server would work out from the printed range. */
function status(value: string, range: string): string {
  const n = parseNumeric(value);
  if (n === null) return value === range ? "Negative" : "Positive";
  const { low, high } = parseRefRange(range);
  return low !== null && n < low ? "Low" : high !== null && n > high ? "High" : "Normal";
}

function records(study: DemoStudy): MedicalRecord[] {
  return study.visits.flatMap((visit) =>
    study.tests
      .filter(([, , , , , readings]) => readings[visit.date] !== undefined)
      .map(([category, name, printedName, unit, range, readings]) => {
        const value = readings[visit.date]!;
        // As many Indian labs print it; the app converts it to one unit and says so.
        const lakh = name === "Platelet Count";
        return {
          Source_Filename: fileName(visit),
          Test_Date: dayFirst(visit.date),
          Lab_Name: visit.lab,
          Uploaded_At: `${visit.date}T18:00:00`,
          Test_Category: category,
          Original_Test_Name: printedName,
          Test_Name: name,
          Aliases: [name],
          Result: value,
          Result_Numeric: parseNumeric(value),
          Unit: unit,
          Reference_Range: range,
          Status: status(value, range),
          Printed_Result: lakh ? String(Number(value) / 100_000) : value,
          Printed_Unit: lakh ? "lakh/cumm" : unit,
          Printed_Range: lakh ? "1.5 - 4.5" : range,
        };
      }),
  );
}

export const demoStudies = people.flatMap((person) =>
  person.studies.map((study) => ({
    id: study.id,
    person: person.full_name,
    files: study.visits.map(fileName),
    lastVisit: study.visits.at(-1)!,
    records: records(study),
  })),
);

export const demoProfiles: DashboardProfileGroup[] = people.map(({ studies, ...person }) => ({
  ...person,
  studies: studies.map((study) => {
    const labs = new Set(study.visits.map((v) => v.lab));
    const flagged = records(study).filter((r) => !["normal", "none"].includes(normalizeStatus(r.Status))).length;
    return {
      id: study.id,
      name: study.name,
      description: null,
      report_count: study.visits.length,
      range_start: study.visits[0]!.date,
      range_end: study.visits.at(-1)!.date,
      consistent_lab_name: labs.size === 1 ? study.visits[0]!.lab : null,
      has_alerts: flagged > 0,
      alerts_count: flagged,
      last_updated: `${study.visits.at(-1)!.date}T18:00:00`,
    };
  }),
}));
