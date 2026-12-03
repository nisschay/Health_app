from __future__ import annotations

import logging
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Bump when normalisation output or the findings built from it change; startup rebuilds older reports.
NORMALIZATION_VERSION = 10

CANONICAL_CATEGORIES = [
    "Haematology",
    "Lipid Profile",
    "Liver Function",
    "Kidney Function",
    "Diabetes & Glucose",
    "Thyroid Function",
    "Vitamins & Minerals",
    "Hormones",
    "Cardiac Markers",
    "Immunology",
    "Urinalysis",
    "Inflammation",
    "Proteins",
    "Other",
]

CATEGORY_PRIORITY: dict[str, int] = {
    "Haematology": 10,
    "Lipid Profile": 10,
    "Liver Function": 10,
    "Kidney Function": 10,
    "Diabetes & Glucose": 10,
    "Thyroid Function": 10,
    "Vitamins & Minerals": 10,
    "Hormones": 10,
    "Cardiac Markers": 10,
    "Immunology": 10,
    "Urinalysis": 10,
    "Inflammation": 10,
    "Proteins": 5,
    "Other": 1,
}

CATEGORY_MAP: dict[str, str] = {
    # Vitamins
    "vitamin b-12": "Vitamins & Minerals",
    "vitamin b12": "Vitamins & Minerals",
    "vitamin d": "Vitamins & Minerals",
    "vitamin levels": "Vitamins & Minerals",
    "vitamin profile": "Vitamins & Minerals",
    "vitamins": "Vitamins & Minerals",
    "minerals": "Vitamins & Minerals",
    "iron profile": "Vitamins & Minerals",
    "iron studies": "Vitamins & Minerals",
    "calcium": "Vitamins & Minerals",
    # Diabetes
    "diabetes": "Diabetes & Glucose",
    "diabetes panel": "Diabetes & Glucose",
    "glucose metabolism": "Diabetes & Glucose",
    "blood sugar": "Diabetes & Glucose",
    "diabetes / glucose metabolism": "Diabetes & Glucose",
    "diabetes markers": "Diabetes & Glucose",
    "hba1c": "Diabetes & Glucose",
    # Liver
    "liver function test": "Liver Function",
    "liver function": "Liver Function",
    "lft": "Liver Function",
    "hepatic": "Liver Function",
    # Kidney
    "kidney function test": "Kidney Function",
    "kidney function": "Kidney Function",
    "renal function": "Kidney Function",
    "kft": "Kidney Function",
    "renal": "Kidney Function",
    # Thyroid
    "thyroid function test": "Thyroid Function",
    "thyroid profile": "Thyroid Function",
    "thyroid": "Thyroid Function",
    "tft": "Thyroid Function",
    # Lipids
    "lipid profile": "Lipid Profile",
    "lipids": "Lipid Profile",
    "cholesterol": "Lipid Profile",
    # Haematology
    "haematology": "Haematology",
    "hematology": "Haematology",
    "cbc": "Haematology",
    "complete blood count": "Haematology",
    "blood count": "Haematology",
    # Hormones
    "hormone": "Hormones",
    "hormones": "Hormones",
    "hormone profile": "Hormones",
    "sex hormones": "Hormones",
    "reproductive hormones": "Hormones",
    # Cardiac
    "cardiac risk markers": "Cardiac Markers",
    "cardiac markers": "Cardiac Markers",
    "cardiac": "Cardiac Markers",
    "heart": "Cardiac Markers",
    # Inflammation
    "inflammation marker": "Inflammation",
    "inflammation markers": "Inflammation",
    "inflammatory": "Inflammation",
    "crp": "Inflammation",
    # Proteins
    "proteins": "Proteins",
    "protein profile": "Proteins",
    # Immunology
    "immunology": "Immunology",
    "immune": "Immunology",
    "serology": "Immunology",
    # Urine
    "urinalysis": "Urinalysis",
    "urine": "Urinalysis",
    "urine routine": "Urinalysis",
    "urine analysis": "Urinalysis",
    # Additional observed categories
    "electrolytes": "Kidney Function",
    "blood glucose": "Diabetes & Glucose",
    "biochemistry": "Other",
    "bone health": "Vitamins & Minerals",
    "other": "Other",
}

TEST_NAME_MAP: dict[str, str] = {
    "sgot": "Aspartate Aminotransferase (SGOT/AST)",
    "ast": "Aspartate Aminotransferase (SGOT/AST)",
    "aspartate aminotransferase": "Aspartate Aminotransferase (SGOT/AST)",
    "sgot/ast": "Aspartate Aminotransferase (SGOT/AST)",
    "sgpt": "Alanine Aminotransferase (SGPT/ALT)",
    "alt": "Alanine Aminotransferase (SGPT/ALT)",
    "alanine aminotransferase": "Alanine Aminotransferase (SGPT/ALT)",
    "sgpt/alt": "Alanine Aminotransferase (SGPT/ALT)",
    "alt/sgpt": "Alanine Aminotransferase (SGPT/ALT)",
    "hba1c": "Glycated Haemoglobin (HbA1C)",
    "glycated haemoglobin": "Glycated Haemoglobin (HbA1C)",
    "haemoglobin a1c": "Glycated Haemoglobin (HbA1C)",
    "25-oh vitamin d": "25-OH Vitamin D (Total)",
    "25 oh vitamin d": "25-OH Vitamin D (Total)",
    "vitamin d 25-oh": "25-OH Vitamin D (Total)",
    "vitamin d 25 oh": "25-OH Vitamin D (Total)",
    "vitamin d 25 hydroxy": "25-OH Vitamin D (Total)",
    "vitamin d total": "25-OH Vitamin D (Total)",
    "vitamin d3": "25-OH Vitamin D (Total)",
    "cholecalciferol": "25-OH Vitamin D (Total)",
    "25 oh cholecalciferol": "25-OH Vitamin D (Total)",
    "ldl": "LDL Cholesterol",
    "ldl cholesterol": "LDL Cholesterol",
    "low density lipoprotein": "LDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "hdl cholesterol": "HDL Cholesterol",
    "high density lipoprotein": "HDL Cholesterol",
    "tsh": "Thyroid Stimulating Hormone (TSH)",
    "tsh ultrasensitive": "Thyroid Stimulating Hormone (TSH)",
    "ultrasensitive tsh": "Thyroid Stimulating Hormone (TSH)",
    "thyroid stimulating hormone": "Thyroid Stimulating Hormone (TSH)",
    "t3": "Triiodothyronine (T3)",
    "t4": "Thyroxine (T4)",
    "free t3": "Free Triiodothyronine (fT3)",
    "free t4": "Free Thyroxine (fT4)",
    "creatinine": "Serum Creatinine",
    "serum creatinine": "Serum Creatinine",
    "bun": "Blood Urea Nitrogen (BUN)",
    "blood urea nitrogen": "Blood Urea Nitrogen (BUN)",
    "vitamin b12": "Vitamin B12 (Cobalamin)",
    "vitamin b-12": "Vitamin B12 (Cobalamin)",
    "cobalamin": "Vitamin B12 (Cobalamin)",
    "cyanocobalamin": "Vitamin B12 (Cobalamin)",
    "ferritin": "Serum Ferritin",
    "serum ferritin": "Serum Ferritin",
    "haemoglobin": "Haemoglobin (Hb)",
    "hemoglobin": "Haemoglobin (Hb)",
    "hb": "Haemoglobin (Hb)",
    "triglycerides": "Triglycerides",
    "trigs": "Triglycerides",
    "tg": "Triglycerides",
    "glucose": "Blood Glucose",  # see _glucose_name: only a name that says fasting is called fasting
    "fasting glucose": "Fasting Blood Glucose",
    "fasting blood sugar": "Fasting Blood Glucose",
    "fbs": "Fasting Blood Glucose",
    "mean platelet volume": "Mean Platelet Volume (MPV)",
    "mpv": "Mean Platelet Volume (MPV)",
    "platelet distribution width": "Platelet Distribution Width (PDW)",
    "pdw": "Platelet Distribution Width (PDW)",
    "rdw": "RDW (RBC Histogram)",
    "rdw rbc histogram": "RDW (RBC Histogram)",
    "rbc": "Red Blood Cell Count (RBC)",
    "red blood cell count": "Red Blood Cell Count (RBC)",
    "total rbc": "Red Blood Cell Count (RBC)",
    "rbc count": "Red Blood Cell Count (RBC)",
    "rbc electrical impedance": "Red Blood Cell Count (RBC)",
    "total leucocyte count": "Total WBC Count",
    "total leucocytes count": "Total WBC Count",
    "total wbc count": "Total WBC Count",
    "wbc": "Total WBC Count",
    "tlc": "Total WBC Count",
    "cholesterol total": "Total Cholesterol",
    "cholesterol-total": "Total Cholesterol",
    "protein total": "Total Protein",
    "proteins total": "Total Protein",
    "bilirubin direct": "Bilirubin Direct (Conjugated)",
    "bilirubin conjugated": "Bilirubin Direct (Conjugated)",
    "malaria parasite": "Malarial Parasite Screen",
    "malarial parasite": "Malarial Parasite Screen",
    "r a test": "Rheumatoid Factor (RA)",
    "rheumatoid factor": "Rheumatoid Factor (RA)",
    "rheumatoid factor ra test": "Rheumatoid Factor (RA)",

    # Haematology - cell counts and differentials
    "hematocrit": "Haematocrit (HCT/PCV)",
    "hematocrit (pcv)": "Haematocrit (HCT/PCV)",
    "pcv(calc)": "Haematocrit (HCT/PCV)",
    "lymphocytes": "Lymphocytes %",
    "lymphocyte": "Lymphocytes %",
    "lymphocytes percentage": "Lymphocytes %",
    "lymphocytes - absolute count": "Lymphocytes (Absolute)",
    "lymphocytes-absolute count": "Lymphocytes (Absolute)",
    "lymphocytes absolute count": "Lymphocytes (Absolute)",
    "neutrophils": "Neutrophils %",
    "neutrophil": "Neutrophils %",
    "neutrophils percentage": "Neutrophils %",
    "neutrophils - absolute count": "Neutrophils (Absolute)",
    "neutrophils-absolute count": "Neutrophils (Absolute)",
    "neutrophil absolute": "Neutrophils (Absolute)",
    "neutrophil (absolute)": "Neutrophils (Absolute)",
    "eosinophils": "Eosinophils %",
    "eosinophil": "Eosinophils %",
    "eosinophils percentage": "Eosinophils %",
    "eosinophils - absolute count": "Eosinophils (Absolute)",
    "eosinophil (absolute)": "Eosinophils (Absolute)",
    "eosinophils-absolute count": "Eosinophils (Absolute)",
    "basophils": "Basophils %",
    "basophil": "Basophils %",
    "basophils percentage": "Basophils %",
    "basophils - absolute count": "Basophils (Absolute)",
    "basophil (absolute)": "Basophils (Absolute)",
    "basophils-absolute count": "Basophils (Absolute)",
    "monocytes": "Monocytes %",
    "monocytes percentage": "Monocytes %",
    "monocytes - absolute count": "Monocytes (Absolute)",
    "monocytes absolute": "Monocytes (Absolute)",
    "monocytes (absolute)": "Monocytes (Absolute)",
    "monocytes-absolute count": "Monocytes (Absolute)",
    "band cell": "Band Cells %",
    "platelet count": "Platelet Count",
    "platelets": "Platelet Count",
    "platelet (smear study)": "Platelet Count (Smear)",
    "neut/lympho ratio (nlr)": "Neutrophil/Lymphocyte Ratio (NLR)",
    "neut/lympho ratio nlr": "Neutrophil/Lymphocyte Ratio (NLR)",
    "immature granulocyte percentage": "Immature Granulocytes %",
    "immature granulocyte percentage(ig%)": "Immature Granulocytes %",
    "immature granulocyte percentage (ig%)": "Immature Granulocytes %",
    "immature granulocytes (ig)": "Immature Granulocytes (Absolute)",
    "nucleated red blood cells": "Nucleated RBC",
    "nucleated red blood cells %": "Nucleated RBC %",
    "platelet to large cell ratio (plcr)": "Platelet Large Cell Ratio (PLCR)",
    "platelet to large cell ratio plcr": "Platelet Large Cell Ratio (PLCR)",
    "plateletcrit (pct)": "Plateletcrit (PCT)",
    "plateletcrit pct": "Plateletcrit (PCT)",
    "red cell distribution width index (rdwi)": "RDW Index (RDWI)",
    "mentzer index": "Mentzer Index",
    "mch (calc)": "MCH",
    "mean corpuscular haemoglobin": "MCH",
    "mchc (calc)": "MCHC",
    "mean corp.hemo.conc(mchc)": "MCHC",
    "mcv (rbc histogram)": "Mean Corpuscular Volume (MCV)",
    "mean corpuscular volume (mcv)": "Mean Corpuscular Volume (MCV)",
    "mean corpuscular volume (mcv) ": "Mean Corpuscular Volume (MCV)",
    "mean corpuscular volume": "Mean Corpuscular Volume (MCV)",

    # Liver Function
    "albumin": "Albumin",
    "albumin - serum": "Albumin",
    "albumin serum": "Albumin",
    "globulin": "Globulin",
    "serum globulin": "Globulin",
    "albumin/globulin ratio (a/g ratio)": "Albumin/Globulin Ratio (A/G)",
    "albumin/globulin ratio": "Albumin/Globulin Ratio (A/G)",
    "a/g ratio": "Albumin/Globulin Ratio (A/G)",
    "serum alb/globulin ratio": "Albumin/Globulin Ratio (A/G)",
    "alb creat ratio": "Albumin/Creatinine Ratio",
    "alkaline phosphatase (alp)": "Alkaline Phosphatase (ALP)",
    "alkaline phosphatase": "Alkaline Phosphatase (ALP)",
    "gamma glutamyl transferase": "Gamma-Glutamyl Transferase (GGT)",
    "gamma glutamyl transferase (ggt)": "Gamma-Glutamyl Transferase (GGT)",
    "bilirubin total": "Bilirubin Total",
    "bilirubin - total": "Bilirubin Total",
    "bilirubin (indirect)": "Bilirubin Indirect",
    "bilirubin indirect": "Bilirubin Indirect",
    "bilirubin unconjugated": "Bilirubin Indirect",

    # Vitamins & Minerals
    "calcium": "Calcium",
    "iron": "Serum Iron",
    "total iron binding capacity (tibc)": "Total Iron Binding Capacity (TIBC)",
    "total iron binding capacity": "Total Iron Binding Capacity (TIBC)",
    "unsat.iron-binding capacity(uibc)": "Unsaturated Iron-Binding Capacity (UIBC)",
    "% transferrin saturation": "Transferrin Saturation %",
    "transferrin saturation": "Transferrin Saturation %",
    "folate": "Folate (Folic Acid)",
    "magnesium": "Magnesium",
    "phosphorous": "Phosphorus",

    # Electrolytes
    "sodium": "Sodium (Na)",
    "potassium": "Potassium (K)",
    "chloride": "Chloride (Cl)",

    # Kidney
    "uric acid": "Uric Acid",
    "est. glomerular filtration rate (egfr)": "eGFR (Estimated)",
    "egfr": "eGFR (Estimated)",
    "microalbuminuria": "Microalbuminuria",

    # Lipids
    "vldl": "VLDL Cholesterol",
    "vldl cholesterol": "VLDL Cholesterol",
    "apolipoprotein - a1 (apo-a1)": "Apolipoprotein A1 (Apo-A1)",
    "apolipoprotein-a1 apo-a1": "Apolipoprotein A1 (Apo-A1)",
    "apolipoprotein - b (apo-b)": "Apolipoprotein B (Apo-B)",
    "apolipoprotein-b apo-b": "Apolipoprotein B (Apo-B)",
    "apo b / apo a1 ratio (apo b/a1)": "Apo B/A1 Ratio",
    "apo b/apo a1 ratio": "Apo B/A1 Ratio",
    "apo b/apo a1 ratio apo b/a1": "Apo B/A1 Ratio",
    "lipoprotein (a) [lp(a)]": "Lipoprotein (a) [Lp(a)]",

    # Hormones / Markers
    "testosterone": "Testosterone",
    "insulin fasting": "Insulin (Fasting)",
    "prostate specific antigen (psa)": "PSA (Total)",
    "carcino embryonic antigen (cea)": "CEA (Carcinoembryonic Antigen)",
    "anti ccp (accp)": "Anti-CCP Antibodies",
    "anti nuclear antibodies (ana)": "ANA (Anti-Nuclear Antibodies)",
    "high sensitivity c-reactive protein (hs-crp)": "hs-CRP",

    # Spellings seen on real reports that used to start a second trend line.
    "alanine transaminase": "Alanine Aminotransferase (SGPT/ALT)",
    "alanine transaminase (sgpt)": "Alanine Aminotransferase (SGPT/ALT)",
    "aspartate aminotransferase (sgot)": "Aspartate Aminotransferase (SGOT/AST)",
    "aspartate transaminase": "Aspartate Aminotransferase (SGOT/AST)",
    "aspartate transaminase (sgot)": "Aspartate Aminotransferase (SGOT/AST)",
    "basophil (abs)": "Basophils (Absolute)",
    "eosinophil (abs)": "Eosinophils (Absolute)",
    "eosinophils absolute count": "Eosinophils (Absolute)",
    "lymphocyte (abs)": "Lymphocytes (Absolute)",
    "lymphocyte (absolute)": "Lymphocytes (Absolute)",
    "monocytes (abs)": "Monocytes (Absolute)",
    "neutrophil (abs)": "Neutrophils (Absolute)",
    "neutrophils absolute count": "Neutrophils (Absolute)",
    "lymphocyte percentage": "Lymphocytes %",
    "neutrophil %": "Neutrophils %",
    "monocytes %": "Monocytes %",
    "eosinophils %": "Eosinophils %",
    "basophils %": "Basophils %",
    "lymphocytes %": "Lymphocytes %",
    "25 oh cholecalciferol (d2+d3)": "25-OH Vitamin D (Total)",
    "vitamin d (25-oh)": "25-OH Vitamin D (Total)",
    "glyco hemoglobin (hba1c)": "Glycated Haemoglobin (HbA1C)",
    "glycosylated hemoglobin": "Glycated Haemoglobin (HbA1C)",
    "glycosylated haemoglobin": "Glycated Haemoglobin (HbA1C)",
    "hba1c-glycosylated hemoglobin": "Glycated Haemoglobin (HbA1C)",
    "hba1c - (hplc)": "Glycated Haemoglobin (HbA1C)",
    "hba1c (hplc)": "Glycated Haemoglobin (HbA1C)",
    "hdl cholesterol - direct": "HDL Cholesterol",
    "ldl cholesterol - direct": "LDL Cholesterol",
    "cholesterol": "Total Cholesterol",
    "triglyceride": "Triglycerides",
    "chol/hdl": "Total Cholesterol/HDL Ratio",
    "tc/hdl cholesterol ratio": "Total Cholesterol/HDL Ratio",
    "total cholesterol/hdl ratio": "Total Cholesterol/HDL Ratio",
    "ldl/hdl ratio": "LDL/HDL Ratio",
    "trig/hdl ratio": "Triglycerides/HDL Ratio",
    "creatinine - serum": "Serum Creatinine",
    "creatinine (serum)": "Serum Creatinine",
    "jaffe s.creatinine": "Serum Creatinine",
    "s.creatinine": "Serum Creatinine",
    # Urea is about twice BUN for the same blood: one trend line would jump between them.
    "urea": "Urea",
    "blood urea": "Urea",
    "serum urea": "Urea",
    "urea (calculated)": "Urea",
    "bun (blood urea nitrogen)": "Blood Urea Nitrogen (BUN)",
    "bun/sr.creatinine ratio": "BUN/Creatinine Ratio",
    "bun / sr.creatinine ratio": "BUN/Creatinine Ratio",
    "urea/sr.creatinine ratio": "Urea/Creatinine Ratio",
    "urea / sr.creatinine ratio": "Urea/Creatinine Ratio",
    "pcv": "Haematocrit (HCT/PCV)",
    "proteins": "Total Protein",
    "protein - total": "Total Protein",
    "mean corpuscular hemoglobin": "MCH",
    "mean corpuscular hemoglobin (mch)": "MCH",
    "total leucocytes count (wbc)": "Total WBC Count",
    "total thyroxine (t4)": "Thyroxine (T4)",
    "t4, total": "Thyroxine (T4)",
    "total triiodothyronine (t3)": "Triiodothyronine (T3)",
    "t3, total": "Triiodothyronine (T3)",
    "vitamin b - 12": "Vitamin B12 (Cobalamin)",
    "vitamin b - 12 level": "Vitamin B12 (Cobalamin)",
    "vitamin b12 level": "Vitamin B12 (Cobalamin)",
    # The % width a lab prints under the RBC histogram is the CV; RDW-SD (fL) stays its own test.
    "rdw-cv": "RDW (RBC Histogram)",
    "red cell distribution width (rdw-cv)": "RDW (RBC Histogram)",
    "sgot/sgpt ratio": "SGOT/SGPT Ratio",

    # Urinalysis. A urine reading is named by _urine_name; these only mark names that mean urine.
    "colour": "Colour (Urine)",
    "transparency": "Appearance (Urine)",
    "appearance": "Appearance (Urine)",
    "sp.gravity": "Specific Gravity (Urine)",
    "specific gravity": "Specific Gravity (Urine)",
    "ph": "pH (Urine)",
    "reaction (ph)": "pH (Urine)",
    "leucocytes (esterase)": "Leucocyte Esterase (Urine)",
    "ketone bodies": "Ketones (Urine)",
    "ketone bodies urine": "Ketones (Urine)",
    "urobilinogen": "Urobilinogen (Urine)",
    "nitrite": "Nitrite (Urine)",
    "epithelial cell": "Epithelial Cells (Urine)",
    "epithelial cells": "Epithelial Cells (Urine)",
    "pus cells": "Pus Cells (Urine)",
    "pus cells (wbcs)": "Pus Cells (Urine)",
    "crystals": "Crystals (Urine)",
    "cast": "Casts (Urine)",
    "casts": "Casts (Urine)",
    "mucus": "Mucus (Urine)",
    "amorphous deposits": "Amorphous Deposits (Urine)",
}

# Each known test has one category, whatever section heading the model copied.
# A heading put total RBC and total bilirubin under Urinalysis on two real reports.
_CATEGORY_TESTS: dict[str, tuple[str, ...]] = {
    "Haematology": (
        "Haemoglobin (Hb)", "Red Blood Cell Count (RBC)", "Total WBC Count", "Platelet Count",
        "Platelet Count (Smear)", "Haematocrit (HCT/PCV)", "Mean Corpuscular Volume (MCV)", "MCH", "MCHC",
        "RDW (RBC Histogram)", "RDW Index (RDWI)", "Mentzer Index", "Mean Platelet Volume (MPV)",
        "Platelet Distribution Width (PDW)", "Platelet Large Cell Ratio (PLCR)", "Plateletcrit (PCT)",
        "Neutrophils %", "Lymphocytes %", "Monocytes %", "Eosinophils %", "Basophils %", "Band Cells %",
        "Neutrophils (Absolute)", "Lymphocytes (Absolute)", "Monocytes (Absolute)", "Eosinophils (Absolute)",
        "Basophils (Absolute)", "Immature Granulocytes %", "Immature Granulocytes (Absolute)",
        "Neutrophil/Lymphocyte Ratio (NLR)", "Nucleated RBC", "Nucleated RBC %", "Malarial Parasite Screen",
    ),
    "Lipid Profile": (
        "Total Cholesterol", "HDL Cholesterol", "LDL Cholesterol", "VLDL Cholesterol", "Triglycerides",
        "Total Cholesterol/HDL Ratio", "LDL/HDL Ratio", "Triglycerides/HDL Ratio", "Apolipoprotein A1 (Apo-A1)",
        "Apolipoprotein B (Apo-B)", "Apo B/A1 Ratio", "Lipoprotein (a) [Lp(a)]",
    ),
    "Liver Function": (
        "Aspartate Aminotransferase (SGOT/AST)", "Alanine Aminotransferase (SGPT/ALT)", "SGOT/SGPT Ratio",
        "Alkaline Phosphatase (ALP)", "Gamma-Glutamyl Transferase (GGT)", "Bilirubin Total",
        "Bilirubin Direct (Conjugated)", "Bilirubin Indirect", "Albumin", "Globulin",
        "Albumin/Globulin Ratio (A/G)",
    ),
    "Kidney Function": (
        "Serum Creatinine", "Urea", "Blood Urea Nitrogen (BUN)", "BUN/Creatinine Ratio", "Urea/Creatinine Ratio",
        "Uric Acid", "eGFR (Estimated)", "Sodium (Na)", "Potassium (K)", "Chloride (Cl)",
        "Albumin/Creatinine Ratio", "Microalbuminuria",
    ),
    "Diabetes & Glucose": (
        "Blood Glucose", "Fasting Blood Glucose", "Post-Prandial Blood Glucose", "Random Blood Glucose",
        "Estimated Average Glucose (eAG)", "Glycated Haemoglobin (HbA1C)", "Insulin (Fasting)",
    ),
    "Thyroid Function": (
        "Thyroid Stimulating Hormone (TSH)", "Triiodothyronine (T3)", "Thyroxine (T4)",
        "Free Triiodothyronine (fT3)", "Free Thyroxine (fT4)",
    ),
    "Vitamins & Minerals": (
        "25-OH Vitamin D (Total)", "Vitamin B12 (Cobalamin)", "Folate (Folic Acid)", "Serum Iron",
        "Serum Ferritin", "Total Iron Binding Capacity (TIBC)", "Unsaturated Iron-Binding Capacity (UIBC)",
        "Transferrin Saturation %", "Calcium", "Magnesium", "Phosphorus",
    ),
    "Hormones": ("Testosterone",),
    "Cardiac Markers": (),
    "Immunology": (
        "Rheumatoid Factor (RA)", "Anti-CCP Antibodies", "ANA (Anti-Nuclear Antibodies)",
        "PSA (Total)", "CEA (Carcinoembryonic Antigen)",
    ),
    "Inflammation": ("hs-CRP",),
    "Proteins": ("Total Protein",),
}
TEST_CATEGORIES: dict[str, str] = {test: category for category, tests in _CATEGORY_TESTS.items() for test in tests}

# Known tests also measured in urine. A number under a Urinalysis heading may be either,
# so for these the heading decides; every other known test is blood whatever the heading says.
_MEASURED_IN_URINE_TOO = frozenset({
    "Blood Glucose", "Serum Creatinine", "Albumin", "Total Protein", "Calcium", "Magnesium", "Phosphorus",
    "Sodium (Na)", "Potassium (K)", "Chloride (Cl)", "Urea", "Uric Acid", "Microalbuminuria",
    "Albumin/Creatinine Ratio",
})

# Urine names, first match wins: red and white cells before "blood", esterase before leucocytes.
_URINE_NAMES = tuple(
    (re.compile(pattern), name)
    for pattern, name in (
        (r"\b(?:rbcs?|red blood cells?|red cells?|erythrocytes?)\b", "Red Blood Cells"),
        (r"\besterase\b", "Leucocyte Esterase"),
        (r"\b(?:pus cells?|wbcs?|white blood cells?|leu[ck]ocytes?)\b", "Pus Cells"),
        (r"\b(?:occult blood|blood|haemoglobin|hemoglobin)\b", "Blood"),
        (r"\b(?:glucose|sugar)\b", "Glucose"),
        (r"\b(?:micro\s?albumin|albumin)\b", "Albumin"),
        (r"\bproteins?\b", "Protein"),
        (r"\b(?:ketones?|ketone bodies|acetone)\b", "Ketones"),
        (r"\b(?:specific gravity|sp\.?\s?gravity|sp\.?\s?gr)\b", "Specific Gravity"),
        (r"\b(?:ph|reaction)\b", "pH"),
        (r"\bcolou?r\b", "Colour"),
        (r"\b(?:appearance|transparency|clarity|turbidity)\b", "Appearance"),
        (r"\bnitrites?\b", "Nitrite"),
        (r"\burobilinogen\b", "Urobilinogen"),
        (r"\bbilirubin\b", "Bilirubin"),
        (r"\bepithelial\b", "Epithelial Cells"),
        (r"\bcasts?\b", "Casts"),
        (r"\bcrystals?\b", "Crystals"),
        (r"\bmucus|mucous\b", "Mucus"),
        (r"\bbacteria\b", "Bacteria"),
        (r"\b(?:yeast|budding)\b", "Yeast Cells"),
        (r"\bamorphous\b", "Amorphous Deposits"),
        (r"\b(?:quantity|volume)\b", "Volume"),
    )
)
# Flow cytometry counts cells per microlitre, a microscope per high-power field: two trend lines.
_FLOW_CYTOMETRY = re.compile(r"flow\s*cytometr|flowcytometr")
_URINE_NAME_NOISE = re.compile(r"\b(?:urine|microscopic|microscopy|routine|examination|exam|test|physical|chemical)\b")

TEST_CATEGORY_HINTS: dict[str, str] = {
    "aspartate aminotransferase": "Liver Function",
    "sgot/ast": "Liver Function",
    "ldl cholesterol": "Lipid Profile",
    "total leucocyte count": "Haematology",
    "albumin": "Liver Function",
    "albumin/globulin ratio": "Liver Function",
    "globulin": "Liver Function",
    "triglycerides": "Lipid Profile",
    "calcium": "Vitamins & Minerals",
    "malarial parasite": "Haematology",
    "rheumatoid factor": "Immunology",
}

MUST_NOT_MERGE_RAW = [
    ("globulin", "albumin/globulin ratio"),
    ("albumin", "albumin/globulin ratio"),
    ("albumin", "alb creat ratio"),
    ("creatinine", "alb creat ratio"),
    ("iron", "total iron binding capacity"),
    ("iron", "transferrin saturation"),
    ("iron", "unsat iron-binding capacity"),
    ("apolipoprotein-a1", "apolipoprotein-b"),
    ("apo-a1", "apo-b"),
    ("apolipoprotein a", "apolipoprotein b"),
    ("bilirubin total", "bilirubin direct"),
    ("bilirubin total", "bilirubin indirect"),
    ("bilirubin total", "bilirubin conjugated"),
    ("bilirubin direct", "bilirubin indirect"),
    ("bilirubin conjugated", "bilirubin unconjugated"),
    ("neutrophils", "neut/lympho ratio"),
    ("neutrophil", "neut/lympho ratio"),
    ("prostate specific antigen", "free psa"),
    ("t3", "t4"),
    ("free t3", "free t4"),
    ("t3", "tsh"),
    ("t4", "tsh"),
]

_warned_categories: set[str] = set()
_warned_tests: set[str] = set()
_warned_other_category_tests: set[str] = set()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


NORMALIZATION_ALIAS_WHITELIST_ONLY = _as_bool(
    os.getenv("NORMALIZATION_ALIAS_WHITELIST_ONLY"),
    default=True,
)


def _normalize_lookup_key(raw: str) -> str:
    key = raw.lower().strip()
    key = re.sub(r"[()\[\]]", " ", key)
    key = re.sub(r"\\+", " ", key)
    key = re.sub(r"[_]+", " ", key)
    key = re.sub(r"\s*/\s*", " / ", key)
    key = re.sub(r"[^a-z0-9%\-&/+,.\s]", " ", key)  # % separates a percentage from its absolute count
    key = re.sub(r"\s+", " ", key)
    return key.strip(" -")


def _build_alias_index() -> tuple[dict[str, str], dict[str, str]]:
    by_normalized: dict[str, str] = {}
    by_compact: dict[str, str] = {}
    # Index every alias and every canonical name under the same cleaning the
    # lookup applies to input. Without this, an alias like "prostate specific
    # antigen (psa)" was unreachable, and normalising twice changed the name.
    canonicals = set(TEST_NAME_MAP.values())
    entries = (
        list(TEST_NAME_MAP.items())
        + [(_normalize_test_map_key(alias), canonical) for alias, canonical in TEST_NAME_MAP.items()]
        + [(c, c) for c in canonicals]
        + [(_normalize_test_map_key(c), c) for c in canonicals]
    )
    for map_key, canonical in entries:
        normalized_key = _normalize_lookup_key(map_key)
        if normalized_key:
            by_normalized.setdefault(normalized_key, canonical)
            by_compact.setdefault(_compact(normalized_key), canonical)
        by_compact.setdefault(_compact(map_key), canonical)
    return by_normalized, by_compact


def _canonical_from_lookup(value: str) -> str | None:
    lookup_key = _normalize_lookup_key(value)
    return _ALIASES_BY_NORMALIZED.get(lookup_key) or _ALIASES_BY_COMPACT.get(_compact(lookup_key))


def _titlecase_fallback(raw: str) -> str:
    words = [part for part in re.split(r"\s+", raw.strip()) if part]
    return " ".join(word.capitalize() if len(word) > 4 else word.upper() for word in words)


def _unique_strings(values: list[str | None]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        if text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def _coerce_aliases(value: Any) -> list[str]:
    if isinstance(value, list):
        return _unique_strings([str(item) for item in value])
    if isinstance(value, str):
        if not value.strip():
            return []
        return [value.strip()]
    return []


def _tokenize(value: str) -> list[str]:
    tokens = [token for token in re.split(r"[\s\-/,\.]+", value.lower()) if token]
    return tokens


def _initials(value: str) -> str:
    tokens = _tokenize(value)
    return "".join(token[0] for token in tokens if token)


def _compact(value: str) -> str:
    return re.sub(r"[\s\-/,\.]+", "", value.lower())


def structural_clean(raw: str | None) -> str:
    if raw is None:
        return "unknown test"

    cleaned = str(raw).lower().strip()
    if not cleaned:
        return "unknown test"

    qualifier_pattern = re.compile(
        r"\s*\(\s*(urine|serum|plasma|blood|routine|total|electrical\s+impedance|rbc\s+histogram|appearance)\s*\)",
        flags=re.IGNORECASE,
    )
    cleaned = qualifier_pattern.sub("", cleaned)

    abbr_pattern = re.compile(r"\(\s*([a-z]{2,6})\s*\)", flags=re.IGNORECASE)

    source = cleaned

    def _replace_abbr(match: re.Match[str]) -> str:
        abbr = match.group(1).lower().strip()
        base_segment = source[: match.start()].strip()
        base_tokens = [token for token in re.split(r"\s+", base_segment) if token]
        initials = "".join(token[0] for token in base_tokens if token)
        compact_base = "".join(base_tokens)
        if (initials and abbr in initials) or (compact_base and abbr in compact_base):
            return ""
        return match.group(0)

    cleaned = abbr_pattern.sub(_replace_abbr, source)
    cleaned = cleaned.replace("(", " ").replace(")", " ")
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"[^a-z0-9%\-/,\.\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned or "unknown test"


def _normalized_blocklist_key(value: str) -> str:
    cleaned = structural_clean(value)
    cleaned = re.sub(r"[\-/,\.]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_blocklisted(a: str, b: str) -> bool:
    a_norm = _normalized_blocklist_key(a)
    b_norm = _normalized_blocklist_key(b)
    shorter, longer = (a_norm, b_norm) if len(a_norm) <= len(b_norm) else (b_norm, a_norm)
    return any(
        (p1 in shorter and p2 in longer) or (p2 in shorter and p1 in longer)
        for p1, p2 in _MUST_NOT_MERGE
    )


def are_same_test(a: str, b: str) -> bool:
    a_key = structural_clean(a)
    b_key = structural_clean(b)

    if a_key == b_key:
        return True

    if NORMALIZATION_ALIAS_WHITELIST_ONLY:
        a_canonical = _canonical_from_lookup(a_key)
        b_canonical = _canonical_from_lookup(b_key)
        return bool(a_canonical and b_canonical and a_canonical == b_canonical)

    # Hard blocklist first: these pairs must never merge regardless of similarity.
    if _is_blocklisted(a_key, b_key):
        return False

    # Structural rule 1: ratio tests should not merge with non-ratio tests.
    a_is_ratio = "ratio" in a_key or "/" in a_key
    b_is_ratio = "ratio" in b_key or "/" in b_key
    if a_is_ratio != b_is_ratio:
        return False

    # Structural rule 2: percentage and absolute count represent different measurements.
    a_is_percent = "percent" in a_key or a_key.endswith("%") or "(%)" in a_key
    b_is_percent = "percent" in b_key or b_key.endswith("%") or "(%)" in b_key
    a_is_absolute = bool(re.search(r"(?:absolute|count|(?:\\u00d7|x)10|10\^)", a_key))
    b_is_absolute = bool(re.search(r"(?:absolute|count|(?:\\u00d7|x)10|10\^)", b_key))
    if (a_is_percent and b_is_absolute) or (b_is_percent and a_is_absolute):
        return False

    # Structural rule 3: bilirubin qualifiers are distinct analytes.
    bilirubin_qualifiers = ["direct", "indirect", "total", "conjugated", "unconjugated"]
    if "bilirubin" in a_key and "bilirubin" in b_key:
        a_qualifier = next((q for q in bilirubin_qualifiers if q in a_key), None)
        b_qualifier = next((q for q in bilirubin_qualifiers if q in b_key), None)
        if a_qualifier and b_qualifier and a_qualifier != b_qualifier:
            return False
        if (a_qualifier and not b_qualifier) or (b_qualifier and not a_qualifier):
            return False

    initials_a = _initials(a_key)
    initials_b = _initials(b_key)
    compact_a = _compact(a_key)
    compact_b = _compact(b_key)
    if compact_a == initials_b or compact_b == initials_a:
        return True

    # Structural rule 4: token overlap applies only when both names have at least 2 meaningful tokens.
    tokens_a = [token for token in _tokenize(a_key) if len(token) > 2]
    tokens_b = [token for token in _tokenize(b_key) if len(token) > 2]
    if len(tokens_a) >= 2 and len(tokens_b) >= 2:
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        shorter = set_a if len(set_a) <= len(set_b) else set_b
        longer = set_b if len(set_a) <= len(set_b) else set_a
        if shorter:
            overlap = len([token for token in shorter if token in longer])
            if overlap / len(shorter) >= 0.8:
                return True

    strip_punct_a = _compact(a_key)
    strip_punct_b = _compact(b_key)
    if strip_punct_a == strip_punct_b:
        return True

    shorter_text, longer_text = (a_key, b_key) if len(a_key) <= len(b_key) else (b_key, a_key)
    if len(shorter_text) >= 8 and longer_text.startswith(shorter_text):
        return True

    return False


def _display_name_from_key(value: str) -> str:
    """Title-case a lab name the way labs write it: 'sgpt/alt' -> 'SGPT/ALT', 'hbsag' -> 'HBsAg'."""
    special_tokens = {
        "ph": "pH",
        "hba1c": "HbA1C",
        "hbsag": "HBsAg",
        "hb": "Hb",
        "egfr": "eGFR",
        "eag": "eAG",
        "rh": "Rh",
        "pus": "Pus",
        "hs": "hs",
        "ra": "RA",
        "vldl": "VLDL",
        "mchc": "MCHC",
    }

    def render(token: str) -> str:
        key = token.lower()
        if key in special_tokens:
            return special_tokens[key]
        if len(key) <= 3 and key.isalnum() and key[0].isalpha():
            return key.upper()  # tsh, ldl, ns1, ft4
        if any(ch.isdigit() for ch in key) and any(ch.isalpha() for ch in key) and len(key) <= 4:
            return key.upper()  # b12, 25oh
        return key.capitalize()

    # Capitalise each part of "sgpt/alt", "25-oh" or "t3," on its own, keeping the punctuation.
    parts = re.split(r"([^A-Za-z0-9]+)", re.sub(r"\s+", " ", value.strip()))
    return "".join(render(part) if part.isalnum() else part for part in parts)


def pick_canonical_name(names: list[str]) -> str:
    unique_names = _unique_strings(names)
    if not unique_names:
        return "Unknown Test"

    scored: list[tuple[int, str]] = []
    for name in unique_names:
        words = [w for w in re.split(r"\s+", name.strip()) if w]
        has_brackets = bool(re.search(r"\(.*\)", name))
        has_full_words = any(len(word) > 4 for word in words)
        letters = re.sub(r"[^A-Za-z]", "", name)
        is_all_caps = bool(letters) and letters == letters.upper()
        is_pure_abbr = bool(words) and all(len(re.sub(r"[^A-Za-z]", "", word)) <= 4 for word in words)

        score = len(name)
        if has_brackets and has_full_words:
            score += 20
        if is_all_caps:
            score -= 15
        if is_pure_abbr:
            score -= 20
        scored.append((score, name.strip()))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_name = scored[0][1]
    return best_name


def canonicalize_category(raw: str | None) -> str:
    if raw is None:
        return "Other"

    raw_text = str(raw).strip()
    if not raw_text or raw_text.lower() in {"n/a", "na", "none"}:
        return "Other"

    key = _normalize_lookup_key(raw_text)
    if key in CATEGORY_MAP:
        return CATEGORY_MAP[key]

    for map_key, canonical in CATEGORY_MAP.items():
        if key in map_key or map_key in key:
            return canonical

    if raw_text not in _warned_categories:
        _warned_categories.add(raw_text)
        logger.debug("Unmapped category: %s", raw_text)

    return "Other"


def _normalize_test_map_key(value: str) -> str:
    key = structural_clean(value)
    key = key.replace("(", " ").replace(")", " ")
    key = re.sub(r"\s+", " ", key).strip()
    return key


_ALIASES_BY_NORMALIZED, _ALIASES_BY_COMPACT = _build_alias_index()
_MUST_NOT_MERGE = tuple(
    (_normalized_blocklist_key(p1), _normalized_blocklist_key(p2)) for p1, p2 in MUST_NOT_MERGE_RAW
)


_URINE_SPECIMEN = re.compile(r"\burine\b", re.IGNORECASE)
URINE_SUFFIX = " (Urine)"


def is_urine_specimen(raw: str | None) -> bool:
    return bool(raw) and bool(_URINE_SPECIMEN.search(str(raw)))


def _urine_name(raw_text: str, key: str) -> str:
    """Every urine reading is named '<what> (Urine)', so it never joins a blood test's trend.

    'RBC' at 'Nil /hpf', 'Glucose (Urine)' and 'Urine Glucose (Sugar)' are urine readings;
    the same words on a blood panel are blood tests.
    """
    words = _URINE_NAME_NOISE.sub(" ", f"{raw_text.lower()} {key}")
    if "ratio" not in words and "/" not in key:
        for pattern, name in _URINE_NAMES:
            if pattern.search(words):
                flow = name in {"Red Blood Cells", "Pus Cells"} and _FLOW_CYTOMETRY.search(words)
                return f"{name}, Flow Cytometry{URINE_SUFFIX}" if flow else f"{name}{URINE_SUFFIX}"
    base = re.sub(r"\s+", " ", _URINE_NAME_NOISE.sub(" ", key)).strip(" -,/")
    return f"{_display_name_from_key(base or key)}{URINE_SUFFIX}"


def _blood_name(raw_text: str, key: str) -> str:
    return _glucose_name(key) or _normalize_test_name_from_key(raw_text, key)


def normalize_test_name(raw: str | None, *, urine: bool | None = None) -> str:
    """The one name a test's readings share across reports.

    `urine` says which specimen the reading is from when the caller knows better than the
    name does (see normalize_record); left out, the name alone decides.
    """
    if raw is None:
        return "Unknown Test"

    raw_text = str(raw).strip()
    if not raw_text or raw_text.lower() in {"n/a", "na", "none"}:
        return "Unknown Test"

    key = _normalize_test_map_key(raw_text)
    if urine is None:
        urine = is_urine_specimen(raw_text) or _blood_name(raw_text, key).endswith(URINE_SUFFIX)
    return _urine_name(raw_text, key) if urine else _blood_name(raw_text, key)


# Microscopy counts per high- or low-power field come from urine (or stool), never from blood.
_PER_FIELD_UNIT = re.compile(r"/\s*[hl]\.?p\.?f\b|\bper\s+[hl]pf\b", re.IGNORECASE)
_SINGLE_NUMBER = re.compile(r"^\s*(?:[<>]=?|[≤≥])?\s*\d[\d,]*(?:\.\d+)?\s*$")


def is_urine_reading(raw_name: str, category: str, result: Any, unit: Any) -> bool:
    """Whether a row is a urine reading, from its name, unit, result and section heading.

    Names on a urine panel often leave the specimen out ('RBC', 'Glucose', 'Protein'),
    and a section heading can be wrong: total RBC at 4.21 million/cumm is blood even
    under a Urinalysis heading, while 'RBC: Nil /hpf' is urine under any heading.
    """
    blood_name = normalize_test_name(raw_name, urine=False)
    if is_urine_specimen(raw_name) or blood_name.endswith(URINE_SUFFIX) or _PER_FIELD_UNIT.search(str(unit or "")):
        return True
    if category != "Urinalysis":
        return False
    known_blood_test = blood_name in TEST_CATEGORIES and blood_name not in _MEASURED_IN_URINE_TOO
    return not (known_blood_test and _SINGLE_NUMBER.match(str(result or "")))


_GLUCOSE_WORDS = {"glucose", "sugar"}
_GLUCOSE_SHORTHANDS = {"fbs": "fasting", "fbg": "fasting", "fpg": "fasting", "ppbs": "pp", "ppbg": "pp", "rbs": "random", "rbg": "random"}
_GLUCOSE_KINDS = (
    ({"average", "avg", "eag", "abg", "mean", "estimated"}, "Estimated Average Glucose (eAG)"),
    ({"fasting", "f"}, "Fasting Blood Glucose"),
    ({"pp", "postprandial", "prandial"}, "Post-Prandial Blood Glucose"),
    ({"random"}, "Random Blood Glucose"),
)
_PLAIN_GLUCOSE_WORDS = _GLUCOSE_WORDS | {"blood", "plasma", "serum", "level"}


def _glucose_name(key: str) -> str | None:
    """One trend line per kind of blood glucose, however the lab spells it.

    'Plasma Glucose - F', 'FASTING BLOOD SUGAR(GLUCOSE)' and 'FBS' are all fasting
    glucose; a bare 'Glucose' may be random or after a meal, so it is only 'Blood Glucose'.
    Tolerance tests and anything unrecognised keep their own names.
    """
    words = re.findall(r"[a-z0-9]+", key)
    words = [w for word in words for w in ((_GLUCOSE_SHORTHANDS[word], "glucose") if word in _GLUCOSE_SHORTHANDS else (word,))]
    if not _GLUCOSE_WORDS & set(words) or {"tolerance", "gtt", "challenge", "csf"} & set(words):
        return None
    for markers, name in _GLUCOSE_KINDS:
        if markers & set(words):
            return name
    return "Blood Glucose" if set(words) <= _PLAIN_GLUCOSE_WORDS else None


def _normalize_test_name_from_key(raw_text: str, key: str) -> str:
    canonical = TEST_NAME_MAP.get(key) or _canonical_from_lookup(key)
    if canonical:
        return canonical

    if not NORMALIZATION_ALIAS_WHITELIST_ONLY:
        for map_key, canonical in TEST_NAME_MAP.items():
            if are_same_test(key, map_key):
                return canonical

    if raw_text not in _warned_tests:
        _warned_tests.add(raw_text)
        logger.debug("Unmapped test: %s", raw_text)

    return _display_name_from_key(key)


STATUS_NORMAL = "Normal"
STATUS_NEGATIVE = "Negative"
STATUS_NOT_APPLICABLE = "N/A"
STATUS_HIGH = "High"
STATUS_LOW = "Low"
STATUS_CRITICAL = "Critical"
STATUS_POSITIVE = "Positive"
STATUS_FLAGGED = "Flagged"
STATUS_BORDERLINE = "Borderline"
STATUS_INSUFFICIENT = "Insufficient"

# Phrases whose meaning a token scan would invert: "low normal" is in range.
STATUS_EXACT_PHRASES = {
    "normal": STATUS_NORMAL,
    "n": STATUS_NORMAL,
    "wnl": STATUS_NORMAL,
    "low normal": STATUS_NORMAL,
    "high normal": STATUS_NORMAL,
    "normal low": STATUS_NORMAL,
    "normal high": STATUS_NORMAL,
    "h": STATUS_HIGH,
    "hi": STATUS_HIGH,
    "l": STATUS_LOW,
    "lo": STATUS_LOW,
    "pos": STATUS_POSITIVE,
    "neg": STATUS_NEGATIVE,
    "na": STATUS_NOT_APPLICABLE,
    "n/a": STATUS_NOT_APPLICABLE,
    "none": STATUS_NOT_APPLICABLE,
}

# Ordered: the first whole-token match wins, so "critical" outranks "high" and
# "abnormal" is resolved before "normal".
STATUS_TOKEN_RULES = (
    (r"critical|panic", STATUS_CRITICAL),
    (r"abnormal|out\s*of\s*range|outside\s*range|flag(?:ged)?", STATUS_FLAGGED),
    (r"insufficien(?:t|cy)|deficien(?:t|cy)", STATUS_INSUFFICIENT),
    (r"borderline|equivocal|indeterminate", STATUS_BORDERLINE),
    # Negations must come before the Positive rule, or "not present" matches "present".
    (r"negative|non[-\s]?reactive|not\s+detected|not\s+present|not\s+seen|none\s+seen|not\s+found|no\s+growth|nil|absent", STATUS_NEGATIVE),
    (r"positive|detected|reactive|present", STATUS_POSITIVE),
    (r"high|elevated|increased|above\s+\w+", STATUS_HIGH),
    (r"low|decreased|reduced|below\s+\w+", STATUS_LOW),
    (r"normal|within\s+\w+", STATUS_NORMAL),
    (r"not\s+applicable|unknown", STATUS_NOT_APPLICABLE),
)

_STATUS_TOKEN_MATCHERS = tuple(
    (re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE), status)
    for pattern, status in STATUS_TOKEN_RULES
)

CANONICAL_STATUS_VALUES = frozenset(STATUS_EXACT_PHRASES.values()) | frozenset(
    status for _, status in STATUS_TOKEN_RULES
)

# Everything that is not reassuring and not unknown warrants a look.
CONCERNING_STATUS_VALUES = CANONICAL_STATUS_VALUES - {
    STATUS_NORMAL,
    STATUS_NEGATIVE,
    STATUS_NOT_APPLICABLE,
}

STATUS_HEALTH_WEIGHTS: dict[str, int] = {
    STATUS_NORMAL: 100,
    STATUS_NEGATIVE: 100,
    STATUS_NOT_APPLICABLE: 80,
    STATUS_BORDERLINE: 70,
    STATUS_LOW: 60,
    STATUS_INSUFFICIENT: 55,
    STATUS_FLAGGED: 50,
    STATUS_HIGH: 40,
    STATUS_POSITIVE: 30,
    STATUS_CRITICAL: 10,
}

UNKNOWN_STATUS_HEALTH_WEIGHT = STATUS_HEALTH_WEIGHTS[STATUS_NOT_APPLICABLE]


def _status_lookup_key(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower().strip(" \t\r\n.:;,!*†‡()[]"))


def normalize_status(raw: str | None) -> str:
    """Map lab-supplied status text onto one canonical value, never by substring."""
    if raw is None:
        return STATUS_NOT_APPLICABLE

    status = str(raw).strip()
    if not status:
        return STATUS_NOT_APPLICABLE

    key = _status_lookup_key(status)
    if not key:
        return STATUS_NOT_APPLICABLE
    if key in STATUS_EXACT_PHRASES:
        return STATUS_EXACT_PHRASES[key]

    for matcher, canonical in _STATUS_TOKEN_MATCHERS:
        if matcher.search(key):
            return canonical

    return _titlecase_fallback(status)


def _parse_numeric(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(str(value).replace(",", "").strip())
        if parsed != parsed:
            return None
        return parsed
    except Exception:
        return None


def _parse_date_sort_value(value: str | None) -> float:
    if value is None:
        return float("inf")

    raw = str(value).strip()
    if not raw or raw.lower() == "n/a":
        return float("inf")

    candidates = (
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%y",
        "%d/%m/%y",
    )
    for fmt in candidates:
        try:
            return datetime.strptime(raw, fmt).timestamp()
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(raw).timestamp()
    except Exception:
        return float("inf")


def _row_completeness_score(entry: dict[str, Any]) -> int:
    score = 0
    if _parse_numeric(entry.get("Result")) is not None:
        score += 2
    if str(entry.get("Reference_Range") or "").strip():
        score += 2
    if str(entry.get("Unit") or "").strip():
        score += 1
    status = str(entry.get("Status") or "").strip().lower()
    if status and status != "n/a":
        score += 1
    return score


def _value_signature(entry: dict[str, Any]) -> str:
    """What a reading says, ignoring formatting: '12.4', '12.40 g/dL' and '12.4' are one value."""
    text = re.sub(r"\s+", " ", str(entry.get("Result") or "").strip().lower())
    leading = re.match(r"^([<>]=?)?\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if leading:
        try:
            return f"{leading.group(1) or ''}{float(leading.group(2).replace(',', ''))!r}"
        except ValueError:
            pass
    return text


def merge_readings_by_date(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse alias duplicates of one test, keeping each source file separate."""
    by_date: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for finding in findings:
        date_key = str(finding.get("Test_Date") or "N/A").strip() or "N/A"
        source_key = str(finding.get("Source_Filename") or "").strip().casefold()
        by_date[(date_key, source_key)].append(finding)

    merged_rows: list[dict[str, Any]] = []

    for entries in by_date.values():
        if len(entries) == 1:
            merged_rows.append(dict(entries[0]))
            continue

        # Only true duplicates collapse. Two different values for one test on one day in one file
        # mean two different measurements (or a naming mistake): dropping either hides data.
        by_value: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entry in entries:
            by_value[_value_signature(entry)].append(entry)
        if len(by_value) > 1 and "" in by_value:
            blanks = by_value.pop("")  # a row with no result is a duplicate of any reading
            next(iter(by_value.values())).extend(blanks)

        for same_value in by_value.values():
            best = sorted(
                same_value,
                key=lambda item: (
                    _row_completeness_score(item),
                    len(str(item.get("Reference_Range") or "")),
                    len(str(item.get("Unit") or "")),
                ),
                reverse=True,
            )[0]
            merged_rows.append(dict(best))

    merged_rows.sort(
        key=lambda item: (
            _parse_date_sort_value(item.get("Test_Date")),
            str(item.get("Source_Filename") or ""),
        )
    )
    return merged_rows


def _category_from_test_hint(test_name: str | None) -> str | None:
    if not test_name:
        return None

    cleaned = structural_clean(test_name)
    for hint_key, category in TEST_CATEGORY_HINTS.items():
        if are_same_test(cleaned, hint_key) or hint_key in cleaned or cleaned in hint_key:
            return category
    return None


def _known_category(canonical_name: str | None) -> str | None:
    if canonical_name and canonical_name.endswith(URINE_SUFFIX):
        return "Urinalysis"
    return TEST_CATEGORIES.get(canonical_name or "")


def resolve_category(categories: list[str], canonical_name: str | None = None) -> str:
    known = _known_category(canonical_name)
    if known:
        return known
    hinted = _category_from_test_hint(canonical_name)
    if hinted:
        return hinted

    canonical_categories = [canonicalize_category(category) for category in categories]
    non_other = [category for category in canonical_categories if category != "Other"]
    if not non_other:
        return "Other"

    freq = Counter(non_other)
    ranked = sorted(
        freq.items(),
        key=lambda item: (
            CATEGORY_PRIORITY.get(item[0], 0),
            item[1],
        ),
        reverse=True,
    )
    return ranked[0][0]


# Blood group and Rh type describe a person; "Positive" here is not an abnormal result.
_NOT_A_FINDING = re.compile(r"blood\s*group|\babo\b|\brh\b|rhesus|\brh\s*factor|\brh\s*type", re.IGNORECASE)


# A result saying nothing was found. It can be expected or not, but never too low or too high.
# Labs often print their flag beside it ("Nil L", "Nil *"), so a trailing flag is allowed.
_NOTHING_FOUND = re.compile(
    r"^\s*(?:nil|none|negative|neg|absent|not\s+detected|not\s+present|not\s+seen|none\s+seen|no\s+growth|non[-\s]?reactive)"
    r"\s*\.?\s*(?:\(?\s*(?:h|l|hi|lo|high|low|\*+)\s*\)?)?\s*$",
    re.IGNORECASE,
)
# A lab's H/L/* printed after a result ("Nil L", "8-10 H"); "Present ++" keeps its pluses.
_PRINTED_FLAG = re.compile(r"\s+\(?\s*(?:hh?|ll?|high|low|\*+)\s*\)?\s*$", re.IGNORECASE)
_CELL_COUNT_RESULT = re.compile(r"\d|occasional|few|plenty|many|numerous|loaded|full\s+field", re.IGNORECASE)


def _is_dipstick_leucocytes(raw_name: str, result: Any, unit: Any) -> bool:
    """'Leucocytes: Negative' on a dipstick tests for esterase; it is not a pus-cell count."""
    if re.search(r"pus|wbc|white|microscop|flow", raw_name, re.IGNORECASE) or _PER_FIELD_UNIT.search(str(unit or "")):
        return False
    return not _CELL_COUNT_RESULT.search(str(result or ""))


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)

    raw_name = normalized.get("Original_Test_Name") or normalized.get("Test_Name") or ""
    raw_name_text = str(raw_name).strip()

    heading = canonicalize_category(normalized.get("Test_Category"))
    result, unit = normalized.get("Result"), normalized.get("Unit")
    if isinstance(result, str) and _PRINTED_FLAG.search(result) and _PRINTED_FLAG.sub("", result).strip():
        result = normalized["Result"] = _PRINTED_FLAG.sub("", result)  # the flag is in Status
    urine = bool(raw_name_text) and is_urine_reading(raw_name_text, heading, result, unit)
    name = normalize_test_name(raw_name_text, urine=urine)
    if name == f"Pus Cells{URINE_SUFFIX}" and _is_dipstick_leucocytes(raw_name_text, result, unit):
        name = f"Leucocyte Esterase{URINE_SUFFIX}"

    normalized["Original_Test_Name"] = raw_name_text or None
    normalized["Test_Name"] = name
    # A heading put under Urinalysis is kept only for a urine reading: see is_urine_reading.
    normalized["Test_Category"] = _known_category(name) or heading
    normalized["Status"] = normalize_status(normalized.get("Status"))
    if _NOT_A_FINDING.search(raw_name_text):
        normalized["Status"] = STATUS_NOT_APPLICABLE
    elif normalized["Status"] in {STATUS_LOW, STATUS_HIGH} and _NOTHING_FOUND.match(str(result or "")):
        normalized["Status"] = STATUS_NORMAL  # "Nil" leucocytes against a 1-2 range is not "Low"

    existing_aliases = _coerce_aliases(normalized.get("Aliases"))
    normalized["Aliases"] = _unique_strings(existing_aliases + [raw_name_text, normalized.get("Test_Name")])

    return normalized


def _cluster_keys(keys: list[str]) -> dict[str, list[str]]:
    """Group structurally-cleaned names that denote the same test."""
    if NORMALIZATION_ALIAS_WHITELIST_ONLY:
        groups: dict[str, list[str]] = defaultdict(list)
        for key in keys:
            groups[_canonical_from_lookup(key) or key].append(key)
        return {sorted(group, key=len, reverse=True)[0]: group for group in groups.values()}

    adjacency: dict[str, set[str]] = {key: set() for key in keys}
    for i, key in enumerate(keys):
        for candidate in keys[i + 1:]:
            if are_same_test(key, candidate):
                adjacency[key].add(candidate)
                adjacency[candidate].add(key)

    clusters: dict[str, list[str]] = {}
    visited: set[str] = set()
    for key in keys:
        if key in visited:
            continue
        stack, cluster = [key], []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            cluster.append(current)
            stack.extend(n for n in adjacency[current] if n not in visited)
        clusters[sorted(cluster, key=len, reverse=True)[0]] = cluster
    return clusters


def deduplicate_findings(
    findings: list[dict[str, Any]],
    *,
    assume_normalized: bool = False,
) -> list[dict[str, Any]]:
    if not findings:
        return []

    key_map: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for finding in findings:
        if not isinstance(finding, dict):
            continue

        normalized_row = dict(finding) if assume_normalized else normalize_record(finding)
        row_name = (
            normalized_row.get("Test_Name")
            or normalized_row.get("Original_Test_Name")
            or "Unknown Test"
        )
        key = structural_clean(str(row_name))
        if is_urine_specimen(str(row_name)) and "urine" not in key:
            key = f"urine {key}"  # structural_clean drops "(urine)"; the specimen must still separate tests
        key_map[key].append(normalized_row)

    keys = list(key_map.keys())
    clusters = _cluster_keys(keys)

    deduped_rows: list[dict[str, Any]] = []

    for canonical_key, alias_keys in clusters.items():
        all_rows = [row for key in alias_keys for row in key_map.get(key, [])]
        raw_names = _unique_strings(
            [
                str(row.get("Original_Test_Name") or row.get("Test_Name") or "").strip()
                for row in all_rows
            ]
        )
        aliases = _unique_strings(
            [
                alias
                for row in all_rows
                for alias in _coerce_aliases(row.get("Aliases"))
            ]
            + raw_names
        )

        # Each row's name already carries its specimen (normalize_record); naming again from the
        # raw names would put a urine 'RBC' back under the blood count.
        canonical_name = pick_canonical_name([str(row.get("Test_Name") or "") for row in all_rows])
        canonical_category = resolve_category(
            [str(row.get("Test_Category") or "Other") for row in all_rows],
            canonical_name=canonical_name,
        )

        if len(alias_keys) > 1:
            logger.debug("Merged %d variants -> %s", len(alias_keys), canonical_name)

        merged_rows = merge_readings_by_date(all_rows)
        for row in merged_rows:
            merged = dict(row)
            previous_name = str(merged.get("Test_Name") or merged.get("Original_Test_Name") or canonical_name).strip()
            merged["Test_Name"] = canonical_name
            merged["Test_Category"] = canonical_category
            merged["Aliases"] = _unique_strings(aliases + [canonical_name])
            if not merged.get("Original_Test_Name"):
                merged["Original_Test_Name"] = previous_name or canonical_name


            deduped_rows.append(merged)

        if canonical_category == "Other":
            category_warning_key = f"{canonical_name}|{canonical_key}"
            if category_warning_key not in _warned_other_category_tests:
                _warned_other_category_tests.add(category_warning_key)
                logger.debug("Unknown category for %s", canonical_name)

    deduped_rows.sort(
        key=lambda row: (
            _parse_date_sort_value(str(row.get("Test_Date") if row.get("Test_Date") is not None else "N/A")),
            str(row.get("Test_Name") or ""),
        )
    )
    return deduped_rows


def normalize_records(records: list[dict[str, Any]], *, deduplicate: bool = True) -> list[dict[str, Any]]:
    normalized_rows: list[dict[str, Any]] = []
    for row in records:
        if not isinstance(row, dict):
            continue
        normalized_rows.append(normalize_record(row))

    if not deduplicate:
        return normalized_rows

    return deduplicate_findings(normalized_rows, assume_normalized=True)


def normalize_dataframe(df: pd.DataFrame, *, deduplicate: bool = True) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    original_columns = list(df.columns)
    records = df.to_dict(orient="records")
    normalized_records = normalize_records(records, deduplicate=deduplicate)

    normalized_df = pd.DataFrame(normalized_records)

    required_columns = list(original_columns)
    for column in ("Original_Test_Name", "Aliases", "Test_Name", "Test_Category", "Status"):
        if column not in required_columns:
            required_columns.append(column)

    for column in required_columns:
        if column not in normalized_df.columns:
            normalized_df[column] = None

    return normalized_df.reindex(columns=required_columns)
