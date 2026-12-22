"""Validate and clean the IBM Telco snapshot without fitting transformations."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT = ROOT / "data/processed/telco_churn_cleaned.csv"
REPORT = ROOT / "reports/data_cleaning.md"
SOURCE_HASH = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
TARGET = {"No": 0, "Yes": 1}
BINARY = ("Yes", "No")
DOMAINS = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": ("0", "1"),
    **dict.fromkeys(("Partner", "Dependents", "PhoneService", "PaperlessBilling"), BINARY),
    "MultipleLines": (*BINARY, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **dict.fromkeys(("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"),
                    (*BINARY, "No internet service")),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaymentMethod": ("Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"),
    "Churn": tuple(TARGET),
}
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
EXPECTED = {"customerID", *DOMAINS, *NUMERIC}


def reject(series, mask, reason):
    if mask.any():
        examples = series[mask].head(5).to_dict()
        raise ValueError(f"{series.name}: {reason} ({mask.sum()} rows). Index/value: {examples}")


def validate_schema(data):
    missing = EXPECTED.difference(data.columns)
    extra = set(data.columns).difference(EXPECTED)
    repeated = data.columns[data.columns.duplicated()].tolist()
    if missing or extra or repeated or data.empty:
        raise ValueError(f"Invalid schema: missing={sorted(missing)}, extra={sorted(extra)}, "
                         f"repeated={repeated}, rows={len(data)}")


def validate_keys(data):
    ids = data["customerID"]
    reject(ids, ids.isna() | ids.str.strip().eq("") | ids.ne(ids.str.strip()),
           "missing or padded identifier")
    reject(ids, data.duplicated(), "duplicate record")
    reject(ids, ids.duplicated(), "duplicate customerID")


def parse_number(series, tenure=None):
    text = series.astype("string").str.strip()
    missing = text.isna() | text.eq("")
    if tenure is not None:
        reject(series, missing & tenure.ne(0), "missing charge with nonzero tenure")
        text = text.mask(missing, "0")
    values = pd.to_numeric(text, errors="coerce")
    reject(series, values.isna() | ~np.isfinite(values) | values.lt(0),
           "expected a finite nonnegative number")
    if series.name == "tenure":
        reject(series, values.mod(1).ne(0) | values.ge(2**63), "expected whole months in int64 range")
        return values.astype("int64")
    return values.astype("float64")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a validated copy. Snapshot counts are checked separately."""
    validate_schema(raw)
    data = raw.copy()
    validate_keys(data)
    for name, allowed in DOMAINS.items():
        normalized = data[name].astype("string").str.strip()
        reject(data[name], ~normalized.isin(allowed), f"expected one of {allowed}")
        data[name] = normalized

    data["tenure"] = parse_number(data["tenure"])
    data["MonthlyCharges"] = parse_number(data["MonthlyCharges"])
    data["TotalCharges"] = parse_number(data["TotalCharges"], data["tenure"])
    data["SeniorCitizen"] = pd.Categorical(data["SeniorCitizen"].astype(int), categories=[0, 1])
    data["Churn"] = data["Churn"].map(TARGET).astype("int64")
    validate_keys(data)
    if data.isna().any().any() or not data["Churn"].isin([0, 1]).all():
        raise ValueError("Unexpected missing value or invalid encoded target")
    return data


def build_report(raw, clean, blanks, digest):
    trimmed = sum(raw[c].ne(raw[c].str.strip()).sum() for c in DOMAINS)
    rows = [
        ("Records", len(raw), len(clean)),
        ("Columns", raw.shape[1], clean.shape[1]),
        ("Unique IDs", raw.customerID.nunique(), clean.customerID.nunique()),
        ("Duplicate records", raw.duplicated().sum(), clean.duplicated().sum()),
        ("Repeated IDs", raw.customerID.duplicated().sum(), clean.customerID.duplicated().sum()),
        ("Missing or blank fields", blanks.sum(), clean.isna().sum().sum()),
        ("Padded categorical values", trimmed, 0),
    ]
    for label, code in TARGET.items():
        rows.append((f"Churn {label} → {code}", raw.Churn.str.strip().eq(label).sum(),
                     clean.Churn.eq(code).sum()))
    for name in NUMERIC:
        before = pd.to_numeric(raw.loc[~blanks if name == "TotalCharges" else raw.index, name])
        after = clean[name]
        rows.append((f"{name} range", f"{before.min()}–{before.max()}",
                     f"{after.min()}–{after.max()}"))
    table = "\n".join(f"| {key} | {a} | {b} |" for key, a, b in rows)
    return f"""# Telco cleaning and validation

Input: `data/{SOURCE.name}` · Output: `data/processed/{OUTPUT.name}`

| Check | Before | After |
| --- | ---: | ---: |
{table}

Before ranges exclude blanks. All checks passed for this snapshot.

## Rules and validation

- Read fields as text to expose invalid tokens. Require exactly the 21 expected
  columns, unique unpadded IDs and no duplicate rows. Preserve ID order and
  exclude customerID from future predictors because it identifies individuals.
- Trim outer categorical whitespace to prevent accidental extra labels.
  Validate every label against the explicit domains in data_cleaning.py.
  Keep No internet service and No phone service distinct from declining an add-on.
- All {blanks.sum()} blank TotalCharges entries had zero tenure. Assume no accumulated
  billing at signup and fill only those entries with zero. Reject other missing
  values, malformed numbers and unknown categories before writing.
- Parse tenure as int64 whole months and both charges as float64. Require
  finite nonnegative values. No verified business maximum is available,
  so retain high values and all rows without clipping.
- Keep SeniorCitizen as a binary category (0/1) to represent group membership.
  Encode Churn as int64 (No=0, Yes=1) so churn is the positive class.
  Other categories remain text. No learned transformations were applied.
- Source SHA-256 matched the Phase 1 baseline before and after processing:
  `{digest}`.

## Limitations

Zero billing is an assumption requiring business confirmation. CSV loses
categorical metadata. Restore SeniorCitizen as category on load. Counts and
checksum apply to this exact file, including line endings. Review any new
snapshot before updating the baseline. Domain checks do not verify invoices.
"""


def main():
    digest = sha256(SOURCE.read_bytes()).hexdigest()
    raw = pd.read_csv(SOURCE, dtype=str, na_filter=False, skip_blank_lines=False)
    clean = clean_data(raw)
    blanks = raw.TotalCharges.str.strip().eq("")
    if len(raw) != 7043 or blanks.sum() != 11 or not clean.customerID.equals(raw.customerID):
        raise ValueError(f"Review snapshot: rows={len(raw)}, blank totals={blanks.sum()}, "
                         "expected 7043 rows, 11 blanks and unchanged IDs")
    if digest != SOURCE_HASH or sha256(SOURCE.read_bytes()).hexdigest() != digest:
        raise ValueError("Source checksum differs from Phase 1 or changed during processing")
    report = build_report(raw, clean, blanks, digest)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    clean.to_csv(OUTPUT, index=False, lineterminator="\n")
    REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"Validated {len(clean)} records. Wrote {OUTPUT.name} and {REPORT.name}")


if __name__ == "__main__":
    main()
