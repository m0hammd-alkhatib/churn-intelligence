"""Profile the original IBM Telco CSV without changing its contents."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORT = ROOT / "reports" / "data_understanding.md"


def table(frame: pd.DataFrame) -> str:
    """Render a Markdown table without optional dependencies."""
    def row(values):
        cells = [str(value).replace("|", r"\|") for value in values]
        return "| " + " | ".join(cells) + " |"

    lines = [row(frame.columns), row(["---"] * len(frame.columns))]
    lines.extend(row(values) for values in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def inspect_columns(data: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows, findings = [], []
    for name, column in data.items():
        blank = raw[name].str.strip().eq("")
        rows.append([name, column.dtype, column.isna().sum(), blank.sum(), column.nunique()])
        if blank.any():
            zero = data.loc[blank, "tenure"].eq(0).sum()
            findings.append(f"- {name} has {blank.sum()} blank entries. "
                            f"Of those rows, {zero} have zero tenure.")
        if pd.api.types.is_string_dtype(column):
            present = column[~blank & column.notna()]
            numeric = pd.to_numeric(present, errors="coerce").count()
            if numeric:
                findings.append(f"- {name} is text. {numeric:,} of {len(present):,} "
                                "nonblank, non-null entries parse as numbers.")
    return pd.DataFrame(rows, columns=["Column", "Type", "Null", "Blank", "Distinct"]), findings


def target_summary(target: pd.Series) -> str:
    counts = target.value_counts()
    summary = counts.rename("Customers").to_frame()
    summary["Share"] = (counts / len(target)).map("{:.2%}".format)
    ratio = counts["No"] / counts["Yes"]
    return (table(summary.reset_index()) + f"\n\nThere are {ratio:.2f} retained customers "
            "per churned customer. Compare future models with the majority-class "
            "baseline and track churn precision and recall.")


def build_report(data: pd.DataFrame, raw: pd.DataFrame) -> str:
    schema, findings = inspect_columns(data, raw)
    numerical = data[["tenure", "MonthlyCharges"]].describe().T.round(2)
    categories = data.drop(columns=["customerID", "Churn", "tenure",
                                    "MonthlyCharges", "TotalCharges"])
    categorical = categories.astype("str").describe().T
    return "\n\n".join([
        "# Telco customer churn | Data understanding",
        f"Source file `data/{SOURCE.name}` contains {len(data):,} rows and "
        f"{data.shape[1]} columns, including the customer identifier and Churn target.",
        "## Churn distribution", target_summary(data["Churn"]),
        "## Data quality",
        f"- Duplicate rows beyond the first occurrence — {raw.duplicated().sum()}\n"
        f"- Repeated customer IDs beyond the first occurrence — {raw.customerID.duplicated().sum()}\n"
        + "\n".join(findings),
        "Check the billing meaning of blank TotalCharges before deciding how to handle them. "
        "SeniorCitizen is a binary category encoded as 0 or 1.",
        "## Schema and completeness",
        "Null counts use pandas CSV defaults. Blank counts include empty and whitespace-only "
        "fields in the original text and may overlap null counts. Distinct counts exclude "
        "pandas nulls and include whitespace.",
        table(schema), "## Numerical features",
        "Tenure is in months. TotalCharges is excluded pending validation of its text values.",
        table(numerical.rename_axis("Feature").reset_index()),
        "## Categorical features",
        "Top is the most frequent value and freq is its count.",
        table(categorical.rename_axis("Feature").reset_index()),
    ]) + "\n"


def main() -> None:
    data = pd.read_csv(SOURCE)
    raw = pd.read_csv(SOURCE, dtype=str, na_filter=False)
    report = build_report(data, raw)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
