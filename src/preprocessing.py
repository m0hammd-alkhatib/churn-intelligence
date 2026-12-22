"""Unfitted preprocessing factories and training-only diagnostics."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_analysis import table
from src.data_cleaning import DOMAINS, ROOT
from src.data_split import TRAIN, load_verified
from src.feature_engineering import (CATEGORICAL, COUNT, EXTRA, FEATURES, FLAGS, NUMERIC,
                                     YES_SERVICES, CustomerFeatures, validate_input)

TRAIN_HASH = "97c9849245172a9f734e98a1067ca12d9b3c65aade71864129d3342dbf94815d"
MEANINGS = (
    "Completed months with provider", "Current monthly charge", "Cumulative charges",
    "Reported gender", "Senior status (1 = senior)", "Has a partner", "Has dependents",
    "Phone subscription", "Multiple phone lines", "Internet connection type",
    "Online security subscription", "Online backup subscription", "Device protection plan",
    "Technical support subscription", "TV streaming subscription", "Movie streaming subscription",
    "Contract duration", "Electronic billing enrollment", "Bill payment method",
    "Count Yes in " + ", ".join(YES_SERVICES) + " plus one for DSL or Fiber optic (0–9)",
    "1 for tenure from 0 through 6 months", "1 for TechSupport = Yes",
    "1 for OnlineSecurity = Yes", "1 for Contract = Month-to-month",
    "1 for Bank transfer (automatic) or Credit card (automatic)",
)


def load_training():
    data = load_verified(TRAIN, TRAIN_HASH)
    X_train = data.drop(columns=["customerID", "Churn"])
    validate_input(X_train)
    return X_train, data.Churn.copy()


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_preprocessor(family="linear", engineered=False):
    if family not in ("linear", "tree"):
        raise ValueError("Expected linear or tree")
    categories = [[0, 1] if c == "SeniorCitizen" else list(DOMAINS[c]) for c in CATEGORICAL]
    encoder = OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False)
    numeric = list(NUMERIC) + ([COUNT] if engineered else [])
    parts = [
        ("num", StandardScaler() if family == "linear" else "passthrough", numeric),
        ("cat", encoder, list(CATEGORICAL)),
    ]
    if engineered:
        parts.append(("flags", "passthrough", list(FLAGS)))
    return Pipeline([("features", CustomerFeatures(engineered)),
                     ("columns", ColumnTransformer(parts))])


def feature_dictionary():
    rows = []
    for name, meaning in zip(FEATURES + EXTRA, MEANINGS, strict=True):
        if name in CATEGORICAL:
            kind, strategy = "categorical", "One-hot, ignore unknown"
        elif name in FLAGS:
            kind, strategy = "binary", "Pass through 0/1"
        else:
            kind, strategy = "numeric", "Linear: standardize / tree: pass through"
        rows.append([name, kind, meaning, strategy, "original" if name in FEATURES else "engineered"])
    return pd.DataFrame(rows, columns=["feature", "type", "meaning", "transformation", "origin"])


def diagnostics(X, y):
    folds, dimensions = [], []
    coverage = np.zeros(len(X), dtype=int)
    for fold, (train, valid) in enumerate(make_cv().split(X, y), 1):
        if np.intersect1d(train, valid).size or len(train) + len(valid) != len(X):
            raise ValueError("Invalid fold separation")
        coverage[valid] += 1
        folds.append([fold, len(train), y.iloc[train].sum(), len(valid), y.iloc[valid].sum(),
                      round(100 * y.iloc[valid].mean(), 3)])
        for family in ("linear", "tree"):
            for engineered in (False, True):
                pipe = make_preprocessor(family, engineered)
                pipe.fit(X.iloc[train])
                values = pipe.transform(X.iloc[valid])
                names = pipe.get_feature_names_out()
                if not np.isfinite(values).all() or len(set(names)) != values.shape[1]:
                    raise ValueError("Invalid output")
                dimensions.append([family, engineered, len(names)])
    if not (coverage == 1).all():
        raise ValueError("Incomplete validation coverage")
    return (pd.DataFrame(folds, columns=["Fold", "Fit", "Fit churn", "Validation",
                                         "Validation churn", "Validation churn %"]),
            pd.DataFrame(dimensions, columns=["Family", "Engineered", "Columns"]).drop_duplicates())


def main():
    X, y = load_training()
    folds, widths = diagnostics(X, y)
    folder = ROOT / "reports"
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    dictionary = feature_dictionary()
    dictionary.to_csv(folder / "tables/feature_dictionary.csv", index=False)
    report = f"""# Preprocessing diagnostics

Only train.csv was loaded ({len(X):,} customers, {y.sum():,} churned). The loader
checks the training fingerprint and unique IDs. Churn and customerID are excluded.
No estimator or transformed data was saved. No predictive scores were computed.

## Five stratified folds

Shuffle enabled, seed 42. Every customer appears in validation once with zero
fit/validation overlap per fold. Each configuration was fitted from scratch on
each fit partition. All validation outputs were finite with unique column names.

{table(folds)}

## Output widths

{table(widths)}

CustomerFeatures validates 19 predictors and restores binary SeniorCitizen as
categorical. ColumnTransformer uses fixed cleaning-schema domains for stable
one-hot ordering, including service absence. Unknown text labels yield an
all-zero block and do not activate derived flags or count as recognized services.
Reject missing values and invalid binary senior codes. Linear scaling uses only
fold-local statistics. Trees preserve raw numeric values. Outputs are dense.

## Candidate limitations

The six-month cutoff follows the exploratory band. Count multiple lines as a
separate add-on. No phone service and No internet service contribute zero.
Flags are zero when their conditions fail. Support, security and monthly
contract flags duplicate one-hot columns. Automatic payment sums two indicators.
The count is also a linear combination of subscription indicators. Only the
tenure threshold adds a nonlinear split. Redundancy can affect regularization.
Compare the baseline and candidates on identical training folds in Phase 5.
Keep the full pipeline inside cross-validation and reserve the holdout.

## Feature dictionary

{table(dictionary)}
"""
    (folder / "preprocessing_report.md").write_text(report, encoding="utf-8")
    print(folds.to_string(index=False), widths.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
