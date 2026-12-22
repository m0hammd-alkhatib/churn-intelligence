"""Freeze the customer holdout before exploration."""

from hashlib import sha256

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_cleaning import OUTPUT, ROOT, validate_keys, validate_schema

CLEAN_HASH = "79cda492ebf0e7d8eb5c76c517b0f5a019ac16724286600235115018180ed6eb"
TRAIN = ROOT / "data/splits/train.csv"
TEST = TRAIN.with_name("test.csv")


def load_verified(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected snapshot: {path.name}")
    data = pd.read_csv(path)
    validate_schema(data)
    validate_keys(data)
    if data.isna().any().any() or set(data.Churn) != {0, 1}:
        raise ValueError("Incomplete data or unexpected target")
    data["SeniorCitizen"] = data.SeniorCitizen.astype("category")
    return data


def split(data):
    train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data.Churn)
    if set(train.customerID) & set(test.customerID):
        raise ValueError("Customer overlap")
    pd.testing.assert_frame_equal(pd.concat([train, test]).sort_index(), data.sort_index())
    return train, test


def main():
    train, test = split(load_verified(OUTPUT, CLEAN_HASH))
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    for path, part in [(TRAIN, train), (TEST, test)]:
        part.to_csv(path, index=False, lineterminator="\n")
        print(path.name, len(part), part.Churn.value_counts().to_dict())


if __name__ == "__main__":
    main()
