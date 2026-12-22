"""Trusted local bundle loader and strict inference boundary."""
import json
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd

from src.data_cleaning import DOMAINS, ROOT
from src.feature_engineering import CATEGORICAL, validate_input
from src.model_evaluation import positive

FINAL = ROOT / "models/final"
FILES = ("churn_pipeline.joblib", "model_metadata.json", "decision_policy.json", "input_schema.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(folder=FINAL):
    path = folder / "model_manifest.json"
    hashes = json.loads(path.read_text())["sha256"]
    if hashes != {name: digest(folder/name) for name in FILES}:
        raise ValueError("Artifact checksum mismatch")
    return digest(path)


def domain(name):
    return [0, 1] if name == "SeniorCitizen" else list(DOMAINS[name])


def validate(frame):
    validate_input(frame)
    for col in CATEGORICAL:
        if not frame[col].isin(domain(col)).all():
            raise ValueError(f"Unexpected {col}, allowed: {domain(col)}")
    if (frame.PhoneService.eq("No") != frame.MultipleLines.eq("No phone service")).any():
        raise ValueError("MultipleLines inconsistent with PhoneService")
    for col in CATEGORICAL:
        if "No internet service" in domain(col):
            if (frame.InternetService.eq("No") != frame[col].eq("No internet service")).any():
                raise ValueError(f"{col} inconsistent with InternetService")


class Predictor:
    """Only load a trusted bundle. Hashes detect corruption, not malicious replacement."""

    def __init__(self, folder=FINAL):
        self.freeze = verify(folder)
        self.pipeline = joblib.load(folder/FILES[0])
        self.threshold = json.loads((folder/FILES[2]).read_text())["threshold"]
        self.names = json.loads((folder/FILES[1]).read_text())["features"]
        if self.names != list(self.pipeline.feature_names_in_):
            raise ValueError("Input order mismatch")

    def batch(self, frame):
        validate(frame)
        p = positive(self.pipeline, frame[self.names]).astype(float)
        return pd.DataFrame({"probability":p, "prediction":(p >= self.threshold).astype(int)},
                            index=frame.index)

    def single(self, record):
        if not isinstance(record, dict):
            raise ValueError("Expected a customer dictionary")
        row = self.batch(pd.DataFrame([record]))
        return row.to_dict("records")[0]
