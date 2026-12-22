"""Read trusted artifacts. Never load individual holdout rows."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"reports"
FINAL = ROOT/"models/final"
PIN = "4171d5f7b524aac7ad3bbec8f78c3254296501427e32873483e5367986535b82"


@st.cache_data(show_spinner=False)
def _read(path, stamp):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    text = path.read_text(encoding="utf8")
    return json.loads(text) if path.suffix == ".json" else text


def read(path):
    if path.name == "shap_example_contributions.csv":
        return pd.read_csv(path)
    return _read(path,path.stat().st_mtime_ns)


def table(name):
    return read(REPORT/"tables"/(name+".csv"))


def snapshot():
    policy = read(FINAL/"decision_policy.json")
    metrics = table("final_test_metrics").set_index("threshold")
    current = metrics.loc[policy["threshold"]]
    counts = table("target").set_index("Churn").customers.astype(int)
    return policy, current, int(counts[0]+current.tn+current.fp), int(counts[1]+current.fn+current.tp)


def training():
    from src.preprocessing import load_training
    X,y = load_training()
    return X.assign(Churn=y)


def figure(name):
    path=REPORT/"figures"/(name+".png")
    if path.is_file():
        st.image(path.read_bytes(),width="stretch")
    else:
        st.info("Figure unavailable. Restore the saved report images.")
