"""Private, in-memory CSV handling and synchronized local model access."""
import csv
import io
import re
from threading import RLock

import pandas as pd
import streamlit as st

from dashboard.data_access import FINAL, PIN, read

MAX_ROWS=5000
MAX_BYTES=2*1024*1024
LABELS=["Not flagged for retention review","Flagged for retention review"]


def schema():
    return read(FINAL/"input_schema.json")


def example(long=False):
    return dict(gender="Female",SeniorCitizen=0,Partner="No",Dependents="No",
                tenure=56 if long else 3, PhoneService="Yes",MultipleLines="No",
                InternetService="DSL" if long else "Fiber optic",OnlineSecurity="No",
                OnlineBackup="Yes",DeviceProtection="No",TechSupport="Yes" if long else "No",
                StreamingTV="Yes",StreamingMovies="No",Contract="Two year" if long else "Month-to-month",
                PaperlessBilling="Yes",PaymentMethod="Electronic check",
                MonthlyCharges=60.0 if long else 89.5,TotalCharges=3300.0 if long else 265.5)


def template():
    return pd.DataFrame([example(),example(True)]).to_csv(index=False).encode()


def parse(raw, filename="customers.csv"):
    from src.inference import validate
    if not filename.lower().endswith(".csv"):
        raise ValueError("Upload a .csv file.")
    if not raw or len(raw)>MAX_BYTES or b"\0" in raw:
        raise ValueError("Use a nonempty UTF-8 CSV up to 2 MiB.")
    try:
        text = raw.decode("utf-8-sig")
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
            raise ValueError("Invalid control characters.")
        if any(len(line) > 8192 for line in io.StringIO(text)):
            raise ValueError("CSV line too long.")
        reader=csv.reader(io.StringIO(text,newline=""),strict=True)
        header=next(reader,[])
        if len(header)!=len(set(header)):
            raise ValueError("Duplicate column names.")
        spec=schema()
        required=set(spec["categories"])|set(spec["numeric"])
        missing=required-set(header)
        if missing:
            raise ValueError("Missing columns: "+", ".join(sorted(missing)))
        if set(header)-required-{"customerID"}:
            raise ValueError("Unexpected columns. Only customerID is optional.")
        rows=[]
        for i,row in enumerate(reader,1):
            if i>MAX_ROWS:
                raise ValueError(f"Limit exceeded. Use up to {MAX_ROWS:,} customers.")
            if len(row)!=len(header) or any(not x.strip() for x in row):
                raise ValueError(f"Missing or extra fields at data row {i}.")
            if any(len(x) > 256 or "\r" in x or "\n" in x for x in row):
                raise ValueError(f"Invalid field length or line break at data row {i}.")
            rows.append(row)
    except (UnicodeError,csv.Error) as exc:
        raise ValueError("Malformed CSV. Use UTF-8, commas and valid quoting.") from exc
    if not rows:
        raise ValueError("Include at least one customer.")
    frame=pd.DataFrame(rows,columns=header)
    ids=frame.pop("customerID") if "customerID" in frame else None
    for col in [*spec["numeric"],"SeniorCitizen"]:
        if col=="SeniorCitizen":
            invalid=~frame[col].isin(["0","1"])
            if invalid.any():
                raise ValueError(f"Data row {invalid.idxmax()+1}: SeniorCitizen must be 0 or 1.")
        numeric=pd.to_numeric(frame[col],errors="coerce")
        bad=numeric.isna()
        if bad.any():
            raise ValueError(f"Invalid numeric value in {col} at data row {bad.idxmax()+1}.")
        frame[col]=numeric
    try:
        validate(frame)
    except ValueError as exc:
        left,right=0,len(frame)
        while right-left>1:
            mid=(left+right)//2
            try:
                validate(frame.iloc[left:mid])
                left=mid
            except ValueError:
                right=mid
        try:
            validate(frame.iloc[left:right])
        except ValueError as detail:
            raise ValueError(f"Data row {left+1}: {detail}") from exc
        raise
    return frame,ids


def export(results):
    safe=results.copy()
    if "customerID" in safe:
        safe["customerID"]=safe.customerID.map(lambda s: "'"+s if re.match(r"^[\s\ufeff]*[=+@＝＋＠－-]|^[\t\r\n]",s) else s)
    return safe.to_csv(index=False,quoting=csv.QUOTE_ALL).encode("utf-8-sig")


@st.cache_resource(show_spinner=False)
def _engine(fingerprint, explain):
    from src.inference import Predictor
    if explain:
        from src.explainability import ChurnExplainer
        return RLock(),ChurnExplainer()
    return RLock(),Predictor()


def engine(explain=False):
    from src.inference import verify
    if verify()!=PIN:
        raise ValueError("Invalid model bundle. Restore the trusted release.")
    return _engine(PIN,explain)


def predict_batch(frame,ids):
    lock,model=engine()
    with lock:
        result=model.batch(frame)
    result.insert(0,"Row",range(1,len(result)+1))
    if ids is not None:
        result.insert(1,"customerID",ids)
    result["Decision"]=result.prediction.map(dict(enumerate(LABELS)))
    return result


def explain_one(record):
    lock,model=engine(True)
    with lock:
        return model.single(record)


def review_rows(result, choice, query=""):
    view=result if choice=="All" else result[result.prediction.eq(int(choice=="Flagged"))]
    if query and "customerID" in view:
        view=view[view.customerID.str.contains(query,case=False,regex=False)]
    return view.sort_values("probability",ascending=False,kind="stable")
