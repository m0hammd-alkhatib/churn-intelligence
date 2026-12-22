"""One-time training-only selection and freeze."""
import json
import platform
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter

import numpy as np
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.inference import FINAL, FILES, digest, domain, validate
from src.feature_engineering import CATEGORICAL, NUMERIC
from src.model_optimization import TABLES, space, estimator
from src.model_evaluation import evaluate, positive
from src.preprocessing import TRAIN_HASH, make_preprocessor, make_cv, load_training
from src.threshold_analysis import decisions, select
from src.probability_calibration import quality
import joblib
import pandas as pd

VERSION = "1.0.0"


def build(params):
    clf, _ = estimator("XGB-base", params, False, None)
    return Pipeline([("prep", make_preprocessor("tree",False)), ("classifier",clf)])


def winner(results):
    return int(results.groupby("candidate").ap.mean().sort_index().idxmax())


def write(name, data):
    (FINAL/name).write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x:x.item()), encoding="utf8")


def main():
    if (FINAL/"model_manifest.json").exists():
        raise FileExistsError("Frozen version already exists")
    start = perf_counter()
    X,y = load_training()
    validate(X)
    splits = list(make_cv().split(X,y))
    params = space("XGB-base")
    scores, predictions = [], []
    for i, setting in enumerate(params):
        folds, oof = evaluate(build(setting),X,y,splits,dict(candidate=i))
        scores.append(folds)
        predictions.append(oof.sort_values("train_row"))
    results = pd.concat(scores,ignore_index=True)
    for stat in ["mean","std"]:
        results["ap_"+stat] = results.groupby("candidate").ap.transform(stat)
    results.to_csv(TABLES/"final_search_results.csv",index=False)
    key = winner(results)
    oof = predictions[key]
    np.testing.assert_array_equal(oof.train_row, np.arange(len(X)))
    np.testing.assert_array_equal(oof.actual, y)
    p = oof.probability.to_numpy(dtype=float)
    rules, curve = select(y,p)
    threshold = rules["recall75"]
    oof["operating_prediction"] = (p >= threshold).astype(int)
    pipe = build(params[key])
    tick = perf_counter()
    pipe.fit(X,y)
    fit_s = perf_counter()-tick
    names = list(pipe[0].get_feature_names_out())
    if len(set(names)) != 46 or len(names)!=46 or list(pipe.feature_names_in_) != list(X):
        raise ValueError("Unexpected feature schema")
    probe = positive(pipe,X)
    np.testing.assert_array_equal(probe,positive(pipe,X))
    FINAL.mkdir(exist_ok=True)
    oof.to_csv(FINAL/"training_oof.csv",index=False)
    curve.to_csv(FINAL/"threshold_grid.csv",index=False)
    joblib.dump(pipe, FINAL/FILES[0],compress=3)
    write(FILES[1],dict(version=VERSION, model="XGBClassifier", candidate=key,
        parameters=dict(pipe[-1].get_params(), missing="NaN"), search=params, seed=42, features=list(X),
        transformed=names, train_sha256=TRAIN_HASH, rows=len(X), python=platform.python_version(),
        dependencies={k:version(k) for k in ["xgboost","numpy","pandas","scikit-learn","joblib","scipy"]},
        timestamp_utc=datetime.now(timezone.utc).isoformat(), fit_seconds=fit_s,
        selection="Mean AP, five shuffled stratified folds, tie: lowest ID",
        probe_sha256=sha256(probe.tobytes()).hexdigest(), limitations="Training-selected OOF, raw probabilities, no causal effect or recall guarantee."))
    write(FILES[2],dict(version=VERSION,positive="Churn=1",threshold=threshold,
        rule="Raw p >= cutoff. Max precision at recall >= .75; otherwise max recall. Highest cutoff breaks ties. Grid .05:.01:.95.",
        development=dict(**decisions(y,p,threshold),**quality(y,p))))
    write(FILES[3],dict(version=VERSION,numeric={k:"nonnegative whole months" if k=="tenure"
        else "finite nonnegative number" for k in NUMERIC},categories={c:domain(c) for c in CATEGORICAL},
        rules="Reject missing, extra, unknown and inconsistent phone/internet service indicators."))
    write("model_manifest.json",dict(version=VERSION,sha256={k:digest(FINAL/k) for k in FILES}))
    print(results.groupby("candidate").agg({"ap":["mean","std"],"fit_s":"sum","predict_s":"sum"}))
    print(key,threshold,fit_s,perf_counter()-start,(FINAL/FILES[2]).read_text())


if __name__=="__main__":
    with threadpool_limits(1):
        main()
