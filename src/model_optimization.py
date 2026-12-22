"""Bounded paired searches using only the frozen training partition."""
import json
import time
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.data_cleaning import ROOT
from src.preprocessing import make_preprocessor, load_training, make_cv, TRAIN_HASH
from src.model_evaluation import positive

LOCAL = ROOT / "models/optimization"
TABLES = ROOT / "reports/tables"
MODELS = ["Logistic-base", "Logistic-extra", "XGB-base", "Gradient-base"]


def space(name):
    if name.startswith("Logistic"):
        return [dict(alpha=a, solver=s, l1_ratio=r, max_iter=3000) for a,s,r in
                [(1., "lbfgs", 0.), (.1, "newton-cg", 0.), (2., "liblinear", 1.)]]
    if name == "Gradient-base":
        keys = "n_estimators learning_rate max_depth min_samples_leaf subsample"
        values = [(100,.1,3,1,1.), (80,.08,2,15,.85), (120,.05,2,10,1.), (70,.07,3,25,.8)]
    else:
        keys = "n_estimators max_depth learning_rate min_child_weight subsample colsample_bytree reg_alpha reg_lambda"
        values = [(100,4,.1,1,1.,1.,0,1), (80,3,.08,5,.9,.85,.1,3),
                  (130,2,.07,3,.8,1.,0,2), (90,4,.06,8,.85,.8,.5,5)]
    return [dict(zip(keys.split(), row)) for row in values]


def estimator(name, params, weighted, y):
    opts = dict(random_state=42, **params)
    if name.startswith("Logistic"):
        return LogisticRegression(**opts, class_weight="balanced" if weighted else None), {}
    if name.startswith("XGB"):
        ratio = (y == 0).sum() / (y == 1).sum() if weighted else 1.
        return XGBClassifier(**opts, scale_pos_weight=float(ratio), n_jobs=1,
                             device="cpu", tree_method="hist"), {}
    weights = compute_sample_weight("balanced", y) if weighted else None
    return GradientBoostingClassifier(**opts), dict(sample_weight=weights)


def fit_partition(name, params, weighted, X, y, V):
    start = time.perf_counter()
    prep = make_preprocessor("linear" if name.startswith("Logistic") else "tree",
                             name.endswith("extra"))
    model, kwargs = estimator(name, params, weighted, y)
    model.fit(prep.fit_transform(X), y, **kwargs)
    mid = time.perf_counter()
    p = positive(model, prep.transform(V))
    return p, mid-start, time.perf_counter()-mid


def inner_splits(y):
    return list(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(y)), y))


def search(name, X, y, V, fold):
    inner = inner_splits(y)
    rows, predictions = [], []
    for i, params in enumerate(space(name)):
        for weight in (False, True):
            oof = np.zeros(len(y))
            scores, elapsed = [], 0
            for a, b in inner:
                p, fit, predict = fit_partition(name, params, weight, X.iloc[a], y.iloc[a], X.iloc[b])
                oof[b] = p
                elapsed += fit + predict
                scores.append(average_precision_score(y.iloc[b], p))
            rows.append(dict(model=name, fold=fold, candidate=i, weighted=weight,
                             params=json.dumps(params), inner_ap=np.mean(scores),
                             inner_scores=json.dumps(scores), search_s=elapsed))
            predictions.append(oof)
    best = max(rows, key=lambda r: r["inner_ap"])
    result = pd.DataFrame(dict(row=V.index))
    for weight, col in [(False, "plain"), (True, "weighted_p")]:
        winner = max((r for r in rows if r["weighted"] == weight), key=lambda r:r["inner_ap"])
        p, fit, predict = fit_partition(name, json.loads(winner["params"]), weight, X, y, V)
        result[col] = p
        winner.update(fit_s=fit, predict_s=predict, selected=winner is best)
    result["raw"] = result.weighted_p if best["weighted"] else result.plain
    return rows, result, predictions[rows.index(best)]


def main():
    start = time.perf_counter()
    X, y = load_training()
    LOCAL.mkdir(exist_ok=True, parents=True)
    rows, internal, outer = [], [], []
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fold, (a,b) in enumerate(make_cv().split(X,y), 1):
            assignment = np.zeros(len(a), int)
            for j, (_, valid) in enumerate(inner_splits(y.iloc[a]), 1):
                assignment[valid] = j
            for name in MODELS:
                trials, pred, oof = search(name, X.iloc[a], y.iloc[a], X.iloc[b], fold)
                rows.extend(trials)
                internal.append(pd.DataFrame(dict(model=name, fold=fold, row=a, inner=assignment,
                                                  y=y.iloc[a].values, raw=oof)))
                outer.append(pred.assign(model=name, fold=fold, y=y.iloc[b].values))
                print(fold, name, round(time.perf_counter()-start, 1), len(caught))
            pd.DataFrame(rows).to_csv(TABLES / "hyperparameter_results.csv", index=False)
            for filename, data in [("inner", internal), ("outer", outer)]:
                pd.concat(data).to_csv(LOCAL / (filename+".csv"), index=False)
            meta = dict(seed=42, outer=5, inner=3, completed=fold, train_sha256=TRAIN_HASH,
                        versions={k:version(k) for k in ["scikit-learn","xgboost","pandas","numpy","scipy"]},
                        spaces={m:space(m) for m in MODELS}, warnings=list(set(str(w.message) for w in caught)),
                        search_fits=len(rows)*3, refits=len(outer)*2, seconds=time.perf_counter()-start)
            (LOCAL / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
