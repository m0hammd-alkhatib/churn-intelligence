"""CPU-only baseline comparison. No holdout access or model persistence."""

import json
import platform
from hashlib import sha256
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.data_cleaning import ROOT
from src.model_evaluation import evaluate
from src.preprocessing import TRAIN_HASH, load_training, make_cv, make_preprocessor

LOCAL = ROOT / "models/baselines"
TABLES = ROOT / "reports/tables"


def classifiers():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent", random_state=42),
        "Logistic": LogisticRegression(solver="lbfgs", l1_ratio=0., max_iter=2000, random_state=42),
        "Tree": DecisionTreeClassifier(random_state=42),
        "Forest": RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42),
        "Gradient": GradientBoostingClassifier(n_estimators=100, learning_rate=.1,
                                                max_depth=3, random_state=42),
        "XGB": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.1, device="cpu",
                             tree_method="hist", n_jobs=1, random_state=42,
                             objective="binary:logistic", eval_metric="logloss"),
    }


def configurations():
    for name, classifier in classifiers().items():
        family = "linear" if name == "Logistic" else "tree"
        for engineered in ([False] if name == "Dummy" else [False, True]):
            variant = "extra" if engineered else "base"
            info = dict(config=f"{name}-{variant}", model=name, variant=variant)
            yield info, Pipeline([("prep", make_preprocessor(family, engineered)),
                                  ("classifier", classifier)])


def main():
    X, y = load_training()
    splits = list(make_cv().split(X, y))
    meta = dict(python=platform.python_version(), versions={k: version(k) for k in
                ["scikit-learn", "pandas", "numpy", "scipy", "xgboost", "matplotlib", "seaborn"]},
                train_sha256=TRAIN_HASH, validation_sha256=sha256(
                    np.concatenate([v for _, v in splits]).astype("<i8").tobytes()).hexdigest(),
                seed=42, folds=5, shuffle=True, threshold=.5, positive=1, parameters={}, failures={})
    folds, oof = [], []
    LOCAL.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for info, pipe in configurations():
            key = info["config"]
            meta["parameters"][key] = pipe[-1].get_params()
            try:
                f, p = evaluate(pipe, X, y, splits, info)
            except Exception as exc:
                meta["failures"][key] = repr(exc)
                print(key, repr(exc))
                continue
            folds.append(f)
            oof.append(p)
            print(key, f.ap.mean(), f.warnings.unique())
    (LOCAL / "metadata.json").write_text(json.dumps(meta, default=str, indent=2), encoding="utf8")
    pd.concat(folds).to_csv(TABLES / "cv_fold_results.csv", index=False)
    pd.concat(oof).to_csv(LOCAL / "oof.csv", index=False)
    if meta["failures"]:
        raise RuntimeError(meta["failures"])


if __name__ == "__main__":
    main()
