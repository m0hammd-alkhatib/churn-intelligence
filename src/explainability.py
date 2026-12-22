"""Path-dependent TreeSHAP for the trusted v1 churn pipeline."""
import json
import os

import numpy as np
import pandas as pd
from scipy.special import expit

from src.inference import FINAL, ROOT, Predictor, validate

os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
import shap

FREEZE = "4171d5f7b524aac7ad3bbec8f78c3254296501427e32873483e5367986535b82"
TOL = 1e-5


def mapping(columns):
    owners = [None] * len(columns.get_feature_names_out())
    for key, transformer, inputs in columns.transformers_:
        if key == "num":
            labels = list(inputs)
        elif key == "cat" and transformer.drop is None:
            labels = [col for col, levels in zip(inputs, transformer.categories_, strict=True)
                      for _ in levels]
        else:
            raise ValueError("Unexpected preprocessing branch")
        section = columns.output_indices_[key]
        if len(owners[section]) != len(labels):
            raise ValueError("Encoder width changed")
        owners[section] = labels
    return owners


def rank(values, record, direction):
    items = sorted(values.items(), key=lambda pair: -direction*pair[1])
    verb = "raises" if direction == 1 else "lowers"
    return [dict(feature=k, contribution=v,
                 description=f"{k} = {record[k]} {verb} the churn score by {abs(v):.4f} log-odds.")
            for k,v in items if v*direction > 0][:5]


class ChurnExplainer:
    def __init__(self):
        self.service = Predictor()
        meta = json.loads((FINAL/"model_metadata.json").read_text())
        self.prep, self.model = self.service.pipeline.steps[0][1], self.service.pipeline[-1]
        self.names = self.prep.get_feature_names_out().tolist()
        self.owners = mapping(self.prep[-1])
        if (self.service.freeze != FREEZE or self.service.threshold != .31
                or self.names != meta["transformed"] or len(self.names) != 46
                or set(self.owners) != set(self.service.names)
                or list(self.model.classes_) != [0,1]):
            raise ValueError("Unexpected frozen model or feature order")
        self.tree = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent",
                                       model_output="raw")

    def explain(self, X):
        scores = self.service.batch(X)
        z = self.prep.transform(X[self.service.names])
        raw = self.model.predict(z, output_margin=True).astype(float)
        result = self.tree(z)
        values = pd.DataFrame(result.values.astype(float), columns=self.names, index=X.index)
        sums = values.T.groupby(self.owners, sort=False).sum().T[self.service.names]
        base = np.asarray(result.base_values, dtype=float).reshape(-1)
        reconstructed = base + values.sum(axis=1).to_numpy()
        errors = dict(margin=float(np.max(abs(reconstructed-raw))),
                      probability=float(np.max(abs(expit(reconstructed)-scores.probability))),
                      aggregation=float(np.max(abs(values.sum(axis=1)-sums.sum(axis=1)))))
        if (not np.isfinite(values.values).all() or not np.isfinite(list(errors.values())).all()
                or max(errors.values()) > TOL or len(np.unique(base)) != 1):
            raise ValueError(f"TreeSHAP reconstruction failed: {errors}")
        return values, sums, scores.assign(margin=raw, expected=base), errors, z

    def single(self, record):
        if not isinstance(record,dict):
            raise ValueError("Expected a customer dictionary")
        values, sums, scores, _, _ = self.explain(pd.DataFrame([record]))
        grouped = sums.to_dict("records")[0]
        return dict(**scores.to_dict("records")[0], threshold=self.service.threshold,
                    model_version="1.0.0", unit="churn log-odds", positive_class=1,
                    transformed=values.to_dict("records")[0], original=grouped,
                    increasing=rank(grouped, record, 1), decreasing=rank(grouped, record, -1))
