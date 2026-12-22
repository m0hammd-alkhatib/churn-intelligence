"""Select policies internally, then evaluate fixed decisions on outer validation."""
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.model_optimization import LOCAL, TABLES
from src.probability_calibration import check, cross_calibrate, quality

METHODS = ["raw", "sigmoid", "isotonic"]


def metrics(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    recall = tp / max(1, tp+fn)
    specificity = tn / max(1, tn+fp)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, contacts=tp+fp, contact_pct=100*(tp+fp)/n,
                accuracy=(tp+tn)/n, precision=tp/max(1,tp+fp), recall=recall,
                specificity=specificity, balanced_accuracy=(recall+specificity)/2,
                f1=2*tp/max(1,2*tp+fp+fn), f2=5*tp/max(1,5*tp+fp+4*fn))


def decisions(y, p, threshold):
    pred = check(p) >= threshold
    tn, fp, fn, tp = np.bincount(2*np.asarray(y, int)+pred, minlength=4)
    return metrics(tp,fp,tn,fn)


def select(y, p):
    curve = pd.DataFrame([dict(threshold=t, **decisions(y,p,t)) for t in np.arange(5,96)/100])
    feasible = curve[curve.recall >= .75]
    def best(frame, metric):
        return frame.sort_values([metric, "threshold"]).threshold.iloc[-1]
    return dict(default=.5, max_f1=best(curve,"f1"), max_f2=best(curve,"f2"),
                recall75=best(feasible,"precision") if len(feasible) else best(curve,"recall")), curve


def main():
    start = time.perf_counter()
    train = pd.read_csv(LOCAL/"inner.csv")
    outer = pd.read_csv(LOCAL/"outer.csv")
    trials = pd.read_csv(TABLES/"hyperparameter_results.csv")
    if len(outer) != 4*5634 or outer.duplicated(["row","model"]).any():
        raise ValueError("Incomplete outer predictions")
    calibration, policies, curves, optimized = [], [], [], []
    with threadpool_limits(1):
        for (model,fold), g in outer.groupby(["model","fold"]):
            inner = train[(train.model==model)&(train.fold==fold)]
            if set(inner.row) & set(g.row) or len(inner)+len(g)!=5634:
                raise ValueError("Invalid nesting")
            info = dict(model=model, fold=fold)
            winner = trials[(trials.model==model)&(trials.fold==fold)&trials.selected.eq(True)].iloc[0]
            optimized.append(dict(**info, candidate=winner.candidate, weighted=winner.weighted,
                                  fit_s=winner.fit_s,predict_s=winner.predict_s,
                                  **quality(g.y,g.raw), plain_ap=quality(g.y,g.plain)["ap"],
                                  weighted_ap=quality(g.y,g.weighted_p)["ap"],
                                  plain_brier=quality(g.y,g.plain)["brier"],
                                  weighted_brier=quality(g.y,g.weighted_p)["brier"]))
            for method in METHODS:
                internal, external = cross_calibrate(method, inner, g.raw)
                outer.loc[g.index,method] = external
                train.loc[inner.index,method] = internal
                calibration.append(dict(**info,method=method, **quality(g.y,external)))
                thresholds, curve = select(inner.y, internal)
                curves.append(curve.assign(**info,method=method))
                for policy,t in thresholds.items():
                    policies.append(dict(**info,method=method,policy=policy,threshold=t,
                                         feasible=bool(curve.recall.max()>=.75),
                                         **decisions(g.y,external,t)))
    results = pd.DataFrame(policies)
    totals = []
    for (model,method,policy), g in results.groupby(["model","method","policy"]):
        totals.append(dict(model=model,method=method,policy=policy,mean_threshold=g.threshold.mean(),
                           **metrics(*g[["tp","fp","tn","fn"]].sum())))
    for name, data in [("calibration_results",calibration),("threshold_results",policies),
                       ("business_impact",totals),("optimization_results",optimized)]:
        pd.DataFrame(data).to_csv(TABLES/(name+".csv"),index=False)
    pd.concat(curves).to_csv(LOCAL/"internal_curves.csv",index=False)
    outer.to_csv(LOCAL/"validation.csv",index=False)
    train.to_csv(LOCAL/"internal_calibrated.csv",index=False)
    print("Calibration and policy seconds",time.perf_counter()-start)


if __name__ == "__main__":
    main()
