"""One pass per training fold for both scores and out-of-fold probabilities."""

import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.base import clone

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "ap", "balanced_accuracy"]
TIMES = ["fit_s", "predict_s"]
KEY = ["config", "model", "variant"]


def positive(model, X):
    index, = np.flatnonzero(np.asarray(model.classes_) == 1)
    p = model.predict_proba(X)[:, index]
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid churn probability")
    return p


def scores(y, p):
    pred = np.asarray(p) >= .5
    precision, recall, f1, _ = m.precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0)
    return dict(accuracy=m.accuracy_score(y, pred), precision=precision, recall=recall,
                f1=f1, roc_auc=m.roc_auc_score(y, p), ap=m.average_precision_score(y, p),
                balanced_accuracy=m.balanced_accuracy_score(y, pred))


def evaluate(pipe, X, y, splits, info):
    seen = np.zeros(len(X), dtype=int)
    rows, predictions = [], []
    for fold, (train, valid) in enumerate(splits, 1):
        if not np.array_equal(np.sort(np.r_[train, valid]), np.arange(len(X))):
            raise ValueError("Overlap or incomplete fold")
        seen[valid] += 1
        model = clone(pipe)
        fit_X, fit_y, val_X, actual = X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = perf_counter()
            model.fit(fit_X, fit_y)
            middle = perf_counter()
            prob = positive(model, val_X)
            end = perf_counter()
        rows.append(dict(**info, fold=fold, **scores(actual, prob), fit_s=middle-start,
                         predict_s=end-middle, warnings=" | ".join(
                             f"{w.category.__name__}: {w.message}" for w in caught)))
        predictions.append(pd.DataFrame(dict(**info, fold=fold, train_row=valid,
                                             actual=actual.to_numpy(), predicted=(prob >= .5).astype(int),
                                             probability=prob)))
    if not (seen == 1).all():
        raise ValueError("Every training row must be predicted once")
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def aggregate(folds):
    result = folds.groupby(KEY)[METRICS + TIMES].agg(["mean", "std"])
    result.columns = ["_".join(pair) for pair in result.columns]
    return result.reset_index().sort_values("ap_mean", ascending=False).reset_index(drop=True)


def charts(summary, pooled, comparison, folder):
    import os
    from src.data_cleaning import ROOT
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    folder.mkdir(exist_ok=True, parents=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    colors = dict(zip(summary.model.unique(), sns.color_palette("colorblind", 6)))
    labels = summary.config.tolist()

    def save(fig, name, title):
        fig.suptitle(title, weight="bold", fontsize=16)
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    for cols, name, title in [(METRICS, "01_scores", "Mean scores"),
                              (["precision", "recall", "f1"], "04_tradeoffs", "Threshold 0.50")]:
        fig, ax = plt.subplots(figsize=(12 if len(cols) > 3 else 8, 7))
        data = summary.set_index("config")[[c+"_mean" for c in cols]]
        data.columns = [c.replace("balanced_accuracy", "Bal. acc.").replace("roc_auc", "ROC AUC")
                        .replace("ap", "AP") for c in cols]
        sns.heatmap(data, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
        ax.set_ylabel("")
        save(fig, name, "Training CV | " + title)

    for col, name, title in [("ap", "02_ap", "Average precision"),
                             ("roc_auc", "03_auc", "ROC AUC"), ("fit_s", "09_time", "Fit seconds")]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, row in summary.iterrows():
            avg, sd = row[col+"_mean"], row[col+"_std"]
            ax.errorbar(avg, i, xerr=sd, fmt="o", capsize=4, color=colors[row.model])
            ax.text(1.02, i, f"{avg:.3f} ± {sd:.3f}", transform=ax.get_yaxis_transform(), va="center")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(title + " (mean ± fold SD)")
        save(fig, name, "Training CV | " + title)

    for roc, name in [(True, "05_roc"), (False, "06_pr")]:
        fig, ax = plt.subplots(figsize=(11, 6))
        for key in labels:
            g = pooled[pooled.config == key]
            if roc:
                x, y, _ = m.roc_curve(g.actual, g.probability)
            else:
                y, x, _ = m.precision_recall_curve(g.actual, g.probability)
                if key == "Dummy-base":
                    x, y = [0, 1], [g.actual.mean()] * 2
            ax.plot(x, y, color=colors[g.model.iloc[0]], label=key, lw=1.6,
                    linestyle="--" if key.endswith("extra") else "-")
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate" if roc else "Recall",
               ylabel="True positive rate" if roc else "Precision")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5))
        save(fig, name, "Training OOF | " + ("ROC curves" if roc else "Precision–recall curves"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key in zip(axes, labels[:3]):
        g = pooled[pooled.config == key]
        sns.heatmap(m.confusion_matrix(g.actual, g.predicted), annot=True, fmt="d", ax=ax,
                    cmap="Blues", cbar=False, vmin=0, vmax=(g.actual == 0).sum())
        ax.set(title=key, xlabel="Predicted", ylabel="Actual")
    save(fig, "07_confusion", "Training OOF | Top three by CV average precision • threshold 0.50")

    fig, ax = plt.subplots(figsize=(10, 5))
    for variant, marker in [("base", "o"), ("extra", "x")]:
        ax.scatter(comparison[variant], comparison.model, label=variant, marker=marker, s=90)
    ax.legend()
    ax.set_xlabel("Mean average precision")
    save(fig, "08_features", "Training CV | Original vs. engineered predictors")


def main():
    from src.data_analysis import table
    from src.data_cleaning import ROOT
    reports = ROOT / "reports"
    tables = reports / "tables"
    folds = pd.read_csv(tables / "cv_fold_results.csv")
    pooled = pd.read_csv(ROOT / "models/baselines/oof.csv")
    assignment = pooled.pivot(index="train_row", columns="config", values="fold")
    if (assignment.shape != (5634, 11) or assignment.isna().any().any()
            or not assignment.nunique(axis=1).eq(1).all()):
        raise ValueError("Invalid OOF coverage or inconsistent folds")
    summary = aggregate(folds)
    overall = pd.DataFrame([dict(config=k, **scores(g.actual, g.probability),
                                 **dict(zip(["tn", "fp", "fn", "tp"],
                                            m.confusion_matrix(g.actual, g.predicted).ravel())))
                            for k, g in pooled.groupby("config")]).set_index("config").loc[summary.config].reset_index()
    pairs = folds.pivot(index=["model", "fold"], columns="variant", values="ap").dropna()
    pairs["delta"] = pairs.extra - pairs.base
    comparison = pairs.groupby("model").mean()
    comparison["delta_sd"] = pairs.groupby("model").delta.std()
    comparison = comparison.reset_index()
    for name, data in [("model_comparison", summary), ("feature_comparison", comparison),
                       ("oof_summary", overall)]:
        data.to_csv(tables / f"{name}.csv", index=False)
        print(data.round(4).to_string(index=False))
    charts(summary, pooled, comparison, reports / "figures/model_comparison")
    write_report(reports, summary, overall, comparison, folds, table)


def write_report(reports, summary, overall, comparison, folds, table):
    results = summary[["config"]].copy()
    for metric in METRICS + TIMES:
        results[metric] = summary.apply(
            lambda r: f"{r[metric+'_mean']:.4f} ± {r[metric+'_std']:.4f}", axis=1)
    sections = ["# Baseline comparison | Training cross-validation",
        "Five shared shuffled stratified folds, seed 42. Churn = 1. "
        "All preprocessing was fitted inside each fold. The holdout remains reserved. "
        "Base uses 19 inputs and extra adds six exploratory features including a "
        "tenure cutoff informed by training EDA. No tuning, weighting or resampling.",
        "## Ranking by mean average precision",
        "AP uses recall increments weighted by precision, without trapezoidal interpolation. "
        "Predictions use p ≥ 0.50. Undefined precision, recall and F1 are assigned zero. "
        "Mean ± sample SD across folds. Times are seconds per fold including preprocessing "
        "for fit and validation probability prediction respectively.",
        table(results), f"{len(folds)} completed fits. {folds.warnings.notna().sum()} folds with warnings. "
        "See [individual scores](tables/cv_fold_results.csv) and local models/baselines/metadata.json "
        "for run parameters and failures.",
        "## Candidates for further evaluation",
        ", ".join(summary.config[:3]) + " lead by mean AP. The gaps are small relative "
        "to fold variability. Retain the simpler logistic baseline as a cost reference. "
        "No production winner has been selected.",
        "## Paired AP differences", table(comparison.round(5)),
        "Delta = extra minus base on matching folds. Effects are small and inconsistent "
        "across families. This exploratory comparison cannot establish generalization gains.",
        "## Pooled training OOF", table(overall.round(4)),
        "Each row was scored once per configuration by a pipeline fitted on other customers. "
        "Pooling scores across fitted models can change rankings relative to fold means. "
        "Compare false negatives with outreach volume before selecting a threshold. "
        "The dummy PR reference is the training prevalence.",
        "## Figures"]
    for path in sorted((reports / "figures/model_comparison").glob("*.png")):
        sections.append(f"![{path.stem}]({path.relative_to(reports).as_posix()})")
    (reports / "model_comparison.md").write_text("\n\n".join(sections), encoding="utf8")


if __name__ == "__main__":
    main()
