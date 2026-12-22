"""Render Phase 6A from frozen validation predictions without retraining."""
import argparse
import json
import os

from src.model_optimization import LOCAL, ROOT, TABLES, MODELS, space

os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.data_analysis import table

FIGURES = ROOT / "reports/figures/optimization"


def save(fig, name, title):
    fig.suptitle(title, fontsize=15, weight="bold", color="#193854")
    fig.tight_layout()
    fig.savefig(FIGURES / (name+".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def compare(df, filename, title):
    fig, ax = plt.subplots(figsize=(10,5))
    for j, col in enumerate(df):
        x = np.arange(len(df)) + (j-.5)*.16
        ax.scatter(x,df[col],label=col,s=65)
        for pos, value in zip(x,df[col]):
            ax.annotate(f"{value:.4f}",(pos,value),xytext=(0,10 if j else -16),
                        textcoords="offset points",ha="center",fontsize=10)
    ax.set_xticks(range(len(df)),df.index)
    ax.set_ylabel("Mean average precision")
    ax.margins(y=.35,x=.15)
    ax.legend(loc="upper center",ncol=2)
    save(fig,filename,title)


def plots(data, opt, pairs, trials, cal, business, curves, name, method):
    FIGURES.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid",palette="colorblind",font_scale=1.02)
    compare(pairs,"01_baseline","Training AP | Phase 5 fixed CV vs. Phase 6A nested outer CV")
    compare(opt.groupby("model")[["plain_ap","weighted_ap"]].mean(),"07_weights",
            "Outer CV | Separately tuned unweighted and weighted variants")
    fig, axes = plt.subplots(2,2,figsize=(11,7),sharey=True)
    for ax, (model,g) in zip(axes.flat,trials.groupby("model")):
        for weight, h in g.groupby("weighted"):
            agg = h.groupby("candidate").inner_ap.agg(["mean","std"])
            ax.errorbar(agg.index+(.05 if weight else -.05), agg["mean"],yerr=agg["std"],
                        fmt="o",capsize=4,label="Weighted" if weight else "Plain")
        ax.set(title=model,xticks=agg.index,xlabel="Candidate ID",ylabel="Inner AP")
    axes[0,0].legend(fontsize=9)
    save(fig,"02_search","Inner search | Mean AP ± SD across outer training partitions")
    fig,ax = plt.subplots(figsize=(9,6))
    for model,g in data.groupby("model"):
        p,r,_ = precision_recall_curve(g.y,g.raw)
        ax.plot(r,p,label=model)
    ax.axhline(data.y.mean(),ls=":",color="grey",label="Prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    ax.legend()
    save(fig,"03_pr","Outer OOF | Uncalibrated precision and recall")
    fig,ax = plt.subplots(figsize=(9,5))
    curves.groupby("threshold")[["precision","recall","f1","f2"]].mean().plot(ax=ax)
    ax.set(xlabel="Threshold",ylabel="Mean score",ylim=(0,1))
    save(fig,"04_threshold",f"Internal validation only | {name} • {method}")
    fig,axes = plt.subplots(2,2,figsize=(10,9),sharex=True,sharey=True)
    for ax,(model,g) in zip(axes.flat,data.groupby("model")):
        ax.plot([0,1],[0,1],"--",color="grey")
        for key in ["raw","sigmoid","isotonic"]:
            observed,score = calibration_curve(g.y,g[key],n_bins=10,strategy="quantile")
            ax.plot(score,observed,"o-",label=key,ms=4)
        ax.set(title=model,xlabel="Predicted probability",ylabel="Observed fraction")
    axes[0,0].legend()
    save(fig,"05_calibration","Outer OOF | Reliability by probability decile")
    fig,axes = plt.subplots(1,2,figsize=(11,5))
    for ax,metric in zip(axes,["brier","logloss"]):
        sns.heatmap(cal.pivot(index="model",columns="method",values=metric),annot=True,
                    fmt=".4f",cmap="YlGnBu",ax=ax,cbar=False)
        ax.set(title=metric,xlabel="",ylabel="")
    save(fig,"06_loss","Outer CV | Mean probability losses • lower is better")
    fig,ax = plt.subplots(figsize=(9,5))
    for row in business.itertuples():
        ax.scatter(row.contacts,row.tp,s=100,label=f"{row.policy}: {row.contacts} / {row.tp}")
    ax.set(xlabel="Customers contacted",ylabel="Churners detected")
    ax.legend()
    save(fig,"08_outreach",f"Outer OOF | Hypothetical outreach • {name} • {method}")
    fig,axes = plt.subplots(2,2,figsize=(9,7))
    for row,ax in zip(business.itertuples(),axes.flat):
        sns.heatmap([[row.tn,row.fp],[row.fn,row.tp]],annot=True,fmt="d",cmap="Blues",
                    vmin=0,vmax=4139,cbar=False,ax=ax)
        ax.set(title=row.policy,xlabel="Flagged",ylabel="Actual churn")
    save(fig,"09_confusion",f"Outer OOF | {name} • {method} • policy counts")


def read(name):
    return pd.read_csv(TABLES/(name+".csv"))


def summary():
    opt = read("optimization_results")
    cal = read("calibration_results").groupby(["model","method"]).mean().drop(columns="fold").reset_index()
    base = read("model_comparison").set_index("config").loc[MODELS,"ap_mean"]
    pairs = pd.DataFrame({"Phase 5":base,"Nested":opt.groupby("model").ap.mean()})
    print(pairs.round(5))
    print(opt.groupby("model").mean().drop(columns=["fold","candidate"]).round(5).to_string())
    print(opt.groupby("model").ap.std())
    print(cal.round(5).to_string(index=False))
    print(opt.groupby("model").apply(lambda g:list(zip(g.candidate,g.weighted))).to_dict())
    return opt,cal,pairs


def report(name, method, policy):
    opt,cal,pairs = summary()
    trials = read("hyperparameter_results")
    impact = read("business_impact")
    business = impact[(impact.model==name)&(impact.method==method)]
    selected = read("threshold_results")
    selected = selected[(selected.model==name)&(selected.method==method)&(selected.policy==policy)]
    data = pd.read_csv(LOCAL/"validation.csv")
    curves = pd.read_csv(LOCAL/"internal_curves.csv")
    plots(data,opt,pairs,trials,cal,business,curves[(curves.model==name)&(curves.method==method)],name,method)
    recommendation = dict(model=name, calibration=method, policy=policy, threshold_grid=[.05,.95,.01],
                          seed=42, positive=1, inner_folds=3, metric="average_precision",
                          search=space(name), compare_balanced=True,
                          instructions="Repeat inner AP selection on training only. Recompute OOF threshold. Do not average outer thresholds.")
    (LOCAL/"recommendation.json").write_text(json.dumps(recommendation,indent=2),encoding="utf8")
    averages = opt.groupby("model").mean().drop(columns=["candidate","fold"])
    averages["ap_sd"] = opt.groupby("model").ap.std()
    sections = ["# Optimization, calibration and outreach | Training only",
        "## Phase 6B proposal", f"{name} / {method} / {policy}. Refit the search on training "
        "data only. Derive a fresh operating point from internal predictions. No production "
        "estimator or final cutoff was saved. The 75% recall target is hypothetical.",
        "## Design",
        "Reuse five shuffled stratified outer folds. Three inner folds select by mean AP "
        "with seed 42. Every fit owns its preprocessing. The bounded grid pairs each "
        "parameter tuple with and without weighting. The best weighted and unweighted "
        "options are separately refitted; the inner AP winner supplies raw probabilities. "
        "Weights use only current fit labels: balanced logistic, negative/positive ratio "
        "for XGB and balanced sample weights for gradient boosting. One CPU worker.",
        "## Fixed Phase 5 CV vs nested outer AP",
        table(pairs.reset_index().round(5)), table(averages.reset_index().round(5)),
        "Phase 5 evaluated fixed settings. Outer scores here evaluate selection procedures "
        "whose winners may vary by fold. Prior training EDA, model screening and the "
        "six-month feature informed this shortlist. Small differences are descriptive. "
        "These are not independent estimates of final deployment performance.",
        "## Outer refits selected by inner AP",
        table(trials[trials.selected.eq(True)][['model','fold','candidate','weighted','params','inner_ap']].round(5)),
        "## Calibration",
        table(cal.round(5)),
        "Sigmoid fits logistic regression on clipped log odds. Isotonic requires at least "
        "1,000 examples. Calibrators use inner OOF probabilities and are cross-fitted "
        "by inner group for threshold selection. Their final fit uses all inner OOF "
        "probabilities to score outer validation. Internal scores reuse hyperparameter "
        "selection data and underlying inner training rows overlap. Only outer metrics "
        "are evaluation estimates. Inspect reliability by decile and validate independently "
        "before presenting individual probabilities as trustworthy.",
        "## Hypothetical outreach",
        table(business.round(5)), table(selected.round(5)),
        "The 91 cutoffs run from 0.05 to 0.95. Ties favor higher thresholds. "
        "Recall75 maximizes precision subject to internal recall ≥ 0.75, falling back "
        "to maximum recall if infeasible. Zero denominators return zero. Mean thresholds "
        "are descriptive. Counts pool the five outer partitions. TP counts detected "
        "departures, FN missed departures and FP outreach to retained customers. "
        "No assumed retention effect or monetary return. See tables/business_impact.csv "
        "for all combinations and tables/threshold_results.csv for fold details."]
    for path in sorted(FIGURES.glob("*.png")):
        sections.append(f"![{path.stem}](figures/optimization/{path.name})")
    (ROOT/"reports/model_optimization.md").write_text("\n\n".join(sections),encoding="utf8")
    print(business.round(4).to_string(index=False))
    print(selected[["fold","threshold","recall","precision"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("method",choices=["raw","sigmoid","isotonic"])
    parser.add_argument("policy",choices=["default","max_f1","max_f2","recall75"])
    args = parser.parse_args()
    report(args.model,args.method,args.policy)
