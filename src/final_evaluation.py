"""Independent evaluation only. No fitting, calibration or threshold search."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

from src.data_analysis import table
from src.data_cleaning import ROOT
from src.data_split import TEST, load_verified
from src.inference import FINAL, Predictor, verify
from src.probability_calibration import quality
from src.threshold_analysis import decisions

TEST_HASH = "bb965b65a41686f52ba452ea5c69f5073457c161ae47e8d2099f1d0b88b744d1"


def breakdown(X,y,p,t):
    groups = X[["Contract","InternetService","SeniorCitizen","gender"]].copy()
    groups["Tenure"] = pd.cut(X.tenure,[-1,6,12,24,48,np.inf],
                              labels=["0–6","7–12","13–24","25–48","49+"])
    rows = []
    for name in groups:
        for label,idx in groups.groupby(name,observed=True).indices.items():
            count = int(y[idx].sum())
            rows.append(dict(feature=name,group=label,n=len(idx),positives=count,
                             unstable=len(idx)<50 or min(count,len(idx)-count)<20,
                             **decisions(y[idx],p[idx],t)))
    return pd.DataFrame(rows)


def summarize(y,p,t,reps=1000):
    thresholds = [.5,t]
    def calculate(a,b):
        q = quality(a,b)
        return [dict(**q,**decisions(a,b,v)) for v in thresholds]
    point = calculate(y,p)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(reps):
        idx = rng.integers(len(y),size=len(y))
        if len(np.unique(y[idx]))==2:
            draws.append(calculate(y[idx],p[idx]))
    rows = []
    for i,v in enumerate(thresholds):
        for k,value in point[i].items():
            lo,hi = np.percentile([d[i][k] for d in draws],[2.5,97.5])
            rows.append(dict(threshold=v,metric=k,value=value,lower=lo,upper=hi))
    return pd.DataFrame(point,index=thresholds).rename_axis("threshold").reset_index(),pd.DataFrame(rows)


def figures(y,p,t,metrics,bins,groups,folder):
    os.environ["MPLCONFIGDIR"] = str(ROOT/".cache/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    folder.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid",palette=["#146583","#cb542b"])

    def save(fig,name,title):
        fig.suptitle("Independent holdout | "+title,weight="bold",fontsize=14)
        fig.tight_layout()
        fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight")
        plt.close(fig)

    for roc in [True,False]:
        fig,ax=plt.subplots(figsize=(8,5))
        if roc:
            x,z,_=roc_curve(y,p)
            ax.plot([0,1],[0,1],"--",color="grey")
            ax.set(xlabel="False positive rate",ylabel="True positive rate")
        else:
            z,x,_=precision_recall_curve(y,p)
            ax.axhline(y.mean(),ls="--",color="grey")
            ax.set(xlabel="Recall",ylabel="Precision")
        ax.plot(x,z,lw=2)
        ax.set(xlim=(0,1),ylim=(0,1.02))
        save(fig,"01_roc" if roc else "02_pr",
             f"ROC • AUC {metrics.auc.iloc[0]:.3f}" if roc else f"Precision–recall • AP {metrics.ap.iloc[0]:.3f}")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,r in zip(axes,metrics.itertuples()):
        sns.heatmap([[r.tn,r.fp],[r.fn,r.tp]],annot=True,fmt="d",vmin=0,vmax=len(y)-y.sum(),
                    cmap="Blues",ax=ax,cbar=False)
        ax.set(title=f"Threshold {r.threshold:.2f}",xlabel="Predicted",ylabel="Actual")
    save(fig,"03_confusion","Classification counts")
    for numeric,cols in [(True,["accuracy","precision","recall","f1","f2","specificity","balanced_accuracy"]),
                         (False,["contacts","tp","fn","fp"])]:
        fig,ax=plt.subplots(figsize=(9,5))
        view=metrics.set_index("threshold")[cols].T
        if not numeric:
            view.index=["Contacted","Detected","Missed","False alerts"]
        view.plot.barh(ax=ax)
        if numeric:
            ax.set_xlim(0,1)
        else:
            ax.set_xlabel("Customers")
        for bars in ax.containers:
            ax.bar_label(bars,fmt="%.3f" if numeric else "%.0f",padding=3)
        ax.legend(title="Cutoff",loc="upper left",bbox_to_anchor=(1.06,1))
        save(fig,"04_metrics" if numeric else "07_outreach",
             "Classification scores" if numeric else "Hypothetical outreach")
    fig,ax=plt.subplots(figsize=(7,6))
    ax.plot([0,1],[0,1],"--",color="grey")
    ax.plot(bins.predicted,bins.observed,"o-")
    ax.set(xlabel="Mean predicted probability",ylabel="Observed churn rate",xlim=(0,1),ylim=(0,1))
    save(fig,"05_calibration","Reliability by probability band")
    fig,ax=plt.subplots(figsize=(9,5))
    for k,label in enumerate(["Retained","Churned"]):
        ax.hist(p[y==k],bins=np.linspace(0,1,26),alpha=.7,label=label)
    ax.axvline(t,ls="--",color="black",label=f"Cutoff {t}")
    ax.set(xlabel="Churn probability",ylabel="Customers")
    ax.legend()
    save(fig,"06_distribution","Raw probabilities")
    fig,ax=plt.subplots(figsize=(10,8))
    labels=[f"{r.feature}: {r.group} (n={r.n})"+(" *" if r.unstable else "") for r in groups.itertuples()]
    for col,marker in [("recall","o"),("precision","x")]:
        ax.scatter(groups[col],labels,marker=marker,label=col,s=55)
    ax.set(xlim=(0,1),xlabel="Score   •   * small sample or fewer than 20 in either class")
    ax.legend(bbox_to_anchor=(1,1))
    save(fig,"08_subgroups",f"Subgroup metrics at {t}")


def export(X,y,p,t,root,reps=1000):
    tables = root/"tables"
    tables.mkdir(parents=True,exist_ok=True)
    metrics,ci=summarize(y,p,t,reps)
    groups=breakdown(X,y,p,t)
    bins=pd.DataFrame(dict(predicted=p,observed=y)).groupby(
        pd.cut(p,np.linspace(0,1,11),include_lowest=True),observed=True).agg(
        n=("predicted","size"),predicted=("predicted","mean"),observed=("observed","mean")
        ).rename_axis("band").reset_index()
    impact=metrics[["threshold","contacts","contact_pct","tp","fn","fp"]].copy()
    for k in ["contacts","tp"]:
        impact["additional_"+k]=impact[k]-impact[k].iloc[0]
    for name,frame in [("final_test_metrics",metrics),("final_bootstrap",ci),
                       ("final_confusion_matrices",metrics[["threshold","tn","fp","fn","tp"]]),
                       ("final_business_impact",impact),("final_calibration",bins),("subgroup_evaluation",groups)]:
        frame.to_csv(tables/(name+".csv"),index=False)
    figures(y,p,t,metrics,bins,groups,root/"figures/final_evaluation")
    return metrics,ci,groups,bins,impact


def main():
    service=Predictor()
    if (FINAL/"holdout_predictions.csv").exists():
        raise FileExistsError("Holdout already scored")
    data=load_verified(TEST,TEST_HASH)
    X=data.drop(columns=["Churn","customerID"])
    y=data.Churn.to_numpy()
    scored=service.batch(X)
    scored.assign(actual=y,customerID=data.customerID).to_csv(FINAL/"holdout_predictions.csv",index=False)
    metrics,ci,groups,bins,impact=export(X,y,scored.probability.to_numpy(),service.threshold,ROOT/"reports")
    if verify()!=service.freeze:
        raise ValueError("Frozen bundle changed")
    print(metrics.round(5).to_string(index=False))
    print(groups[["feature","group","n","positives","recall","precision","unstable"]].round(3).to_string(index=False))
    print(bins.round(4).to_string(index=False))


if __name__=="__main__":
    main()
