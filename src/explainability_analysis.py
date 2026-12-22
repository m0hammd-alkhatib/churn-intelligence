"""Training-only explainability exports for the frozen Telco model."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from src.explainability import ChurnExplainer, ROOT, FREEZE, TOL, shap
from src.inference import verify
from src.preprocessing import load_training, TRAIN_HASH
from src.data_analysis import table

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REPORT = ROOT/"reports"
FIG = REPORT/"figures/explainability"
CACHE = ROOT/"models/explainability"
BLUE, RED = "#136480", "#b84128"


def examples(X, probability):
    p = probability.sample(frac=1, random_state=42)
    picks = {"low":p.idxmin(), "high":p.idxmax(), "near":(p-.31).abs().idxmin()}
    long = p[X.Contract.loc[p.index].ne("Month-to-month") & (p>=.31)]
    if len(long):
        picks["long"] = long.idxmax()
    return picks


def summarize(groups, feature, grouped, scores):
    rows = []
    for label, idx in groups.groupby(groups, observed=True).groups.items():
        contributions = grouped.loc[idx, feature]
        others = grouped.loc[idx].sum(axis=1)-contributions
        p = scores.loc[idx,"probability"]
        rows.append(dict(feature=feature,group=label,n=len(idx),mean=contributions.mean(),
                         q10=contributions.quantile(.1),median=contributions.median(),
                         q90=contributions.quantile(.9),other_mean=others.mean(),
                         opposing=int((others*contributions<0).sum()),risk_mean=p.mean(),
                         risk_q10=p.quantile(.1),risk_median=p.median(),risk_q90=p.quantile(.9),
                         flagged=int((p>=.31).sum())))
    return pd.DataFrame(rows)


def save(name,title,ax=None):
    fig=plt.gcf()
    if ax is None:
        ax=plt.gca()
    ax.set_title("Training | "+title,loc="left",fontsize=13,pad=20,weight="bold")
    fig.savefig(FIG/(name+".png"),dpi=300,bbox_inches="tight",pad_inches=.3)
    plt.close(fig)


def plots(X,v,g,s,z,imp,orig,profiles):
    sns.set_theme(style="whitegrid",font_scale=1.04)
    for key,frame,metric,label in [
        ("01_gain",imp,"gain","Mean gain per split"),
        ("02_transformed",imp,"importance","Mean absolute SHAP (log-odds)"),
        ("03_original",orig,"importance","Mean absolute grouped SHAP (log-odds)")]:
        top=frame.nlargest(12,metric).iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,6))
        bars=ax.barh(top.feature,top[metric],color=BLUE)
        ax.bar_label(bars,fmt="%.3f",padding=4)
        ax.margins(x=.16)
        ax.set_xlabel(label)
        save(key,label)
    np.random.seed(42)
    ax=shap.plots.beeswarm(shap.Explanation(v.values,data=z,feature_names=list(v)),
                           max_display=14,plot_size=(10,8),show=False)
    ax.set_xlabel("Contribution to churn log-odds")
    save("04_beeswarm","TreeSHAP direction and magnitude",ax)
    for i,col in enumerate(["tenure","MonthlyCharges","TotalCharges"],5):
        fig,ax=plt.subplots(figsize=(9,5))
        ax.scatter(X[col],g[col],s=8,alpha=.23,color=BLUE)
        ax.axhline(0,color="grey",ls="--")
        ax.set(xlabel=col,ylabel="Signed contribution (log-odds)")
        save(f"{i:02}_{col}",col+" contribution")
    fig,ax=plt.subplots(figsize=(10,5))
    dots=ax.scatter(X.tenure,g.tenure,c=X.MonthlyCharges,cmap="viridis",s=10,alpha=.65)
    fig.colorbar(dots,ax=ax,label="Monthly charges")
    ax.set(xlabel="Tenure (months)",ylabel="Tenure contribution (log-odds)")
    save("08_relationship","Tenure colored by monthly charges")
    for key,values,label in [("09_contract",g.Contract,"Contract contribution (log-odds)"),
                             ("10_risk",s.probability,"Predicted churn probability")]:
        fig,ax=plt.subplots(figsize=(9,5))
        sns.boxplot(x=X.Contract,y=values,color="#89c6d1",fliersize=2,ax=ax)
        ax.set(xlabel="Contract",ylabel=label)
        if key=="10_risk":
            ax.axhline(.31,color=RED,ls="--",label="Decision threshold 0.31")
            ax.legend()
        save(key,label+" by contract")
    for i,(label,idx) in enumerate(profiles.items(),11):
        parts=g.loc[idx].sort_values(key=abs,ascending=False)
        use=parts.iloc[:7].copy()
        use["Other 12 features"]=parts.iloc[7:].sum()
        start=s.expected.iloc[0]
        left=start+use.cumsum()-use
        fig,ax=plt.subplots(figsize=(10,6))
        bars=ax.barh(use.index,use,left=left,color=np.where(use>0,RED,BLUE))
        ax.bar_label(bars,labels=[f"{x:+.3f}" for x in use],padding=4)
        ax.invert_yaxis()
        ax.axvline(start,ls=":",color="grey",label=f"Expected {start:.3f}")
        ax.axvline(s.margin[idx],ls="--",color="black",label=f"Output {s.margin[idx]:.3f}")
        ax.set_xlabel("Cumulative churn log-odds   •   Red increases, blue decreases")
        ax.margins(x=.2)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
        save(f"{i}_{label}",f"{label.title()} example • probability {s.probability[idx]:.4%}")


def main():
    X,_=load_training()
    for path in [CACHE,FIG]:
        path.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    service=ChurnExplainer()
    init=perf_counter()-start
    tick=perf_counter()
    v,g,s,errors,z=service.explain(X)
    duration=perf_counter()-tick
    gain=service.model.get_booster().get_score(importance_type="gain")
    imp=pd.DataFrame(dict(feature=v.columns,original=service.owners,
                          importance=v.abs().mean().values,
                          gain=[gain.get(f"f{i}",0.) for i in range(46)]))
    imp=imp.sort_values("importance",ascending=False)
    orig=g.abs().mean().sort_values(ascending=False).rename_axis("feature").reset_index(name="importance")
    tenure=pd.cut(X.tenure,[-1,6,12,24,48,np.inf],labels=["0–6","7–12","13–24","25–48","49+"])
    groups={}
    for col in X:
        labels=tenure if col=="tenure" else pd.qcut(X[col],4) if col in ["MonthlyCharges","TotalCharges"] else X[col]
        groups[col]=summarize(labels,col,g,s)
    picks=examples(X,s.probability)
    local={}
    latency=[]
    for label,i in picks.items():
        record=X.loc[i].to_dict()
        t=perf_counter()
        local[label]=service.single(record)
        latency.append(perf_counter()-t)
    examples_table=pd.DataFrame([dict(example=k,feature=col,log_odds=value)
                                 for k,row in local.items() for col,value in row["original"].items()])
    frames={"shap_transformed_importance":imp,"shap_original_importance":orig,
            "xgboost_feature_importance":imp.sort_values("gain",ascending=False),
            "shap_contract_analysis":groups["Contract"],"shap_tenure_analysis":groups["tenure"],
            "shap_demographic_analysis":pd.concat([groups["SeniorCitizen"],groups["gender"]]),
            "shap_example_contributions":examples_table,"shap_direction":pd.concat(groups.values())}
    for name,frame in frames.items():
        frame.to_csv(REPORT/"tables"/(name+".csv"),index=False)
    np.savez_compressed(CACHE/"values.npz",transformed=v.values,original=g.values,
                        transformed_names=np.array(v.columns.tolist()),original_names=np.array(g.columns.tolist()),
                        scores=s.values,score_names=np.array(s.columns.tolist()))
    (CACHE/"examples.json").write_text(json.dumps(local,allow_nan=False),encoding="utf8")
    meta=dict(model="1.0.0",manifest=FREEZE,train=TRAIN_HASH,shap=shap.__version__,rows=len(X),
              seed=42,method="tree_path_dependent",background_rows=0,unit="positive log-odds",
              init_s=init,global_s=duration,local_median_s=float(np.median(latency)),
              array_bytes=v.values.nbytes+g.values.nbytes+z.nbytes,errors=errors,tolerance=TOL,
              expected=float(s.expected.iloc[0]))
    print(meta)
    plots(X,v,g,s,z,imp,orig,picks)
    files=sorted(FIG.glob("*.png"))
    if len(files)!=10+len(picks):
        raise ValueError("Chart count mismatch")
    for f in files:
        with Image.open(f) as im:
            if round(im.info["dpi"][0])!=300:
                raise ValueError("Unexpected DPI")
            im.verify()
    meta.update(png_bytes=sum(f.stat().st_size for f in files),cache_bytes=(CACHE/"values.npz").stat().st_size)
    (CACHE/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    if verify()!=FREEZE:
        raise ValueError("Bundle changed")
    report(meta,X,picks,local,frames,files)


def report(meta,X,picks,local,frames,files):
    parts=["# Explaining frozen churn scores | Training only",
           "TreeExplainer uses tree_path_dependent weights stored in the fitted trees. "
           "No external background or holdout rows. Positive class 1 uses raw log-odds. "
           "Add signed SHAP values to the expected margin, then apply sigmoid once. "
           "Positive contributions increase the score relative to the reference. "
           "They are neither percentage points nor estimated intervention effects.",
           "## Verified run","~~~json\n"+json.dumps(meta,indent=2)+"\n~~~",
           "Times exclude imports. Global time includes validation, prediction, attribution "
           "and aggregation. Local timing is the median of four warm calls. Memory counts "
           "three dense arrays only. The SHA-256 training fingerprint identifies all rows in order.",
           "## Importance",
           "The fitted column slices and encoder category widths map 46 columns to 19 predictors. "
           "For each customer first sum signed contributions per predictor. Then average "
           "absolute grouped values across customers. Summing magnitudes first would miss "
           "cancellation. Gain averages split improvement where a column was used. "
           "SHAP includes both presence and absence of indicators across all customers.",
           table(frames["shap_transformed_importance"].head(10).round(5)),
           table(frames["shap_original_importance"].head(10).round(5)),
           "## Direction and dispersion",
           "Mean and quantiles refer to signed log-odds. Opposing counts rows where all other "
           "features combined have the opposite sign. Risk fields summarize fitted probabilities. "
           "See [all directions](tables/shap_direction.csv). Color gradients do not establish interactions."]
    for key in ["contract","tenure","demographic"]:
        parts.append(table(frames["shap_"+key+"_analysis"].round(4)))
    parts.extend(["## Reading this snapshot",
                  "Tenure leads individual columns. Monthly contracts lead gain, and Contract "
                  "leads after grouping. Monthly indicators tend to raise scores while fixed "
                  "terms lower them. Other predictors oppose the contract effect for 219 annual "
                  "customers, but only 20 annual scores cross the cutoff. No two-year score does. "
                  "Short tenure tends to raise scores. The highest monthly charge quartile "
                  "has a positive mean charge contribution yet lower average predicted risk "
                  "than the preceding quartile. Other factors matter.",
                  "Fiber, absent online security, absent support and electronic checks have "
                  "positive average contributions. High accumulated charges tend to lower scores. "
                  "Correlated services can share attribution. Direct effects for gender and "
                  "senior status are much smaller than contract or tenure.",
                  "The independent report previously recorded contract recall of 86.32%, 5.56% "
                  "and 0% for monthly, annual and two-year contracts. Training attributions "
                  "describe score patterns and cannot identify causes of independent errors. "
                  "Low direct demographic importance cannot exclude proxy effects or certify fairness.",
                  "## Illustrative training profiles",
                  "Minimum and maximum probability, closest to 0.31, then highest nonmonthly "
                  "score at or above 0.31 if available. Ties use seed 42. Extremes are atypical. "
                  "Profiles omit identifiers. A flag identifies a review candidate, not a confirmed departure."])
    for name,i in picks.items():
        row=local[name]
        parts.extend([f"### {name.title()}",
                      f"{X.Contract[i]}, {X.InternetService[i]} internet, tenure in months: {X.tenure[i]}. "
                      f"Probability {row['probability']:.6%}, flag {row['prediction']}, margin {row['margin']:.5f}."])
        for direction in ["increasing","decreasing"]:
            parts.append(direction.title()+ " factors — "+(" ".join(
                a["description"] for a in row[direction][:3]) or "None above zero in this direction."))
        parts.append({"low":"Long tenure and the two-year term reinforce the low score.",
                      "high":"Short tenure and a monthly agreement dominate small offsets.",
                      "near":"The flag is sensitive to rounding. Compare the full score with 0.31.",
                      "long":"Other features outweigh the annual contract discount on the margin."}[name])
    parts.extend(f"![{f.stem}](figures/explainability/{f.name})" for f in files)
    (REPORT/"explainability_report.md").write_text("\n\n".join(parts),encoding="utf8")


if __name__=="__main__":
    main()
