import streamlit as st
from dashboard.components import NAMES, heading, section, kpis, grid, notice
from dashboard.data_access import snapshot, table, figure
from dashboard.charts import matrix


def show():
    policy,m,_,_=snapshot()
    heading("Model Performance",f"Independent holdout · {int(m.tp+m.fp+m.tn+m.fn):,} customers · Frozen threshold {policy['threshold']:.0%} · XGBoost v{policy['version']}")
    kpis([("ROC-AUC",f"{m.auc:.4f}","Ranking across thresholds"),
          ("Average precision",f"{m.ap:.4f}","Precision weighted by recall increments"),
          ("Recall",f"{m.recall:.2%}","Share of departures detected")])
    kpis([("Precision",f"{m.precision:.2%}","Share of flags that churned"),
          ("Accuracy",f"{m.accuracy:.2%}","Share classified correctly"),
          ("F1 score",f"{m.f1:.4f}","Harmonic mean of precision and recall")])
    section("Decision threshold comparison")
    metrics=table("final_test_metrics")
    old=metrics.set_index("threshold").loc[.5]
    cols=["threshold","recall","precision","accuracy","contacts","tp","fn","fp"]
    rows=metrics[cols].copy()
    for col in cols[:4]:
        rows[col]=rows[col].map("{:.2%}".format)
    rows.columns=["Threshold","Recall","Precision","Accuracy","Flagged","Detected","Missed","False positives"]
    grid(rows)
    notice(f"At {m.name:.0%}, {m.tp-old.tp:.0f} more departures detected ({1-m.fn/old.fn:.2%} fewer missed), "
           f"{m.contacts-old.contacts:.0f} additional flags and {m.fp-old.fp:.0f} more false positives. Retention outcomes and savings were not measured.")
    for cell,row in zip(st.columns(2),metrics.itertuples()):
        with cell:
            matrix(row)
    section("Subgroup coverage")
    sub=table("subgroup_evaluation")
    recall=sub[sub.feature=="Contract"].set_index("group").recall
    notice("Recall · "+" · ".join(f"{k} {v:.2%}" for k,v in recall.items())+
           ". Small samples limit interpretation. Precision is undefined without flags. Recall is undefined without departures. No fairness certification.",True)
    key=st.selectbox("Compare by",sub.feature.unique().tolist(),format_func=NAMES.get)
    group=sub[sub.feature==key][["group","n","positives","tp","recall","precision","accuracy","unstable"]].copy()
    selected=sub.loc[group.index]
    group.loc[selected.contacts.eq(0),"precision"]=float("nan")
    group.loc[selected.positives.eq(0),"recall"]=float("nan")
    for col in ["recall","precision","accuracy"]:
        group[col]=group[col].map("{:.2%}".format,na_action="ignore").fillna("Undefined")
    group.columns=["Group","Customers","Churned","Detected","Recall","Precision","Accuracy","Unstable"]
    grid(group)
    with st.expander("ROC and precision–recall · Original scientific figures"):
        for cell,key in zip(st.columns(2),["01_roc","02_pr"]):
            with cell:
                figure("final_evaluation/"+key)
    with st.expander("Probability reliability and 95% bootstrap intervals"):
        kpis([("Brier score",f"{m.brier:.4f}"),("Log loss",f"{m.logloss:.4f}")])
        st.write("Calibration · Mean predicted probability and observed churn by probability band")
        grid(table("final_calibration").rename(columns=dict(band="Band",n="Customers",predicted="Predicted",observed="Observed")))
        figure("final_evaluation/05_calibration")
        ci=table("final_bootstrap")
        st.write("Holdout estimates and 95% bootstrap bounds at the frozen threshold")
        grid(ci[ci.threshold==m.name].drop(columns="threshold").rename(columns=dict(metric="Metric",value="Estimate",lower="Lower",upper="Upper")).round(4))
    with st.expander("Development comparisons · Training only"):
        st.write("Baseline models · Five-fold cross-validation means")
        grid(table("model_comparison")[["config","ap_mean","roc_auc_mean","recall_mean","f1_mean"]].round(4)
             .rename(columns=dict(config="Configuration",ap_mean="AP",roc_auc_mean="ROC-AUC",recall_mean="Recall",f1_mean="F1")))
        st.write("Pooled out-of-fold estimates")
        grid(table("oof_summary").round(4))
        st.write("XGBoost optimization · Five-fold average precision by candidate")
        grid(table("final_search_results")[["candidate","ap_mean","ap_std"]].drop_duplicates().round(4)
             .rename(columns=dict(candidate="Candidate",ap_mean="Mean AP",ap_std="AP standard deviation")))


show()
