import streamlit as st

from dashboard.components import heading,kpis,section
from dashboard.data_access import snapshot,table
from dashboard.charts import bars,donut,rates


def show():
    policy,m,retained,lost=snapshot()
    total=retained+lost
    heading("Executive Overview", "IBM Telco · Full dataset · Historical customer outcomes")
    with st.container(key="customer_summary"):
        kpis([("Customers",f"{total:,}"),("Retained",f"{retained:,}"),("Churned",f"{lost:,}"),
          ("Observed churn rate",f"{lost/total:.2%}")])
    segments=table("segments")
    contracts=segments[segments.feature=="Contract"]
    a,b=st.columns(2)
    with a:
        donut(["Retained","Churned"],[retained,lost],"Customer mix · Full dataset")
    with b:
        rows=contracts.rename(columns={"group":"segment"}).assign(rate=contracts.churned/contracts.customers)
        rates(rows,"Observed churn by contract · Training",contracts.churned.sum()/contracts.customers.sum())
    row=contracts.loc[contracts.rate_pct.idxmax()]
    early=segments[segments.feature=="TenureMonths"].iloc[0]
    st.markdown(f"**Training sample** · {row.group} customers account for {row.share_of_churn_pct:.1f}% of departures. "
            f"Observed churn in months {early.group} reached {early.rate_pct:.1f}% among {early.customers:,} customers.")
    section("Independent holdout · Model performance")
    kpis([("ROC AUC",f"{m.auc:.4f}"),("Recall",f"{m.recall:.2%}"),
              ("Review cutoff",f"{policy['threshold']:.0%}"),("XGBoost version",policy["version"])])
    top=table("shap_original_importance").head(6)
    bars(top.feature,top.importance,"Training drivers · Mean absolute SHAP in log-odds")
    a,b=st.columns(2)
    a.page_link(st.session_state.pages["single_prediction"],label="Assess one customer",icon=":material/person:")
    b.page_link(st.session_state.pages["analytics"],label="Explore customer segments",icon=":material/analytics:")


show()
