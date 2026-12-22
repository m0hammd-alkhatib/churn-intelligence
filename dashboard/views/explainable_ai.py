import math
import streamlit as st
from dashboard.components import heading, grid, section, status, kpis
from dashboard.data_access import table, figure, read, ROOT, FINAL
from dashboard.charts import bars, waterfall


def show():
    meta=read(ROOT/"models/explainability/metadata.json")
    heading("Explainable AI",f"Training explanations · {meta['rows']:,} customers · TreeSHAP {meta['shap']}")
    st.write("Mean absolute SHAP ranks typical contribution magnitude across customers, regardless of direction.")
    top=table("shap_original_importance").sort_values("importance",ascending=False)
    if not st.toggle("Show all 19 original features"):
        top=top.head(10)
    bars(top.feature,top.importance,"Original features · Mean absolute SHAP")
    with st.expander("Advanced · Encoded columns and split gain"):
        st.write("Gain measures average improvement at tree splits. SHAP measures contributions across customers.")
        grid(table("shap_transformed_importance").round(5).rename(columns=dict(feature="Encoded column",original="Source",importance="Mean absolute SHAP",gain="Split gain")))
        figure("explainability/04_beeswarm")
    section("Illustrative training profiles")
    st.caption("Selected training examples only. These do not provide independent validation.")
    choices={"Low probability":"low","High probability":"high","Near threshold":"near","Annual contract":"long"}
    key=st.radio("Profile",list(choices),horizontal=True)
    examples=table("shap_example_contributions")
    values=examples[examples.example==choices[key]].set_index("feature").log_odds
    margin=meta["expected"]+values.sum()
    probability=1/(1+math.exp(-margin))
    threshold=read(FINAL/"decision_policy.json")["threshold"]
    status(probability>=threshold)
    kpis([("Reconstructed probability",f"{probability:.2%}"),("Review threshold",f"{threshold:.0%}"),("Final log-odds",f"{margin:+.4f}")])
    waterfall(values,meta["expected"])
    section("Feature relationships")
    st.caption("Original scientific plots preserve point positions without sending interactive training records. Color shows association, not a formal interaction test.")
    plots={"Contract":"09_contract","Tenure":"05_tenure","Monthly charges":"06_MonthlyCharges","Tenure by monthly charges":"08_relationship"}
    selected=st.radio("Relationship",list(plots),horizontal=True)
    figure("explainability/"+plots[selected])
    with st.expander("Methodology · TreeSHAP"):
        st.write("Local signed effects add to the reference log-odds to reconstruct the model margin. The sigmoid converts this margin to probability. Values are not percentage points. Grouping encoded effects before taking absolute values preserves each original feature’s net effect. Global importance averages those magnitudes. Shared information affects attribution. Neither causality nor fairness follows from these patterns.")


show()
