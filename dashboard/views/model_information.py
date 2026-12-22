import pandas as pd
import streamlit as st
from dashboard.components import NAMES, heading, grid, section, kpis, download, notice
from dashboard.data_access import snapshot, table, read, REPORT, FINAL
from dashboard.services import schema


def show():
    policy,_,a,b=snapshot()
    meta=read(FINAL/"model_metadata.json")
    heading("Model Information",f"Telco churn · XGBoost ({meta['model']}) v{meta['version']} · IBM Telco Customer Churn")
    kpis([("Training",f"{meta['rows']:,}"),("Independent holdout",f"{a+b-meta['rows']:,}"),
          ("Original features",len(meta["features"])),("Review threshold",f"{policy['threshold']:.0%}")])
    section("Known limitations")
    notice("Annual contracts have weak detection. A random split provides no temporal validation. Future performance is uncertain. No comprehensive fairness assessment or guaranteed financial impact. Human review is required.",True)
    section("Development methodology")
    st.write("1. Validate and clean records, stratify 80/20, then explore training customers.\n"
             "2. Pass through numeric fields and one-hot encode categories within folds. Compare models using cross-validation.\n"
             "3. Optimize XGBoost by five-fold average precision, freeze the policy and evaluate once on the independent holdout.\n"
             "4. Explain training scores with grouped TreeSHAP contributions.")
    with st.expander("Model configuration"):
        grid(pd.DataFrame([(k,str(v)) for k,v in meta["parameters"].items()],columns=["Parameter","Value"]))
    with st.expander("Input schema · 19 required predictors"):
        spec=schema()
        d=table("feature_dictionary")
        d=d[d.origin=="original"][["feature","meaning","type"]].copy()
        d["Allowed values / constraints"]=d.feature.map({**spec["numeric"],**{k:", ".join(map(str,v)) for k,v in spec["categories"].items()}})
        d.insert(0,"Feature",d.feature.map(NAMES))
        grid(d.rename(columns=dict(feature="CSV field",meaning="Description",type="Type")))
        st.caption("No missing or padded values. Use No phone service for Multiple Lines exactly when Phone Service is No. Use No internet service for every internet add-on exactly when Internet Service is No.")
    section("Security and privacy")
    st.write("Use trusted local joblib files, matching code and pinned dependencies. Checksums detect modifications but do not authenticate bundles. Minimize identifiers and keep customer predictions private.")
    card=read(REPORT/"model_card.md")
    with st.expander("Complete model card"):
        st.markdown(card.replace("[Training TreeSHAP](explainability_report.md)","Training TreeSHAP"))
    download("Download Model Card",card,"model_card.md")
    st.link_button("IBM Telco dataset source","https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv")


show()
