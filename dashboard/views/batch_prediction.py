from hashlib import sha256
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from dashboard.components import heading, kpis, grid, section, download
from dashboard.charts import display, scale, BLUE
from dashboard.services import template, parse, export, predict_batch, schema, MAX_ROWS, review_rows
from dashboard.data_access import read, FINAL


def show():
    heading("Batch Prediction","Use authorized data only. Uploads and results stay in memory for this session.")
    section("1  ·  Prepare customer data")
    download("Download Synthetic Template",template(),"customer_template.csv")
    with st.expander("Required fields & allowed values"):
        st.write("Supply all 19 predictors. Optional customerID is hidden in previews. Omit Churn.")
        st.json(schema())
    section("2  ·  Upload CSV")
    file=st.file_uploader(f"UTF-8 CSV · 2 MiB · up to {MAX_ROWS:,} customers",type="csv")
    demo=file is None and st.checkbox("Use the two synthetic sample customers")
    if file is None and not demo:
        st.session_state.pop("batch_result",None)
        st.session_state.pop("batch_token",None)
        st.caption("Next · Validate and preview → Run predictions → Review and export")
        return
    raw=template() if demo else file.getvalue()
    name="Synthetic sample" if demo else file.name
    token=(name,sha256(raw).hexdigest())
    if st.session_state.get("batch_token")!=token:
        for key in ("batch_result","risk_filter","id_query"):
            st.session_state.pop(key,None)
        st.session_state.batch_token=token
    section("3  ·  Validate and preview")
    st.text(f"{'Synthetic sample' if demo else 'Uploaded CSV'} · {len(raw):,} bytes")
    try:
        frame,ids=parse(raw,"sample.csv" if demo else name)
    except ValueError as exc:
        st.error(str(exc))
        st.button("4  ·  Run Predictions",disabled=True)
        return
    st.badge(f"Validated · {len(frame):,} customers",color="green")
    with st.expander("First five rows · Identifiers hidden",expanded="batch_result" not in st.session_state):
        grid(frame.head())
    if st.button("4  ·  Run Predictions",type="primary"):
        with st.spinner("Checking the model and scoring all rows…"):
            st.session_state.batch_result=predict_batch(frame,ids)
    result=st.session_state.get("batch_result")
    if result is None:
        return
    section("5  ·  Review and export")
    n=len(result)
    flagged=result[result.prediction.eq(1)]
    share=len(flagged)/n
    kpis([("Customers processed",f"{n:,}"),("Flagged for review",f"{len(flagged):,}"),
          ("Not flagged",f"{n-len(flagged):,}"),("Review workload",f"{share:.2%}"),
          ("Avg. churn probability",f"{result.probability.mean():.2%}")])
    st.caption("Workload is the share flagged for review. Actual churn is unknown.")
    scale(share,None,"Review workload · Coral flagged / teal not flagged","Flagged")
    if n>=20:
        counts,edges=np.histogram(result.probability,bins=10,range=(0,1))
        fig=go.Figure(go.Bar(x=edges[:-1]+.05,y=counts,marker_color=BLUE,
            customdata=np.column_stack([edges[:-1],edges[1:]]),
            hovertemplate="%{customdata[0]:.0%} – %{customdata[1]:.0%} · %{y:,} customers<extra></extra>"))
        fig.update_xaxes(tickformat=".0%",range=[0,1])
        fig.update_yaxes(title="Customers",tickformat=",d",dtick=1 if max(counts)<10 else None)
        threshold=read(FINAL/"decision_policy.json")["threshold"]
        fig.add_vline(x=threshold,line_dash="dot",annotation_text=f"Review ≥ {threshold:.0%}")
        display(fig,"Predicted churn probability")
    choice=st.radio("Review status",["All","Flagged","Not flagged"],horizontal=True,key="risk_filter")
    query=st.text_input("Find customer ID · IDs remain hidden",key="id_query") if ids is not None else ""
    view=review_rows(result,choice,query)
    st.caption(f"Showing {len(view):,} of {n:,} customers · Row refers to upload order.")
    grid(view[["Row","probability","Decision"]].rename(columns={"Decision":"Review Status"}),
         column_config={"probability":st.column_config.NumberColumn("Churn Probability",format="percent")})
    a,b=st.columns(2)
    with a:
        download("Download All Predictions",export(result),"predictions.csv")
    with b:
        download("Download Flagged Customers",export(flagged),"flagged.csv")
    st.caption("Exports preserve upload order and optional IDs, regardless of filters. Formula prefixes are escaped.")


show()
