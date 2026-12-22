import pandas as pd
import streamlit as st
from dashboard.components import NAMES, heading, kpis, section, grid, download, notice
from dashboard.charts import rates, distribution, segments
from dashboard.data_access import training


def reset():
    for key in list(st.session_state):
        if key.startswith("filter_"):
            del st.session_state[key]


def show():
    heading("Customer Analytics","Training customers only · Historical departures divided by customers in each segment.")
    data=training()
    reference=data.Churn.mean()
    mask=pd.Series(True,index=data.index)
    active=[]
    with st.container(border=True):
        for cell,col in zip(st.columns(3),["Contract","InternetService","PaymentMethod"]):
            choices=cell.multiselect(NAMES[col],sorted(data[col].unique()),key="filter_"+col)
            if choices:
                mask &= data[col].isin(choices)
                active.append(", ".join(choices))
        a,b,c=st.columns(3)
        for cell,col in [(a,"tenure"),(b,"MonthlyCharges")]:
            lo,hi=data[col].min().item(),data[col].max().item()
            fmt="%d" if col=="tenure" else "%.2f"
            cell.caption(NAMES[col])
            low,high=cell.columns(2)
            step=1 if col=="tenure" else .01
            limits=(low.number_input("Minimum",lo,hi,lo,step,format=fmt,key="filter_min_"+col),
                    high.number_input("Maximum",lo,hi,hi,step,format=fmt,key="filter_max_"+col))
            if limits[0]>limits[1]:
                cell.warning("Minimum must not exceed maximum.")
            mask &= data[col].between(*limits)
            if limits!=(lo,hi):
                active.append(f"{NAMES[col]} {fmt % limits[0]} to {fmt % limits[1]}")
        senior=c.selectbox("Senior Citizen",["All","Yes","No"],key="filter_senior")
        if senior!="All":
            mask &= data.SeniorCitizen.eq(int(senior=="Yes"))
            active.append("Senior: "+senior)
        summary=" · ".join(active) or "All training customers"
        a,b=st.columns([1,3],vertical_alignment="center")
        a.button("Reset Filters",on_click=reset)
        b.caption(summary)
    d=data[mask].copy()
    if d.empty:
        notice("No matching customers. Broaden the ranges or reset filters.")
        return
    kpis([("Customers",f"{len(d):,}"),("Observed churn",f"{d.Churn.mean():.2%}"),
          ("Average tenure",f"{d.tenure.mean():.1f} mo"),("Average monthly charges",f"{d.MonthlyCharges.mean():.2f}")])
    d["Tenure"]=pd.cut(d.tenure,[-1,6,12,24,48,float("inf")],labels=["0–6","7–12","13–24","25–48","49+"])
    section("Observed churn by segment")
    st.caption(f"Dotted line · Fixed training rate {reference:.2%} across all filters. Coral above, teal below, blue equal.")
    for left,right in [("Contract","Tenure"),("PaymentMethod","InternetService"),("TechSupport","OnlineSecurity")]:
        for cell,col in zip(st.columns(2),[left,right]):
            with cell:
                rates(segments(d,col),NAMES[col],reference)
    for cell,col in zip(st.columns(2),["MonthlyCharges","tenure"]):
        with cell:
            distribution(d,col)
    section("Segment details")
    col=st.selectbox("Group by",["Contract","Tenure","InternetService","PaymentMethod","TechSupport","OnlineSecurity"],
                     format_func=NAMES.get)
    rows=segments(d,col)[["segment","customers","retained","churned","rate"]]
    rows.columns=["Segment","Customers","Retained","Churned","Observed Churn Rate"]
    st.caption(f"{summary} · Total {len(d):,} · Retained {len(d)-d.Churn.sum():,} · Churned {d.Churn.sum():,} · {d.Churn.mean():.2%}")
    grid(rows,column_config={**{k:st.column_config.NumberColumn(format="localized") for k in rows.columns[1:4]},
                             "Observed Churn Rate":st.column_config.NumberColumn(format="percent")})
    if (rows.Customers<30).any() or (rows.Churned<5).any():
        notice("Rates may be unstable in segments with fewer than 30 customers or five departures.",True)
    download("Download Segment Summary",rows.to_csv(index=False).encode(),"segments.csv")


show()
