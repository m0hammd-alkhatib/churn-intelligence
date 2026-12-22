import pandas as pd
import streamlit as st
from dashboard.components import heading,kpis,grid,NAMES,group,status
from dashboard.services import example,schema,explain_one
from dashboard.charts import bars,scale,waterfall


def reset(long=False):
    for k,v in example(long).items():
        st.session_state["profile_"+k]=v
    st.session_state.pop("assessment",None)


def show():
    heading("Single Prediction","Assess one customer with the frozen model. Start with a synthetic example or replace its values.")
    examples,actions=st.columns([4,1])
    with examples.container(horizontal=True, gap="small"):
        st.button("New Customer Example",on_click=reset)
        st.button("Established Customer Example",on_click=reset,args=(True,))
    actions.button("Reset Form",on_click=reset,width="stretch")
    domains=schema()["categories"]
    record={}
    defaults=example()
    for title,fields in [
        ("Customer profile",["gender","SeniorCitizen","Partner","Dependents"]),
        ("Account & contract",["Contract","tenure"]),
        ("Phone, Internet & Services",["PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]),
        ("Billing & payment",["PaperlessBilling","PaymentMethod","MonthlyCharges","TotalCharges"])]:
        with group(title):
            cells=st.columns(3 if len(fields)==9 else len(fields))
            for i,k in enumerate(fields):
                key="profile_"+k
                cell=cells[i%len(cells)]
                st.session_state.setdefault(key,defaults[k])
                if k in domains:
                    choices=domains[k]
                    if k=="MultipleLines":
                        choices=choices[:2] if record["PhoneService"]=="Yes" else choices[2:]
                    if "No internet service" in choices:
                        choices=choices[2:] if record["InternetService"]=="No" else choices[:2]
                    if st.session_state[key] not in choices:
                        st.session_state[key]=choices[-1]
                    record[k]=cell.selectbox(NAMES[k],choices,format_func=(lambda value: ("No","Yes")[value]) if k=="SeniorCitizen" else str,key=key,disabled=len(choices)==1)
                else:
                    record[k]=cell.number_input(NAMES[k],min_value=0 if k=="tenure" else 0.,key=key)
    st.caption(f"{record['Contract']} · {record['tenure']} months · Internet: {record['InternetService']} · Monthly: {record['MonthlyCharges']:.2f} · {record['PaymentMethod']}")
    if st.session_state.get("assessment",(None,))[0]!=record:
        st.session_state.pop("assessment",None)
    if st.button("Assess Customer",type="primary"):
        with st.spinner("Scoring and explaining this profile…"):
            st.session_state.assessment=(record,explain_one(record))
    saved=st.session_state.get("assessment")
    if saved and saved[0]==record:
        out=saved[1]
        status(out["prediction"])
        kpis([("Churn probability",f"{out['probability']:.2%}"),("Review threshold",f"{out['threshold']:.0%}"),
              ("Model",out["model_version"])])
        scale(out["probability"],out["threshold"],"Churn probability","Probability")
        st.caption("Classification uses full precision. Review account context before outreach. Predictions are uncertain.")
        for col,key in zip(st.columns(2),["increasing","decreasing"]):
            col.markdown("**Risk-"+key+" factors · log-odds**")
            for item in out[key][:3]:
                feature=item["feature"]
                value=record[feature]
                if feature=="SeniorCitizen":
                    value=("No","Yes")[value]
                color="red" if key=="increasing" else "green"
                col.markdown(f"{NAMES[feature]} · {value} :{color}[{item['contribution']:+.3f}]")
            if not out[key]:
                col.caption("No factors in this direction.")
        frame=pd.Series(out["original"]).sort_values(key=abs,ascending=False)
        bars(frame.index[:8],frame.iloc[:8],"Signed SHAP · Log-odds",signed=True)
        st.caption("Coral raises the score and teal lowers it. Contributions do not measure causal effects or percentage points.")
        with st.expander("All contributions"):
            waterfall(frame,out["expected"])
            grid(frame.rename(index=NAMES).rename_axis("Feature").reset_index(name="Log-odds"))


show()
