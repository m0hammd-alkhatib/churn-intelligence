"""Independent portfolio scenarios. No local data or inference imports."""
from random import Random

import pandas as pd
import streamlit as st

from dashboard.charts import donut, rates, segments
from dashboard.components import NAMES, download, grid, heading, kpis, section

SEED = 104729
MIN_GROUP = 20
CONTRACTS = ("Month-to-month", "One year", "Two year")
SERVICES = ("DSL", "Fiber optic", "No")
LABEL = "Synthetic demonstration data"


def scenarios():
    rng = Random(SEED)
    rows = []
    for contract, frequency in zip(CONTRACTS, (32, 18, 9)):
        for internet, base in zip(SERVICES, (35, 59, 0)):
            for _ in range(120):
                phone = internet == "No" or rng.choice([True, False])
                lines = rng.choice(["Yes", "No"]) if phone else "No phone service"
                extras = [rng.choice(["Yes", "No"]) if base else "No internet service"
                          for _ in range(6)]
                tenure = rng.randint(1, 72)
                monthly = base + 20 * phone + 5 * (lines == "Yes") + 6 * extras.count("Yes")
                rows.append(dict(
                    gender=rng.choice(["Male", "Female"]), SeniorCitizen=rng.randrange(2),
                    Partner=rng.choice(["Yes", "No"]), Dependents=rng.choice(["Yes", "No"]),
                    tenure=tenure, PhoneService="Yes" if phone else "No", MultipleLines=lines,
                    InternetService=internet, OnlineSecurity=extras[0], OnlineBackup=extras[1],
                    DeviceProtection=extras[2], TechSupport=extras[3], StreamingTV=extras[4],
                    StreamingMovies=extras[5], Contract=contract,
                    PaperlessBilling=rng.choice(["Yes", "No"]),
                    PaymentMethod=rng.choice(["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"]),
                    MonthlyCharges=monthly, TotalCharges=monthly * tenure,
                    Churn=int(rng.randrange(100) < frequency)))
    return pd.DataFrame(rows)


def summary(data, field):
    rows = segments(data, field)
    # Withhold the entire breakdown, including complementary cells.
    if len(data) < MIN_GROUP or rows.customers.lt(MIN_GROUP).any():
        return rows.iloc[:0]
    return rows


def analytics(interactive):
    data = scenarios()
    heading("Customer Analytics" if interactive else "Executive Overview",
            LABEL + " · Fictional outcomes for exploring retention patterns.")
    field = "Contract"
    if interactive:
        left, right, reset = st.columns([3, 3, 1], vertical_alignment="bottom")
        if reset.button("Reset"):
            for key in ("demo_contract", "demo_service"):
                st.session_state.pop(key, None)
        for cell, name, col, options, key in [
            (left, "Contract", "Contract", CONTRACTS, "demo_contract"),
            (right, "Internet service", "InternetService", SERVICES, "demo_service"),
        ]:
            choice = cell.selectbox(name, ("All", *options), key=key)
            if choice != "All":
                data = data[data[col] == choice]
        if data.Contract.nunique() == 1:
            field = "InternetService"
    rows = summary(data, field)
    if rows.empty:
        st.info("Select a larger group to see the breakdown.")
        return
    churn = int(data.Churn.sum())
    rate = churn / len(data)
    with st.container(key="customer_summary"):
        kpis([("Customers", f"{len(data):,}"), ("Retained", f"{len(data)-churn:,}"),
              ("Churned", f"{churn:,}"), ("Churn rate", f"{rate:.1%}"),
              ("Avg. monthly bill", f"${data.MonthlyCharges.mean():.2f}")])
    a, b = st.columns(2)
    with a:
        donut(["Retained", "Churned"], [len(data)-churn, churn], "Customer outcomes")
    with b:
        rates(rows, "Churn by " + ("contract" if field == "Contract" else "internet service"),
              rate, baseline="Selection")
    if interactive:
        display_rows = rows.rename(columns={"segment": "Segment", "customers": "Customers",
                                             "retained": "Retained", "churned": "Churned",
                                             "rate": "Churn Rate"})
        grid(display_rows.assign(**{"Churn Rate": rows.rate.map("{:.2%}".format)}))
        download("Download synthetic summary", rows.to_csv(index=False).encode(),
                 "synthetic_summary.csv")
    else:
        st.caption("Equal-sized service and contract groups · Outcomes are simulated, not model predictions.")
        st.page_link(st.session_state.pages["analytics"], label="Explore segments", icon=":material/analytics:")


def render(key, title):
    if key in ("overview", "analytics"):
        analytics(key == "analytics")
        return
    if key in ("single_prediction", "batch_prediction"):
        heading(title, LABEL + " · Input preview only")
        examples = scenarios().drop(columns="Churn").iloc[[0, 480, 960]].reset_index(drop=True)
        st.info("Live inference is unavailable in the portfolio demo. The trained model stays in the authorized local edition.")
        if key == "single_prediction":
            choice = st.radio("Example contract", CONTRACTS, horizontal=True)
            record = examples.iloc[CONTRACTS.index(choice)]
            for cell, part in zip(st.columns(2), (record.iloc[:10], record.iloc[10:])):
                with cell:
                    grid(part.rename(index=NAMES).astype(str).rename_axis("Field").reset_index(name="Example"))
        else:
            section("Example input file")
            st.caption("Uploads are disabled. Use these fictional profiles to inspect the 19 input fields.")
            grid(examples)
            download("Download synthetic template", examples.to_csv(index=False).encode(),
                     "synthetic_template.csv")
        return
    heading(title, "Portfolio Demo · Local edition capabilities")
    content = {
        "model_performance": ("Historical evaluation is restricted",
            "The local edition compares ranking, precision and recall on a held-out sample. "
            "Calibration compares predicted probabilities with observed outcomes. "
            "Synthetic dashboard counts do not measure model performance."),
        "explainable_ai": ("SHAP explanations are restricted",
            "The local edition shows global feature importance and how individual inputs "
            "move a prediction from its baseline. Contributions describe model behavior, not causality. "
            "No customer explanations or model outputs are served here."),
        "model_information": ("Customer churn classification",
            "The local XGBoost classifier uses 19 customer inputs for retention review. "
            "Its historical evaluation does not establish performance on future populations. "
            "Human review is required before outreach."),
    }
    label, description = content[key]
    with st.container(border=True):
        section(label)
        st.write(description)
    st.caption("Interactive here · Synthetic analytics and sample profiles")
    st.caption("Local only · Live scoring, uploads, evaluation and SHAP")
