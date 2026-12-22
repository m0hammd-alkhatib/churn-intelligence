"""Shared presentation conventions for the retention workspace."""
import streamlit as st

NAMES = dict(gender="Gender", SeniorCitizen="Senior Citizen", Partner="Has Partner",
             Dependents="Has Dependents", tenure="Customer Tenure (months)",
             Tenure="Customer Tenure", PhoneService="Phone Service", MultipleLines="Multiple Lines",
             InternetService="Internet Service", OnlineSecurity="Online Security",
             OnlineBackup="Online Backup", DeviceProtection="Device Protection",
             TechSupport="Technical Support", StreamingTV="Streaming TV",
             StreamingMovies="Streaming Movies", Contract="Contract Type",
             PaperlessBilling="Paperless Billing", PaymentMethod="Payment Method",
             MonthlyCharges="Monthly Charges", TotalCharges="Total Charges")


def heading(title, detail):
    with st.container(gap=None):
        st.title(title, anchor=False)
        st.caption(detail)


def section(title):
    st.subheader(title, anchor=False)


def group(title):
    panel = st.container(border=True, gap=None)
    panel.markdown(f"**{title}**")
    return panel


def kpis(items):
    for cell, item in zip(st.columns(len(items)), items):
        cell.metric(*item[:2], border=True, help=item[2] if len(item) > 2 else None)


def grid(df, **options):
    if df.empty:
        st.info("No rows match your selection.")
        return
    st.dataframe(df.rename(columns=NAMES), hide_index=True, width="stretch",
                 height=min(405, 38 + 35 * len(df)), **options)


def download(label, data, name):
    st.download_button(label, data, name, "text/csv" if name.endswith(".csv") else "text/markdown",
                       on_click="ignore")


def status(flag):
    from dashboard.services import LABELS
    st.badge(LABELS[int(flag)], color="red" if flag else "green")


def notice(message, warning=False):
    (st.warning if warning else st.info)(message)
