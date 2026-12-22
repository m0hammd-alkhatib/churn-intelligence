"""Churn Intelligence entry point."""
import logging
import os
from pathlib import Path
import streamlit as st

local = os.environ.get("CHURN_APP_MODE") == "local"


def demo_page(key, title):
    from dashboard.demo import render

    def show():
        render(key, title)

    show.__name__ = key
    return show


if local:
    os.environ["MPLCONFIGDIR"]=str(Path(__file__).resolve().parent/".cache/matplotlib")
st.set_page_config(page_title="Churn Intelligence",layout="wide",initial_sidebar_state="expanded",page_icon=":material/insights:")
st.html(Path(__file__).parent / "dashboard/style.css")
st.sidebar.title("Churn Intelligence")
st.sidebar.caption("Customer Retention Analytics" if local else "Portfolio Demo")
pages={}
for key,title,icon in [
    ("overview","Executive overview","space_dashboard"),("analytics","Customer analytics","analytics"),
    ("single_prediction","Single prediction","person"),("batch_prediction","Batch prediction","upload_file"),
    ("model_performance","Model performance","monitoring"),("explainable_ai","Explainable AI","account_tree"),
    ("model_information","Model information","info")]:
    pages[key]=st.Page(f"dashboard/views/{key}.py" if local else demo_page(key, title.title() if key != "explainable_ai" else title),title=title.title() if title!="Explainable AI" else title,icon=f":material/{icon}:",url_path=key,default=key=="overview")
st.session_state.pages=pages
items=list(pages.values())
groups={"Insights":items[:2],"Retention Review":items[2:4],"Model Evidence":items[4:]}
page=st.navigation(groups,position="hidden")
for label,links in groups.items():
    st.sidebar.markdown(f"**{label}**")
    for link in links:
        st.sidebar.page_link(link)
st.sidebar.divider()
st.sidebar.caption("IBM Telco  ·  XGBoost v1.0.0" if local else "Synthetic demonstration data")
try:
    if local and page is not pages["batch_prediction"]:
        for key in ("batch_token", "batch_result", "id_query", "risk_filter"):
            st.session_state.pop(key, None)
    page.run()
except (FileNotFoundError, KeyError, OSError) as exc:
    logging.getLogger("churn").warning("Unavailable input %s (%s)", page.url_path, type(exc).__name__)
    if not local:
        st.error("Demo unavailable. Please retry later.")
        st.stop()
    st.error("Required artifact unavailable. Restore the matching reports, training snapshot and trusted model bundle.")
except ValueError:
    logging.getLogger("churn").warning("Validation failure on %s", page.url_path)
    st.error("Validation failed. Check the input schema and matching artifact versions.")

except Exception as exc:
    logging.getLogger("churn").error("Page failure %s (%s)", page.url_path, type(exc).__name__)
    st.error("Unable to display this page. Please retry or contact the operator.")
