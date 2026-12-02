import json
from pathlib import Path

import pandas as pd
import streamlit as st

from download_model import download_model
from predict import API_URL, load_model

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "suburbs_2021.geojson"
ALL_WA = "Show all WA"

st.set_page_config(page_title="WA Housing Model 2021", layout="wide")


@st.cache_data
def load_data():
    """Load the suburb boundaries and a table of their values."""
    with open(DATA_PATH, encoding="utf-8") as f:
        geojson = json.load(f)
    suburbs = pd.DataFrame([feature["properties"] for feature in geojson["features"]])
    return geojson, suburbs


@st.cache_resource
def get_model():
    """Download the model if needed, then load it once for all users."""
    download_model()
    return load_model()


geojson, suburbs = load_data()
model, model_info = get_model()

# Sidebar: suburb choice and where predictions come from
with st.sidebar:
    suburb_name = st.selectbox("Suburb", [ALL_WA] + sorted(suburbs["suburb_name"]))
    if API_URL:
        st.info(f"Predictions from the service at {API_URL}")
    else:
        st.info("Predictions from the dashboard's own copy of the model")
    st.caption(
        "611 WA suburbs with at least 20 renting households. "
        "Source: ABS Census 2021 (CC BY 4.0)."
    )

# Row for the chosen suburb, or None when showing all of WA
suburb = None if suburb_name == ALL_WA else suburbs[suburbs["suburb_name"] == suburb_name].iloc[0]

st.title("WA Housing Model 2021")
st.write("Median weekly rent across WA suburbs, and what suburbs like a chosen one tend to rent for.")
map_tab, profile_tab, scenario_tab = st.tabs(["Map", "Suburb profile", "Scenario"])

with profile_tab:
    if suburb is None:
        st.info("Choose a suburb in the sidebar to see its profile.")

with scenario_tab:
    if suburb is None:
        st.info("Choose a suburb in the sidebar to try a scenario.")
