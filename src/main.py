import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import requests
import streamlit as st

from download_model import download_model
from predict import API_URL, load_model, predict_local, predict_service, prepare_input

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "suburbs_2021.geojson"
ALL_WA = "Show all WA"

# Map colours for median rent: upper limit of each band ($/week), colour and legend label
RENT_BANDS = [
    (250, "#84b9f3", "Under $250"),
    (300, "#519ced", "$250–$299"),
    (350, "#2370cd", "$300–$349"),
    (400, "#1757ac", "$350–$399"),
    (float("inf"), "#0e3d7e", "$400 and over"),
]

# Scenario sliders: feature name and label (the other 11 features stay at the suburb's values)
SLIDERS = {
    "hh_income": "Median weekly household income ($)",
    "pct_flat": "Flats and apartments (% of dwellings)",
    "pct_semi": "Semi-detached and townhouses (% of dwellings)",
    "pct_social_rent": "Social housing (% of rentals)",
    "pct_public_transport": "Commuters using public transport (%)",
}

st.set_page_config(page_title="WA Housing Model 2021", layout="wide")


def rent_colour(rent):
    """Return the map colour for a median rent as [red, green, blue]."""
    hex_colour = next(colour for upper, colour, _ in RENT_BANDS if rent < upper)
    return [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]


@st.cache_data
def load_data():
    """Load the suburb boundaries and a table of their values."""
    with open(DATA_PATH, encoding="utf-8") as f:
        geojson = json.load(f)

    # Add the map colour and formatted tooltip values to each suburb
    for feature in geojson["features"]:
        props = feature["properties"]
        props["fill_colour"] = rent_colour(props["median_rent"])
        props["rent_label"] = f"${props['median_rent']:,.0f}"
        props["income_label"] = f"${props['hh_income']:,.0f}"
        props["ratio_label"] = f"{props['median_rent'] / props['hh_income']:.0%}"

    suburbs = pd.DataFrame([feature["properties"] for feature in geojson["features"]])
    return geojson, suburbs


@st.cache_resource
def get_model():
    """Download the model if needed, then load it once for all users."""
    download_model()
    return load_model()


def format_input(name, value):
    """Format a slider value for display: dollars for income, percentages for shares."""
    return f"${value:,.0f}" if name == "hh_income" else f"{value:.1%}"


def predict_rent(features):
    """Predict median weekly rent with the service if API_URL is set, otherwise the local model."""
    if API_URL:
        return predict_service(features, model_info, API_URL)
    return predict_local(features, model, model_info)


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

with map_tab:
    # All suburbs, coloured by median rent
    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            geojson,
            filled=True,
            get_fill_color="properties.fill_colour",
            opacity=0.8,
            stroked=True,
            get_line_color=[255, 255, 255],
            line_width_min_pixels=0.5,
            pickable=True,
        )
    ]

    # Show all of WA, or zoom to the chosen suburb and outline it
    if suburb is None:
        view = pdk.ViewState(latitude=-25.0, longitude=122.0, zoom=3.9)
    else:
        view = pdk.ViewState(latitude=suburb["lat"], longitude=suburb["lon"], zoom=11)
        chosen = [
            feature for feature in geojson["features"]
            if feature["properties"]["suburb_name"] == suburb_name
        ]
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                {"type": "FeatureCollection", "features": chosen},
                filled=False,
                get_line_color=[20, 20, 20],
                line_width_min_pixels=3,
            )
        )

    tooltip = {
        "html": "<b>{suburb_name}</b><br/>Median rent: {rent_label}/week<br/>"
        "Household income: {income_label}/week<br/>Rent-to-income: {ratio_label}"
    }
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light", tooltip=tooltip))

    # Legend for the rent colours (dollar signs escaped so Markdown doesn't read them as maths)
    legend = "&nbsp;&nbsp; ".join(
        f'<span style="color:{colour}">■</span> {label}' for _, colour, label in RENT_BANDS
    )
    st.markdown(f"**Median weekly rent:** {legend}".replace("$", "\\$"), unsafe_allow_html=True)
    st.caption("Suburbs with fewer than 20 renting households aren't shown.")

with profile_tab:
    if suburb is None:
        st.info("Choose a suburb in the sidebar to see its profile.")
    else:
        st.subheader(suburb_name)
        rent_col, income_col, ratio_col, renters_col = st.columns(4)
        rent_col.metric("Median weekly rent", f"${suburb['median_rent']:,.0f}")
        income_col.metric("Median weekly household income", f"${suburb['hh_income']:,.0f}")
        ratio_col.metric("Rent-to-income", suburb["ratio_label"])
        renters_col.metric("Renting households", f"{suburb['renting_households']:,.0f}")

        # Where the suburb's rent sits among all 611 suburbs, in $25 bins
        fig = px.histogram(suburbs, x="median_rent", color_discrete_sequence=["#84b9f3"])
        fig.update_traces(
            xbins={"start": 0, "end": 825, "size": 25},
            hovertemplate="Median rent: $%{x}/week<br>Suburbs: %{y}<extra></extra>",
        )
        fig.add_vline(
            x=suburb["median_rent"], line_width=2, line_color="#0e3d7e",
            annotation_text=suburb_name, annotation_position="top right",
        )
        fig.update_layout(
            xaxis_title="Median weekly rent ($)", yaxis_title="Number of suburbs",
            bargap=0.05, height=350, margin={"t": 30, "b": 0, "l": 0, "r": 0},
        )
        st.plotly_chart(fig, width="stretch")

        # Compare with the other suburbs, counting from whichever end the suburb is closer to
        n_lower = (suburbs["median_rent"] < suburb["median_rent"]).sum()
        n_higher = (suburbs["median_rent"] > suburb["median_rent"]).sum()
        if n_lower >= n_higher:
            st.caption(f"{suburb_name}'s median rent is higher than in {n_lower} of the other 610 suburbs.")
        else:
            st.caption(f"{suburb_name}'s median rent is lower than in {n_higher} of the other 610 suburbs.")

        # Very low rents are usually not market rents
        if suburb["median_rent"] < 150:
            st.caption(
                "Rents under \\$150 a week are mostly social housing or employer-subsidised "
                "housing (remote communities and company towns), so they may not reflect the market."
            )

with scenario_tab:
    if suburb is None:
        st.info("Choose a suburb in the sidebar to try a scenario.")
    else:
        st.subheader(f"Scenario for {suburb_name}")
        st.write(
            "Change five of the suburb's features to see what suburbs like it tend to rent for. "
            "The other 11 features stay at the suburb's values."
        )

        # Sliders start at the suburb's values and stay within the range the model was trained on
        ranges = model_info["feature_ranges"]
        start = prepare_input(suburb, model_info)
        scenario = dict(start)
        with st.form("scenario"):
            for name, label in SLIDERS.items():
                low, high = ranges[name]["min"], ranges[name]["max"]
                if name == "hh_income":
                    # Widen the ends to whole $10s so dragging gives round amounts; inputs are clipped later
                    low_10 = int(low) - int(low) % 10
                    high_10 = int(high) - int(high) % 10 + 10
                    scenario[name] = st.slider(label, low_10, high_10, round(start[name]), step=10)
                else:
                    # Shares are stored as 0-1 but shown as percentages
                    percent = st.slider(
                        label, low * 100, high * 100, start[name] * 100, step=0.5, format="%.1f%%"
                    )
                    scenario[name] = percent / 100
            submitted = st.form_submit_button("Predict rent", type="primary")

        if submitted:
            try:
                current_rent = predict_rent(start)
                scenario_rent = predict_rent(scenario)
            except requests.RequestException:
                st.error(f"Couldn't get a prediction from the service at {API_URL}. Check that it's running.")
            else:
                change = scenario_rent - current_rent
                actual_col, current_col, scenario_col = st.columns(3)
                actual_col.metric("Actual median rent", f"${suburb['median_rent']:,.0f}")
                current_col.metric("Predicted rent, suburb as it is", f"${current_rent:,}")
                scenario_col.metric(
                    "Predicted rent, scenario", f"${scenario_rent:,}",
                    delta=f"{'+' if change >= 0 else '-'}${abs(change):,}/week", delta_color="off",
                )
                st.caption(
                    "Predictions show what suburbs with this profile tend to rent for, not a forecast. "
                    f"The model's typical error is about \\${model_info['cv_mae']:.0f}/week."
                )

                # Side-by-side comparison of the inputs, predicted rent and rent-to-income
                rows = {
                    label: [format_input(name, start[name]), format_input(name, scenario[name])]
                    for name, label in SLIDERS.items()
                }
                rows["Predicted weekly rent"] = [f"${current_rent:,}", f"${scenario_rent:,}"]
                rows["Rent-to-income"] = [
                    f"{current_rent / start['hh_income']:.0%}",
                    f"{scenario_rent / scenario['hh_income']:.0%}",
                ]
                st.table(pd.DataFrame.from_dict(rows, orient="index", columns=["Suburb as it is", "Scenario"]))
                st.caption(
                    "Rent-to-income is predicted rent divided by median household income. "
                    "Spending more than 30% of income on rent is a common sign of rental stress."
                )
