# WA-Housing-Model-2021-dashboard

## Project Overview
A Streamlit dashboard for exploring median weekly rent across Western Australian suburbs and testing what suburbs with a similar profile tend to rent for.

This is the third part of a three-repository portfolio project:
1. **`WA-Housing-Model-2021-analysis`:** data preparation, analysis and model training.
2. **`WA-Housing-Model-2021-service`:** a Flask API, run with Gunicorn in Docker, that serves the trained model.
3. **`WA-Housing-Model-2021-dashboard` (this repo):** a Streamlit dashboard for exploring rents and testing scenarios.

**How the repos fit together:**
* **Live dashboard:** the version on Streamlit Cloud uses its own copy of the model, so it needs nothing else installed.
* **Run locally with the service:** run the service in Docker and point the dashboard at it, and the dashboard gets its predictions from the API. This shows the full setup working end to end.

*The data comes from the 2021 ABS Census and describes rents at that time, not current market conditions.*

## Live Demo
**[View the live dashboard](https://wa-housing-model-2021-dashboard-hnn3poaha5r7uhhgucuzjs.streamlit.app/)** on Streamlit Community Cloud.

## App Structure
* **Sidebar:** choose a suburb (or show all of WA) and see where predictions come from.
* **Map:** the 611 modelled suburbs coloured by median weekly rent, with hover details (rent, household income and rent-to-income). Choosing a suburb zooms to it.
* **Suburb profile:** the suburb's median rent, household income, rent-to-income and renting households, and where its rent sits among all 611 suburbs.
* **Scenario:** change five of the suburb's features (household income, flats, semi-detached dwellings, social housing and public transport use) and compare the predicted rent with the suburb as it is. The other 11 features stay at the suburb's values, and the sliders stay within the range the model was trained on.

## Tech Stack
* **App:** [Streamlit](https://streamlit.io)
* **Map:** [Pydeck](https://deckgl.readthedocs.io) (deck.gl) with a CARTO basemap
* **Charts:** [Plotly](https://plotly.com/python/)
* **Model:** [scikit-learn](https://scikit-learn.org) Random Forest, loaded with [joblib](https://joblib.readthedocs.io)
* **Map data preparation:** [GeoPandas](https://geopandas.org)
* **Testing:** [pytest](https://pytest.org)

## Data and Model
* **Map data:** `data/suburbs_2021.geojson` holds the 611 suburbs with at least 20 renting households, their boundaries (simplified to about 100 m) and the 16 model features. `scripts/prepare_data.py` builds it from the analysis repo's `wa_rent_suburbs_2021.gpkg`.
* **Model:** the Random Forest from the analysis repo's Release [`model-v2`](https://github.com/GaryUWA/WA-Housing-Model-2021-analysis/releases/tag/model-v2). It isn't stored in this repo: `src/download_model.py` downloads it into `models/` the first time the app starts.
* **Accuracy:** under spatial cross-validation the model's predictions are off by about \$35/week on average (R² 0.77). Results show what suburbs with a given profile tend to rent for, not a forecast.

**Where predictions come from:**
* **`API_URL` not set:** the dashboard uses its own copy of the model. The live dashboard works this way.
* **`API_URL` set:** the dashboard sends each prediction to the service at that address. If the service can't be reached, it shows an error rather than switching to its own model.

The sidebar always shows which one is in use.

## Getting Started (Reproducibility)
Requires Python 3.12 (3.11+ supported).

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/GaryUWA/WA-Housing-Model-2021-dashboard.git
    cd WA-Housing-Model-2021-dashboard
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv .venv
    source .venv/scripts/activate # Windows
    # source .venv/bin/activate # macOS/Linux
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Option 1: Dashboard on its own
```bash
streamlit run src/main.py
```
The app downloads the model on first start and uses it for predictions.

### Option 2: Dashboard with the service
1.  **Start the service** in Docker, following the [service README](https://github.com/GaryUWA/WA-Housing-Model-2021-service#getting-started-reproducibility). Check that `http://localhost:5000/health` responds.

2.  **Run the dashboard with `API_URL` set** (Git Bash, macOS or Linux):
    ```bash
    API_URL=http://localhost:5000 streamlit run src/main.py
    ```
    In PowerShell, run `$env:API_URL = "http://localhost:5000"` first, then `streamlit run src/main.py`.

### Running the tests
With the virtual environment active and the model downloaded (start the app once, or run `python src/download_model.py`):
```bash
python -m pytest
```

### Rebuilding the map data
Only needed if the analysis repo's model dataset changes. Run notebook 01 in the analysis repo, then:
```bash
python scripts/prepare_data.py "<path to>/WA-Housing-Model-2021-analysis/data/processed/wa_rent_suburbs_2021.gpkg"
```

## Limitations
* **Suburb-level medians:** results describe suburbs, not individual properties or households.
* **2021 snapshot:** rents and suburb profiles have changed since the Census.
* **Associations, not causes:** the scenario shows what similar suburbs tend to rent for, not what would happen if a suburb changed.
* **Non-market rents:** suburbs with rents under \$150/week are mostly remote communities with social housing and mining towns with employer-subsidised housing.
* **Rent-to-income is a guide only:** median rent covers renting households, while median income covers all households.

## Version History
* **v2 (2026):** rebuilt around the suburb rent model, with a rent map, suburb profiles, a scenario simulator, an explicit choice between the service and the dashboard's own model, and tests.
* **v1 (2026):** housing stress index dashboard, preserved under the tag [`v1-stress-index`](https://github.com/GaryUWA/WA-Housing-Model-2021-dashboard/tree/v1-stress-index).

## Disclaimer
This project is for **educational and portfolio purposes only**. It uses official data from the [Australian Bureau of Statistics (ABS)](https://www.abs.gov.au/), but the predictions are independent and should not be used for real-estate investment, financial advice or policy decisions.

## Attribution & Licence
* **Code:** licensed under the [MIT License](./LICENSE).
* **Data:** Census data and boundaries © Australian Bureau of Statistics, used under the [Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
* **Basemap:** © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors © [CARTO](https://carto.com/attributions).

## Author
* **Zain Zabidi** - Data Science Graduate (UWA)
