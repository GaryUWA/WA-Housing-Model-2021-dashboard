import sys
from pathlib import Path

import geopandas as gpd

# Columns the dashboard uses: IDs, target, context and the 16 model features
COLUMNS = [
    "SAL_CODE_2021", "suburb_name", "median_rent", "renting_households",
    "hh_income", "pct_flat", "pct_semi", "pct_unoccupied", "avg_bedrooms",
    "pct_rented", "pct_social_rent", "vehicles_per_dwelling", "pct_degree",
    "unemployment_rate", "pct_moved_1yr", "pct_public_transport",
    "median_age", "avg_household_size", "dist_cbd_km", "log_pop_density",
]
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "suburbs_2021.geojson"

# Simplification tolerance in metres (the GeoPackage is in EPSG:7845)
TOLERANCE_M = 100


def prepare_data(gpkg_path):
    """Build the dashboard's suburb GeoJSON from the analysis repo's GeoPackage."""
    gdf = gpd.read_file(gpkg_path)[COLUMNS + ["geometry"]]

    # Suburb centres for zooming the map, taken before simplifying
    centres = gdf.geometry.centroid.to_crs(epsg=4326)
    gdf["lat"] = centres.y.round(5)
    gdf["lon"] = centres.x.round(5)

    # Simplify boundaries to keep the file small, then convert to latitude/longitude for Pydeck
    gdf["geometry"] = gdf.geometry.simplify(TOLERANCE_M, preserve_topology=True)
    gdf = gdf.to_crs(epsg=4326)

    gdf.to_file(OUTPUT_PATH, driver="GeoJSON", COORDINATE_PRECISION=5)
    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    print(f"Saved {len(gdf)} suburbs to {OUTPUT_PATH.name} ({size_mb:.1f} MB)")


# Usage: python scripts/prepare_data.py <path to wa_rent_suburbs_2021.gpkg>
if __name__ == "__main__":
    prepare_data(sys.argv[1])
