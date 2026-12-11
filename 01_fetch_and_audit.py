"""
CIS 635 Final Project — Checkpoint 1: Data Acquisition & Pre-Modeling Audit
Grand Rapids & Kent County, Michigan — Geospatial Educational Attainment Mining

100% Free, ZERO-API-KEY Public Data Sources:
  1. U.S. Census Bureau 2023 ACS 5-Year Table-Based Summary Files (www2.census.gov, pipe-delimited .dat)
  2. U.S. Census Bureau TIGER/Line 2023 Shapefiles (Michigan tracts & Grand Rapids city boundary)
  3. Urban Institute Education Data Portal / NCES Common Core of Data (CCD) Public K-12 Schools
"""

import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
STATE_FIPS = "26"        # Michigan
COUNTY_FIPS = "081"      # Kent County
GR_PLACE_FIPS = "34000"  # City of Grand Rapids
TRACT_PREFIX = f"1400000US{STATE_FIPS}{COUNTY_FIPS}"  # Kent County census tracts in ACS Summary File
ACS_YEAR = 2023
CRS_PROJECTED = "EPSG:26916"  # NAD83 / UTM Zone 16N (meters, accurate for West Michigan)
HEADERS = {"User-Agent": "CIS635-GVSU-Project/1.0"}

ACS_SF_BASE = f"https://www2.census.gov/programs-surveys/acs/summary_file/{ACS_YEAR}/table-based-SF/data/5YRData"

OUT_DATA_DIR = Path("data/processed")
OUT_META_DIR = Path("outputs")
OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_META_DIR.mkdir(parents=True, exist_ok=True)

# Tables and exact columns needed from the key-free ACS 5-Year Summary File
ACS_TABLE_COLS = {
    "b01003": ["B01003_E001"],
    "b15003": [
        "B15003_E001", "B15003_M001",
        "B15003_E017", "B15003_E018", "B15003_E019", "B15003_E020",
        "B15003_E021", "B15003_E022", "B15003_M022",
        "B15003_E023", "B15003_E024", "B15003_E025",
    ],
    "b19013": ["B19013_E001", "B19013_M001"],
    "b17001": ["B17001_E001", "B17001_E002"],
    "b28002": ["B28002_E001", "B28002_E004"],
    "b28001": ["B28001_E001", "B28001_E011"],
    "b25003": ["B25003_E001", "B25003_E003"],
    "b25077": ["B25077_E001"],
    "b08201": ["B08201_E001", "B08201_E002"],
    "b23025": ["B23025_E003", "B23025_E005"],
}


def fetch_acs_sf_table(table: str, cols: list[str]) -> pd.DataFrame:
    """Stream a key-free ACS 5-Year table-based Summary File (.dat) and keep only Kent County tracts."""
    url = f"{ACS_SF_BASE}/acsdt5y{ACS_YEAR}-{table}.dat"
    resp = requests.get(url, headers=HEADERS, stream=True, timeout=180)
    resp.raise_for_status()

    lines = []
    header = None
    for raw_line in resp.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        if header is None:
            header = raw_line
            lines.append(header)
        elif raw_line.startswith(TRACT_PREFIX + "|"):
            lines.append(raw_line)

    if len(lines) <= 1:
        raise RuntimeError(f"No Kent County tract rows found in {url}")

    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype={"GEO_ID": str})
    keep = ["GEO_ID"] + [c for c in cols if c in df.columns]
    df = df[keep].copy()
    df["GEOID"] = df["GEO_ID"].str.slice(-11)

    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        # Convert Census missing/suppressed negative sentinels (e.g., -666666666) to NaN
        df.loc[df[c] < 0, c] = np.nan

    return df.drop(columns=["GEO_ID"])


def fetch_all_acs_kent_county() -> pd.DataFrame:
    """Download and merge all required 2023 ACS 5-Year tables for Kent County, MI (no API key)."""
    merged = None
    for table, cols in ACS_TABLE_COLS.items():
        print(f"  -> Streaming key-free ACS table {table.upper()}...")
        tdf = fetch_acs_sf_table(table, cols)
        merged = tdf if merged is None else merged.merge(tdf, on="GEOID", how="outer")

    df = merged.copy()
    pop25 = df["B15003_E001"].replace(0, np.nan)
    bach_plus = df[["B15003_E022", "B15003_E023", "B15003_E024", "B15003_E025"]].sum(axis=1)
    hs_plus = df[
        [
            "B15003_E017", "B15003_E018", "B15003_E019", "B15003_E020",
            "B15003_E021", "B15003_E022", "B15003_E023", "B15003_E024", "B15003_E025",
        ]
    ].sum(axis=1)

    df["total_pop"] = df["B01003_E001"]
    df["pop_25plus"] = df["B15003_E001"]
    df["pct_bachelors_plus"] = (bach_plus / pop25) * 100.0
    df["pct_hs_plus"] = (hs_plus / pop25) * 100.0

    # Non-education predictors (leakage-free for RQ2/RQ3)
    df["median_hh_income"] = df["B19013_E001"]
    df["poverty_rate"] = (df["B17001_E002"] / df["B17001_E001"].replace(0, np.nan)) * 100.0
    df["broadband_rate"] = (df["B28002_E004"] / df["B28002_E001"].replace(0, np.nan)) * 100.0
    df["no_computer_rate"] = (df["B28001_E011"] / df["B28001_E001"].replace(0, np.nan)) * 100.0
    df["renter_rate"] = (df["B25003_E003"] / df["B25003_E001"].replace(0, np.nan)) * 100.0
    df["median_home_value"] = df["B25077_E001"]
    df["zero_vehicle_rate"] = (df["B08201_E002"] / df["B08201_E001"].replace(0, np.nan)) * 100.0
    df["unemployment_rate"] = (df["B23025_E005"] / df["B23025_E003"].replace(0, np.nan)) * 100.0

    # Folch et al. (2016) reliability check: CV = (MOE / 1.645) / Estimate * 100
    df["cv_median_income"] = ((df["B19013_M001"] / 1.645) / df["B19013_E001"].replace(0, np.nan)) * 100.0
    df["cv_bachelors_est"] = ((df["B15003_M022"] / 1.645) / df["B15003_E022"].replace(0, np.nan)) * 100.0

    keep_cols = [
        "GEOID", "total_pop", "pop_25plus",
        "pct_bachelors_plus", "pct_hs_plus",
        "median_hh_income", "poverty_rate", "broadband_rate", "no_computer_rate",
        "renter_rate", "median_home_value", "zero_vehicle_rate", "unemployment_rate",
        "cv_median_income", "cv_bachelors_est",
    ]
    return df[keep_cols].copy()


def fetch_tiger_geometries(year: int = ACS_YEAR) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download TIGER/Line Michigan census tracts (Kent County) and Grand Rapids city boundary."""
    tracts_url = f"https://www2.census.gov/geo/tiger/TIGER{year}/TRACT/tl_{year}_{STATE_FIPS}_tract.zip"
    places_url = f"https://www2.census.gov/geo/tiger/TIGER{year}/PLACE/tl_{year}_{STATE_FIPS}_place.zip"

    mi_tracts = gpd.read_file(tracts_url)
    kent_tracts = mi_tracts[mi_tracts["COUNTYFP"] == COUNTY_FIPS][["GEOID", "NAMELSAD", "ALAND", "AWATER", "geometry"]].copy()

    mi_places = gpd.read_file(places_url)
    gr_boundary = mi_places[mi_places["PLACEFP"] == GR_PLACE_FIPS][["GEOID", "NAME", "geometry"]].copy()

    return kent_tracts, gr_boundary


def fetch_nces_ccd_schools() -> tuple[gpd.GeoDataFrame | None, int | None]:
    """Fetch public K-12 schools in Kent County, MI from Urban Institute Education Data Portal (NCES CCD)."""
    for yr in (2022, 2021, 2020):
        url = f"https://educationdata.urban.org/api/v1/schools/ccd/directory/{yr}/?fips=26&county_code=26081"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=45)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            results = payload.get("results", [])
            while payload.get("next"):
                nxt = requests.get(payload["next"], headers=HEADERS, timeout=45).json()
                results.extend(nxt.get("results", []))
                payload = nxt
            if not results:
                continue
            sdf = pd.DataFrame(results)
            if "school_status" in sdf.columns:
                sdf = sdf[sdf["school_status"].isin([1, 3, 4, 8])]
            sdf = sdf.dropna(subset=["latitude", "longitude"])
            sdf = sdf[(sdf["latitude"] > 42.0) & (sdf["latitude"] < 44.0) & (sdf["longitude"] < -85.0)]
            if len(sdf) > 0:
                sgdf = gpd.GeoDataFrame(
                    sdf,
                    geometry=gpd.points_from_xy(sdf["longitude"], sdf["latitude"]),
                    crs="EPSG:4326",
                )
                return sgdf, yr
        except Exception as exc:
            print(f"[Info] CCD year {yr} fetch skipped: {exc}")
    return None, None


def run_fetch_and_audit() -> dict:
    print("1/4 Streaming key-free 2023 ACS 5-Year Summary Files for Kent County, MI...")
    acs_df = fetch_all_acs_kent_county()

    print("2/4 Fetching TIGER/Line 2023 Census Tracts & Grand Rapids boundary...")
    kent_tracts, gr_boundary = fetch_tiger_geometries(ACS_YEAR)

    kent_proj = kent_tracts.to_crs(CRS_PROJECTED)
    gr_proj = gr_boundary.to_crs(CRS_PROJECTED)
    gr_union = gr_proj.geometry.union_all() if hasattr(gr_proj.geometry, "union_all") else gr_proj.geometry.unary_union

    kent_proj["tract_area_sqkm"] = kent_proj.geometry.area / 1e6
    overlap_area = kent_proj.geometry.intersection(gr_union).area
    kent_proj["gr_overlap_pct"] = (overlap_area / kent_proj.geometry.area.replace(0, np.nan)) * 100.0
    kent_proj["is_grand_rapids"] = kent_proj["gr_overlap_pct"] >= 50.0

    gdf = kent_proj.merge(acs_df, on="GEOID", how="left")
    gdf["pop_density_sqkm"] = gdf["total_pop"] / gdf["tract_area_sqkm"].replace(0, np.nan)

    print("3/4 Fetching NCES CCD public K-12 schools for Kent County, MI...")
    schools_gdf, ccd_year = fetch_nces_ccd_schools()
    schools_matched = 0
    if schools_gdf is not None and len(schools_gdf) > 0:
        schools_proj = schools_gdf.to_crs(CRS_PROJECTED)
        schools_matched = len(schools_proj)
        centroids = gdf.geometry.centroid
        title1_col = "title_i_eligible" if "title_i_eligible" in schools_proj.columns else None
        t1_schools = schools_proj[schools_proj[title1_col] == 1] if title1_col else gpd.GeoDataFrame()

        schools_2km, dist_nearest, dist_nearest_t1, t1_share_3km = [], [], [], []
        for pt in centroids:
            dists_m = schools_proj.geometry.distance(pt)
            schools_2km.append(int((dists_m <= 2000).sum()))
            dist_nearest.append(float(dists_m.min() / 1000.0))
            if len(t1_schools) > 0:
                dist_nearest_t1.append(float(t1_schools.geometry.distance(pt).min() / 1000.0))
                within_3km = schools_proj[dists_m <= 3000]
                t1_share_3km.append(float((within_3km[title1_col] == 1).mean() * 100.0) if len(within_3km) > 0 else np.nan)
            else:
                dist_nearest_t1.append(np.nan)
                t1_share_3km.append(np.nan)

        gdf["schools_within_2km"] = schools_2km
        gdf["dist_nearest_school_km"] = dist_nearest
        gdf["dist_nearest_title1_km"] = dist_nearest_t1
        gdf["title1_share_within_3km"] = t1_share_3km

    print("4/4 Running Checkpoint 1 Pre-Modeling Data Audit...")
    gdf.to_crs("EPSG:4326").to_file(OUT_DATA_DIR / "kent_county_tracts_audit.geojson", driver="GeoJSON")
    gdf.drop(columns=["geometry"]).to_csv(OUT_DATA_DIR / "kent_county_tracts_audit.csv", index=False)

    missing_counts = gdf.drop(columns=["geometry"]).isna().sum()
    missing_nonzero = {k: int(v) for k, v in missing_counts.items() if v > 0}

    def summarize_series(s: pd.Series) -> dict:
        clean = s.dropna()
        if len(clean) == 0:
            return {}
        return {
            "n": int(len(clean)),
            "mean": round(float(clean.mean()), 2),
            "std": round(float(clean.std()), 2),
            "min": round(float(clean.min()), 2),
            "q25": round(float(clean.quantile(0.25)), 2),
            "median": round(float(clean.median()), 2),
            "q75": round(float(clean.quantile(0.75)), 2),
            "max": round(float(clean.max()), 2),
        }

    gr_sub = gdf[gdf["is_grand_rapids"]]
    suburb_sub = gdf[~gdf["is_grand_rapids"]]

    audit_summary = {
        "sources": {
            "acs_vintage": f"{ACS_YEAR} ACS 5-Year Table-Based Summary File (Kent County, MI: FIPS 26081, key-free)",
            "tiger_vintage": f"TIGER/Line {ACS_YEAR} Michigan Tracts & Places (Grand Rapids PLACEFP 34000)",
            "nces_ccd_year": ccd_year,
            "nces_schools_matched": int(schools_matched),
        },
        "row_and_geometry_counts": {
            "total_kent_county_tracts": int(len(gdf)),
            "grand_rapids_city_tracts": int(gdf["is_grand_rapids"].sum()),
            "suburban_kent_county_tracts": int((~gdf["is_grand_rapids"]).sum()),
            "duplicate_geoids": int(gdf["GEOID"].duplicated().sum()),
            "zero_or_low_pop25_tracts_lt100": int((gdf["pop_25plus"].fillna(0) < 100).sum()),
        },
        "missingness_nonzero_columns": missing_nonzero,
        "target_distribution_pct_bachelors_plus": {
            "all_kent_county": summarize_series(gdf["pct_bachelors_plus"]),
            "grand_rapids_city": summarize_series(gr_sub["pct_bachelors_plus"]),
            "suburban_kent_county": summarize_series(suburb_sub["pct_bachelors_plus"]),
        },
        "secondary_target_pct_hs_plus": {
            "all_kent_county": summarize_series(gdf["pct_hs_plus"]),
            "grand_rapids_city": summarize_series(gr_sub["pct_hs_plus"]),
            "suburban_kent_county": summarize_series(suburb_sub["pct_hs_plus"]),
        },
        "folch_2016_reliability_check": {
            "median_cv_income_pct": round(float(gdf["cv_median_income"].median()), 2),
            "tracts_high_cv_income_gt30pct": int((gdf["cv_median_income"] > 30).sum()),
            "median_cv_bachelors_pct": round(float(gdf["cv_bachelors_est"].median()), 2),
            "tracts_high_cv_bachelors_gt30pct": int((gdf["cv_bachelors_est"] > 30).sum()),
        },
        "governance_and_leakage_check": {
            "pii_present": False,
            "data_level": "Public aggregate census tracts & public K-12 school directory",
            "leakage_guardrail": "pct_bachelors_plus & pct_hs_plus excluded from RQ2/RQ3 feature matrices",
        },
    }

    with open(OUT_META_DIR / "checkpoint1_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print("\n=== CHECKPOINT 1 DATA AUDIT SUMMARY ===")
    print(json.dumps(audit_summary, indent=2))
    return audit_summary


if __name__ == "__main__":
    run_fetch_and_audit()