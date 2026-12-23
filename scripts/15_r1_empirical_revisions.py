#!/usr/bin/env python3
"""
scripts/15_r1_empirical_revisions.py
=================================================
Round 1 (R1) Empirical Re-Estimation & Accounting Reconciliation Pipeline
for Frontiers in Sustainable Food Systems (Manuscript ID: 2063935).

Uses 100% local verified datasets (zero network calls). Writes all R1 tables
into tables/ using repository-relative paths and optional FAO_DATA_DIR / US_CPI_U_CSV overrides.

Modules executed:
- R1-A: Nominal vs. Real (Constant 2024 USD) Macro Trade Evolution & Global Import Shares
- R1-B: Live-Weight-Reconciled Human-Food Apparent Supply Accounting (32 Nations, 1990-2024),
        Non-Food Reduction Deduction, Table S9 vs. Table 5 Reconciliation,
        Sample Sensitivity (N=32, 29, 25, 24 ex-NOR, 23 ex-NOR/ex-EST),
        Variance Decomposition & Panel Shock-Offsetting Regressions
- R1-C: Exporter-Year & Importer-Year FE PPML Gravity, Country-Pair-Clustered SEs,
        Balanced Zero-Flow Grid PPML (2015-2024), Unit-Value vs. Quantity Decomposition (H1),
        and Chronological Holdout ML Processing-Ladder Ablation + Deduplicated TreeSHAP
- R1-D: RASFF Notification Matching Audit, Intra-EU-27 vs. EFTA vs. UK Pre/Post-Brexit
        Regime Sensitivity & Importer FE Controls
- R1-E: Wild-vs-Farmed Empirical FAO Species-Production Ratio Attribution,
        ARTIS Comparison, and Embodied Forage-Fish Feed (FIFO) Bounds
"""

from __future__ import annotations

import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import sparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

warnings.filterwarnings("ignore")
np.random.seed(42)

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "derived"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CONFIG_DIR = PROJECT_ROOT / "config"
_FAO_ENV = os.environ.get("FAO_DATA_DIR")
_FAO_LOCAL = RAW_DIR / "fao"
_FAO_WORKSPACE = PROJECT_ROOT.parent / "_Databases" / "FAO" / "raw_datasets" / "research_ready"
FAO_RR_DIR = Path(_FAO_ENV) if _FAO_ENV else (_FAO_LOCAL if _FAO_LOCAL.exists() else _FAO_WORKSPACE)
CPI_CSV = Path(os.environ.get("US_CPI_U_CSV", str(CONFIG_DIR / "us_cpi_u_annual.csv")))
OUT_DIR = PROJECT_ROOT / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Canonical Geographic & Taxonomy Definitions
# -----------------------------------------------------------------------------
EU27_ISO = {
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA",
    "DEU", "GRC", "HUN", "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD",
    "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE",
}
EFTA_ISO = {"NOR", "ISL", "CHE"}
REEXPORT_HUBS = {"NLD", "BEL", "DNK"}
MICROSTATES = {"CYP", "MLT", "ISL", "LUX"}

CEE_ISO = {"POL", "CZE", "SVK", "HUN", "ROU", "BGR", "LTU", "LVA", "EST", "HRV", "SVN"}
WEST_ISO = {"DEU", "FRA", "NLD", "BEL", "AUT", "LUX", "CHE", "GBR", "IRL"}
SOUTH_ISO = {"ESP", "ITA", "PRT", "GRC", "CYP", "MLT", "TUR"}
NORTH_ISO = {"NOR", "SWE", "FIN", "DNK", "ISL"}

CAPITAL_COORDS = {
    "AUT": (48.2082, 16.3738), "BEL": (50.8503, 4.3517), "BGR": (42.6977, 23.3219),
    "CHE": (46.9480, 7.4474),  "CYP": (35.1856, 33.3823), "CZE": (50.0755, 14.4378),
    "DEU": (52.5200, 13.4050), "DNK": (55.6761, 12.5683), "ESP": (40.4168, -3.7038),
    "EST": (59.4370, 24.7536), "FIN": (60.1699, 24.9384), "FRA": (48.8566, 2.3522),
    "GBR": (51.5074, -0.1278), "GRC": (37.9838, 23.7275), "HRV": (45.8150, 15.9819),
    "HUN": (47.4979, 19.0402), "IRL": (53.3498, -6.2603), "ISL": (64.1466, -21.9426),
    "ITA": (41.9028, 12.4964), "LTU": (54.6872, 25.2797), "LUX": (49.8153, 6.1296),
    "LVA": (56.9496, 24.1052), "MLT": (35.8989, 14.5146), "NLD": (52.3676, 4.9041),
    "NOR": (59.9139, 10.7522), "POL": (52.2297, 21.0122), "PRT": (38.7223, -9.1393),
    "ROU": (44.4268, 26.1025), "SVK": (48.1486, 17.1077), "SVN": (46.0569, 14.5058),
    "SWE": (59.3293, 18.0686), "TUR": (39.9334, 32.8597),
}

CONTIGUITY_PAIRS = {
    ("AUT", "DEU"), ("AUT", "ITA"), ("AUT", "CHE"), ("AUT", "CZE"), ("AUT", "SVK"), ("AUT", "SVN"), ("AUT", "HUN"),
    ("BEL", "FRA"), ("BEL", "DEU"), ("BEL", "LUX"), ("BEL", "NLD"), ("BEL", "GBR"),
    ("BGR", "GRC"), ("BGR", "ROU"), ("BGR", "TUR"),
    ("CHE", "FRA"), ("CHE", "DEU"), ("CHE", "ITA"),
    ("CZE", "DEU"), ("CZE", "POL"), ("CZE", "SVK"),
    ("DEU", "DNK"), ("DEU", "FRA"), ("DEU", "LUX"), ("DEU", "NLD"), ("DEU", "POL"), ("DEU", "SWE"),
    ("DNK", "DEU"), ("DNK", "SWE"), ("DNK", "NOR"),
    ("ESP", "FRA"), ("ESP", "PRT"),
    ("EST", "LVA"), ("EST", "FIN"),
    ("FIN", "SWE"), ("FIN", "NOR"),
    ("FRA", "ITA"), ("FRA", "ESP"), ("FRA", "GBR"), ("FRA", "DEU"), ("FRA", "LUX"),
    ("GBR", "IRL"), ("GBR", "FRA"), ("GBR", "BEL"), ("GBR", "NLD"), ("GBR", "NOR"),
    ("GRC", "TUR"), ("GRC", "ITA"),
    ("HRV", "SVN"), ("HRV", "HUN"), ("HRV", "ITA"),
    ("HUN", "ROU"), ("HUN", "SVK"), ("HUN", "SVN"),
    ("IRL", "GBR"), ("ISL", "NOR"), ("ISL", "GBR"),
    ("ITA", "SVN"), ("ITA", "GRC"), ("ITA", "MLT"),
    ("LTU", "LVA"), ("LTU", "POL"),
    ("NOR", "SWE"), ("NOR", "DNK"), ("NOR", "GBR"),
    ("POL", "SVK"), ("POL", "CZE"), ("POL", "DEU"), ("POL", "LTU"),
    ("ROU", "BGR"), ("SVK", "CZE"), ("SVK", "HUN"), ("SVK", "POL"),
    ("SVN", "ITA"), ("SVN", "HRV"), ("SVN", "AUT"), ("SVN", "HUN"),
    ("TUR", "GRC"), ("TUR", "BGR"),
}

PF_MAP = {
    "Live": 0,
    "Live / Fresh / Chilled Shellfish": 0,
    "Fresh / Chilled Whole Round": 0,
    "Frozen Whole Round": 1,
    "Other Form": 1,
    "Fresh / Chilled Fillet & Meat": 2,
    "Frozen Fillet & Meat": 3,
    "Smoked / Cured / Dried / Salted": 4,
    "Prepared / Preserved / Canned": 5,
    "Flours, Meals & Pellets Fit for Human Consumption": 5,
}

# Published historical annual BLS CPI-U (1982-84=100) for 1962-1994
HIST_CPI_1962_1994 = {
    1962: 30.2, 1963: 30.6, 1964: 31.0, 1965: 31.5, 1966: 32.4,
    1967: 33.4, 1968: 34.8, 1969: 36.7, 1970: 38.8, 1971: 40.5,
    1972: 41.8, 1973: 44.4, 1974: 49.3, 1975: 53.8, 1976: 56.9,
    1977: 60.6, 1978: 65.2, 1979: 72.6, 1980: 82.4, 1981: 90.9,
    1982: 96.5, 1983: 99.6, 1984: 103.9, 1985: 107.6, 1986: 109.6,
    1987: 113.6, 1988: 118.3, 1989: 124.0, 1990: 130.7, 1991: 136.2,
    1992: 140.3, 1993: 144.5, 1994: 148.2,
}

# Species-level conversion map for FAO food/non-food trade_aggregated commodities
def classify_fao_trade_commodity(name: str) -> tuple[bool, float]:
    """
    Returns (is_human_food, lwe_factor) for an FAO aquatic trade commodity name.
    Excludes non-food items: fishmeal/oil for feed, ornamental fish, corals, sponges,
    shells, pearls, glues, offals, waste, seaweed/plants (non-animal), agar/carrageenan.
    """
    s = str(name).lower()
    non_food_kw = [
        "ornamental", "fishmeal", "meal", "flours, meals and pellets",
        "body oil", "liver oil", "fish oil", "oil,", "oils,", "oils ",
        "solubles", "silage", "offal", "waste", "shells", "coral", "sponge",
        "pearl", "glue", "isinglass", "skins", "scales", "scrap", "bait",
        "unfit for human", "not fit for human", "feed", "fertilizer",
        "seaweed", "algae", "agar", "carrageen", "kelp", "wakame", "nori",
        "mammals", "whale", "seal", "bone", "ivory", "teeth", "turtle",
        "fat ", "fats", "grease", "wax", "extract", "powder for feed",
        "seed", "fry", "fingerling", "eggs, for hatching", "live, for aquaculture",
    ]
    if any(k in s for k in non_food_kw):
        # Exception: meals/flours explicitly fit for human consumption
        if "fit for human consumption" in s:
            return True, 4.50
        return False, 0.0
    if "live" in s:
        if any(k in s for k in ["mussel", "oyster", "clam", "scallop", "cockle", "abalone", "bivalve", "mollusc"]):
            return True, 1.05
        return True, 1.00
    if "fillet" in s:
        return (True, 2.70) if "frozen" in s else (True, 2.60)
    if any(k in s for k in ["dried", "smoked", "salted", "cured", "brine", "stockfish", "klipfish"]):
        return True, 2.50
    if any(k in s for k in ["prepared", "preserved", "canned", "airtight", "in oil", "in tomato", "paste", "sauce", "pat", "surimi", "minced", "kneaded"]):
        return True, 2.20
    if any(k in s for k in ["roes", "livers", "caviar"]):
        return True, 1.50
    if any(k in s for k in ["shrimp", "prawn", "lobster", "crab", "crustacean"]):
        if "frozen" in s or "peeled" in s or "meat" in s:
            return True, 1.40
        return True, 1.05
    if any(k in s for k in ["mussel", "oyster", "clam", "scallop", "cockle", "squid", "octopus", "cuttlefish", "cephalopod", "mollusc", "abalone", "snail"]):
        if "meat" in s:
            return True, 2.50
        if "frozen" in s:
            return True, 1.15
        return True, 1.05
    if "frozen" in s:
        return True, 1.10
    if any(k in s for k in ["fresh", "chilled"]):
        return True, 1.05
    return True, 1.15


def get_macro_region(iso: str) -> str:
    if iso in CEE_ISO:
        return "Central & Eastern Europe"
    if iso in WEST_ISO:
        return "Western Europe"
    if iso in SOUTH_ISO:
        return "Southern Europe"
    if iso in NORTH_ISO:
        return "Northern Europe"
    return "Other Europe"


def haversine_km(lat1, lon1, lat2, lon2):
    r1, o1, r2, o2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dlat = r2 - r1
    dlon = o2 - o1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r1) * np.cos(r2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


# -----------------------------------------------------------------------------
# MODULE R1-A: Nominal vs. Real (Constant 2024 USD) & Global Import Shares
# -----------------------------------------------------------------------------
def module_r1_a():
    print("\n" + "=" * 80)
    print("MODULE R1-A: NOMINAL VS REAL (CONSTANT 2024 USD) MACRO & GLOBAL IMPORT SHARES")
    print("=" * 80)

    df_cpi_file = pd.read_csv(CPI_CSV)
    cpi_map = dict(HIST_CPI_1962_1994)
    for _, row in df_cpi_file.iterrows():
        cpi_map[int(row["year"])] = float(row["cpi_u"])
    cpi_2024 = cpi_map[2024]

    df_macro = pd.read_csv(DATA_DIR / "eu_commodity_macro_panel_1962_2025.csv")
    df_macro = df_macro[df_macro["Year"] <= 2024].copy().sort_values("Year")
    df_macro["CPI_U"] = df_macro["Year"].map(cpi_map)
    df_macro["Deflator_to_2024"] = cpi_2024 / df_macro["CPI_U"]
    df_macro["Import_Real_2024_USD_B"] = df_macro["Import_USD_B"] * df_macro["Deflator_to_2024"]
    df_macro["Export_Real_2024_USD_B"] = df_macro["Export_USD_B"] * df_macro["Deflator_to_2024"]
    df_macro["Turnover_Real_2024_USD_B"] = df_macro["Total_Turnover_USD_B"] * df_macro["Deflator_to_2024"]
    df_macro["Net_Balance_Real_2024_USD_B"] = df_macro["Net_Balance_USD_B"] * df_macro["Deflator_to_2024"]
    df_macro["Import_UV_Nom"] = df_macro["Import_USD_B"] / df_macro["Import_Weight_MMT"]
    df_macro["Export_UV_Nom"] = df_macro["Export_USD_B"] / df_macro["Export_Weight_MMT"]
    df_macro["Import_UV_Real_2024"] = df_macro["Import_Real_2024_USD_B"] / df_macro["Import_Weight_MMT"]
    df_macro["Export_UV_Real_2024"] = df_macro["Export_Real_2024_USD_B"] / df_macro["Export_Weight_MMT"]

    # Decadal / period summary
    periods = [
        ("1962-1969", 1962, 1969),
        ("1970-1979", 1970, 1979),
        ("1980-1989", 1980, 1989),
        ("1990-1999", 1990, 1999),
        ("2000-2009", 2000, 2009),
        ("2010-2019", 2010, 2019),
        ("2020-2024", 2020, 2024),
        ("2000_Single", 2000, 2000),
        ("2024_Single", 2024, 2024),
    ]
    rows = []
    for label, y0, y1 in periods:
        sub = df_macro[(df_macro["Year"] >= y0) & (df_macro["Year"] <= y1)]
        rows.append({
            "Period": label,
            "Years_Count": len(sub),
            "Imports_Nom_B": round(sub["Import_USD_B"].mean(), 3),
            "Exports_Nom_B": round(sub["Export_USD_B"].mean(), 3),
            "Turnover_Nom_B": round(sub["Total_Turnover_USD_B"].mean(), 3),
            "Net_Bal_Nom_B": round(sub["Net_Balance_USD_B"].mean(), 3),
            "Imports_Real2024_B": round(sub["Import_Real_2024_USD_B"].mean(), 3),
            "Exports_Real2024_B": round(sub["Export_Real_2024_USD_B"].mean(), 3),
            "Turnover_Real2024_B": round(sub["Turnover_Real_2024_USD_B"].mean(), 3),
            "Net_Bal_Real2024_B": round(sub["Net_Balance_Real_2024_USD_B"].mean(), 3),
            "Import_MMT": round(sub["Import_Weight_MMT"].mean(), 3),
            "Export_MMT": round(sub["Export_Weight_MMT"].mean(), 3),
            "Turnover_MMT": round((sub["Import_Weight_MMT"] + sub["Export_Weight_MMT"]).mean(), 3),
            "Import_UV_Nom": round(sub["Import_UV_Nom"].mean(), 3),
            "Export_UV_Nom": round(sub["Export_UV_Nom"].mean(), 3),
            "Import_UV_Real2024": round(sub["Import_UV_Real_2024"].mean(), 3),
            "Export_UV_Real2024": round(sub["Export_UV_Real_2024"].mean(), 3),
            "CPI_U_Mean": round(sub["CPI_U"].mean(), 3),
        })
    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_DIR / "Table_R1_1_Macro_Nominal_vs_Real_1962_2024.csv", index=False)
    df_macro.to_csv(OUT_DIR / "Table_R1_1_Macro_Annual_Nominal_vs_Real_1962_2024.csv", index=False)

    r2000 = df_p[df_p["Period"] == "2000_Single"].iloc[0]
    r2024 = df_p[df_p["Period"] == "2024_Single"].iloc[0]
    d2000s = df_p[df_p["Period"] == "2000-2009"].iloc[0]
    d2020s = df_p[df_p["Period"] == "2020-2024"].iloc[0]
    print(f"  2000 -> 2024 single-year Turnover: Nominal {r2000['Turnover_Nom_B']:.2f}B -> {r2024['Turnover_Nom_B']:.2f}B ({r2024['Turnover_Nom_B']/r2000['Turnover_Nom_B']:.2f}x) | Real 2024 USD: {r2000['Turnover_Real2024_B']:.2f}B -> {r2024['Turnover_Real2024_B']:.2f}B ({r2024['Turnover_Real2024_B']/r2000['Turnover_Real2024_B']:.2f}x) | Volume: {r2000['Turnover_MMT']:.2f} -> {r2024['Turnover_MMT']:.2f} MMT ({r2024['Turnover_MMT']/r2000['Turnover_MMT']:.2f}x)")
    print(f"  2000-2009 -> 2020-2024 avg Turnover: Nominal {d2000s['Turnover_Nom_B']:.2f}B -> {d2020s['Turnover_Nom_B']:.2f}B ({d2020s['Turnover_Nom_B']/d2000s['Turnover_Nom_B']:.2f}x) | Real 2024 USD: {d2000s['Turnover_Real2024_B']:.2f}B -> {d2020s['Turnover_Real2024_B']:.2f}B ({d2020s['Turnover_Real2024_B']/d2000s['Turnover_Real2024_B']:.2f}x) | Volume: {d2000s['Turnover_MMT']:.2f} -> {d2020s['Turnover_MMT']:.2f} MMT ({d2020s['Turnover_MMT']/d2000s['Turnover_MMT']:.2f}x)")

    # Global import shares from FAO trade_aggregated.parquet
    focal_32 = EU27_ISO | EFTA_ISO | {"GBR", "TUR"}
    df_ta = pd.read_parquet(
        FAO_RR_DIR / "trade_aggregated.parquet",
        columns=["Reporter_ISO3", "Reporter_Name", "Trade_Flow", "Commodity_Name", "Year", "Quantity_Tonnes", "Value_1000_USD"],
    )
    df_ta = df_ta[(df_ta["Year"] >= 2015) & (df_ta["Year"] <= 2024) & (df_ta["Trade_Flow"] == "Imports")].copy()
    # Filter to human food vs total aquatic products
    uniq_comms = df_ta["Commodity_Name"].dropna().unique()
    food_map = {c: classify_fao_trade_commodity(c)[0] for c in uniq_comms}
    df_ta["Is_Food"] = df_ta["Commodity_Name"].map(food_map)

    share_rows = []
    for scope_name, sub_df in [("All Aquatic Products (incl. meal/oil)", df_ta), ("Human-Food Aquatic Products Only", df_ta[df_ta["Is_Food"]])]:
        for yr_lbl, yr_mask in [("2015-2024 Mean", sub_df["Year"] >= 2015), ("2024", sub_df["Year"] == 2024)]:
            s = sub_df[yr_mask]
            nyrs = s["Year"].nunique()
            w_val = s["Value_1000_USD"].sum() / 1e6 / nyrs  # $B
            w_vol = s["Quantity_Tonnes"].sum() / 1e6 / nyrs  # MMT
            for grp_name, grp_mask in [
                ("World Total", s["Reporter_ISO3"].notna()),
                ("Europe-32 (Gross incl. Intra)", s["Reporter_ISO3"].isin(focal_32)),
                ("EU-27 (Gross incl. Intra)", s["Reporter_ISO3"].isin(EU27_ISO)),
                ("United States (USA)", s["Reporter_ISO3"] == "USA"),
                ("China (CHN)", s["Reporter_ISO3"] == "CHN"),
                ("Japan (JPN)", s["Reporter_ISO3"] == "JPN"),
            ]:
                gv = s[grp_mask]["Value_1000_USD"].sum() / 1e6 / nyrs
                gq = s[grp_mask]["Quantity_Tonnes"].sum() / 1e6 / nyrs
                share_rows.append({
                    "Product_Scope": scope_name,
                    "Period": yr_lbl,
                    "Market_Entity": grp_name,
                    "Annual_Imports_USD_B": round(gv, 3),
                    "World_Value_Share_Pct": round(gv / w_val * 100.0, 2),
                    "Annual_Imports_MMT": round(gq, 3),
                    "World_Volume_Share_Pct": round(gq / w_vol * 100.0, 2),
                })

    # Add extra-EU net import dependency share from bilateral panel (2015-2024)
    df_share = pd.DataFrame(share_rows)
    df_share.to_csv(OUT_DIR / "Table_R1_1B_Global_Import_Shares_2015_2024.csv", index=False)
    print("\n  Global Import Shares (2024, Human-Food Aquatic Products Only):")
    print(df_share[(df_share["Product_Scope"] == "Human-Food Aquatic Products Only") & (df_share["Period"] == "2024")].to_string(index=False))


# -----------------------------------------------------------------------------
# MODULE R1-B: Live-Weight-Reconciled Human-Food Supply & Shock-Offsetting Test
# -----------------------------------------------------------------------------
def module_r1_b():
    print("\n" + "=" * 80)
    print("MODULE R1-B: RECONCILED HUMAN-FOOD LWE SUPPLY ACCOUNTING & SHOCK-OFFSETTING TESTS")
    print("=" * 80)
    focal_32 = EU27_ISO | EFTA_ISO | {"GBR", "TUR"}

    # 1. Load domestic production (live weight) and separate reduction species
    df_cap = pd.read_parquet(
        FAO_RR_DIR / "global_capture.parquet",
        columns=["Country_ISO3", "Species_Common", "ISSCAAP_Group", "Year", "Capture_Tonnes"],
    )
    df_cap = df_cap[(df_cap["Country_ISO3"].isin(focal_32)) & (df_cap["Year"] >= 1990) & (df_cap["Year"] <= 2024)].copy()
    cap_by_cy = df_cap.groupby(["Country_ISO3", "Year"])["Capture_Tonnes"].sum().reset_index()

    df_aqua = pd.read_parquet(
        FAO_RR_DIR / "global_aquaculture.parquet",
        columns=["Country_ISO3", "ISSCAAP_Group", "Year", "Quantity_Tonnes"],
    )
    df_aqua = df_aqua[(df_aqua["Country_ISO3"].isin(focal_32)) & (df_aqua["Year"] >= 1990) & (df_aqua["Year"] <= 2024)].copy()
    aqua_by_cy = df_aqua.groupby(["Country_ISO3", "Year"])["Quantity_Tonnes"].sum().reset_index().rename(columns={"Quantity_Tonnes": "Aquaculture_Tonnes"})

    # 2. Estimate domestic fishmeal reduction raw-fish input from FAO trade_processed (4.5x fishmeal weight)
    df_tp = pd.read_parquet(
        FAO_RR_DIR / "trade_processed.parquet",
        columns=["Country_ISO3", "Commodity_Name", "Year", "Quantity_Tonnes"],
    )
    df_tp = df_tp[(df_tp["Country_ISO3"].isin(focal_32)) & (df_tp["Year"] >= 1990) & (df_tp["Year"] <= 2024)].copy()
    # Identify fishmeal reduction products (avoid double counting fish oil produced alongside fishmeal!)
    is_fishmeal = df_tp["Commodity_Name"].str.lower().str.contains("fishmeal|flours, meals and pellets", na=False) & ~df_tp["Commodity_Name"].str.lower().str.contains("fit for human", na=False)
    meal_by_cy = df_tp[is_fishmeal].groupby(["Country_ISO3", "Year"])["Quantity_Tonnes"].sum().reset_index().rename(columns={"Quantity_Tonnes": "Fishmeal_Output_Tonnes"})
    meal_by_cy["Reduction_LWE_Tonnes"] = meal_by_cy["Fishmeal_Output_Tonnes"] * 4.50

    # Also compute European small-pelagic capture & reduction audit for Module R1-F
    pel_mask = df_cap["Species_Common"].str.lower().str.contains("herring|sardine|pilchard|sprat|anchovy|mackerel|capelin|sandeel|blue whiting|pout", na=False)
    pel_cap = df_cap[pel_mask].copy()
    pel_cap["Year_Grp"] = np.where(pel_cap["Year"] >= 2015, "2015-2024", "Other")
    pel_cap_1524 = pel_cap[pel_cap["Year"] >= 2015].groupby("Species_Common")["Capture_Tonnes"].sum().sort_values(ascending=False) / 10.0
    pel_cap_1524.head(25).reset_index().rename(columns={"Capture_Tonnes": "Mean_Annual_Capture_Tonnes_2015_2024"}).to_csv(
        OUT_DIR / "Table_R1_Pelagic_Capture_Breakdown_2015_2024.csv", index=False
    )

    # 3. Load FAO trade_aggregated (1990-2024) for all 32 nations, classify human-food vs non-food, convert to LWE
    df_ta = pd.read_parquet(
        FAO_RR_DIR / "trade_aggregated.parquet",
        columns=["Reporter_ISO3", "Trade_Flow", "Commodity_Name", "Year", "Quantity_Tonnes", "Value_1000_USD"],
    )
    df_ta = df_ta[(df_ta["Reporter_ISO3"].isin(focal_32)) & (df_ta["Year"] >= 1990) & (df_ta["Year"] <= 2024)].copy()
    uniq_c = df_ta["Commodity_Name"].dropna().unique()
    c_info = {c: classify_fao_trade_commodity(c) for c in uniq_c}
    df_ta["Is_Food"] = df_ta["Commodity_Name"].map(lambda x: c_info.get(x, (True, 1.15))[0])
    df_ta["LWE_Factor"] = df_ta["Commodity_Name"].map(lambda x: c_info.get(x, (True, 1.15))[1])
    df_ta["LWE_Tonnes"] = df_ta["Quantity_Tonnes"] * df_ta["LWE_Factor"]

    # Map Exports + Re-exports together
    df_ta["Flow_Grp"] = np.where(df_ta["Trade_Flow"] == "Imports", "Import", "Export")
    df_ta_food = df_ta[df_ta["Is_Food"]]
    food_piv = df_ta_food.pivot_table(
        index=["Reporter_ISO3", "Year"],
        columns="Flow_Grp",
        values=["Quantity_Tonnes", "LWE_Tonnes"],
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    food_piv.columns = [
        "Country_ISO3", "Year",
        "Food_Export_LWE_t", "Food_Import_LWE_t",
        "Food_Export_Prod_t", "Food_Import_Prod_t",
    ]

    # Raw (incl. non-food meal/oil) trade for audit comparison
    raw_piv = df_ta.pivot_table(
        index=["Reporter_ISO3", "Year"],
        columns="Flow_Grp",
        values="Quantity_Tonnes",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    raw_piv.columns = ["Country_ISO3", "Year", "All_Export_Prod_t", "All_Import_Prod_t"]

    # 4. Merge with baseline Round-0 consumption file & WDI population
    df_r0 = pd.read_csv(DATA_DIR / "eu_fao_consumption_self_sufficiency_1950_2024.csv")
    df_r0 = df_r0[(df_r0["Country_ISO3"].isin(focal_32)) & (df_r0["Year"] >= 1990) & (df_r0["Year"] <= 2024)].copy()
    df_pop = pd.read_csv(RAW_DIR / "wdi_population_total_1960_2024.csv")

    panel = (
        df_r0[["Country_ISO3", "Country_Name", "Year", "Capture_Tonnes", "Aquaculture_Tonnes", "Total_Production_Tonnes", "Imports_Tonnes", "Exports_Tonnes", "Apparent_Consumption_Tonnes"]]
        .merge(df_pop[["Country_ISO3", "Year", "Population"]], on=["Country_ISO3", "Year"], how="inner")
        .merge(food_piv, on=["Country_ISO3", "Year"], how="left")
        .merge(meal_by_cy[["Country_ISO3", "Year", "Fishmeal_Output_Tonnes", "Reduction_LWE_Tonnes"]], on=["Country_ISO3", "Year"], how="left")
        .merge(raw_piv, on=["Country_ISO3", "Year"], how="left")
    )
    for c in ["Food_Export_LWE_t", "Food_Import_LWE_t", "Food_Export_Prod_t", "Food_Import_Prod_t", "Fishmeal_Output_Tonnes", "Reduction_LWE_Tonnes"]:
        panel[c] = panel[c].fillna(0.0)

    # Cap domestic reduction at domestic capture so reduction imports/offals don't push food capture negative
    panel["Food_Capture_LWE_t"] = np.maximum(0.0, panel["Capture_Tonnes"] - np.minimum(panel["Reduction_LWE_Tonnes"], 0.90 * panel["Capture_Tonnes"]))
    panel["Food_Prod_LWE_t"] = panel["Food_Capture_LWE_t"] + panel["Aquaculture_Tonnes"]
    panel["Net_Food_Imports_LWE_t"] = panel["Food_Import_LWE_t"] - panel["Food_Export_LWE_t"]
    panel["Net_Food_Imports_Prod_t"] = panel["Food_Import_Prod_t"] - panel["Food_Export_Prod_t"]

    # Round-0 mixed-weight apparent supply (exact Eq 5 audit)
    panel["R0_Mixed_Supply_kg_cap"] = panel["Apparent_Consumption_Tonnes"] * 1000.0 / panel["Population"]
    panel["R0_Prod_LWE_kg_cap"] = panel["Total_Production_Tonnes"] * 1000.0 / panel["Population"]

    # Reconciled Human-Food LWE Apparent Supply (all terms in Live-Weight Equivalents, non-food fishmeal/oil removed!)
    panel["Rec_Food_Supply_LWE_t"] = panel["Food_Prod_LWE_t"] + panel["Net_Food_Imports_LWE_t"]
    panel["Rec_Food_Supply_LWE_kg_cap"] = panel["Rec_Food_Supply_LWE_t"] * 1000.0 / panel["Population"]
    panel["Rec_Food_Prod_LWE_kg_cap"] = panel["Food_Prod_LWE_t"] * 1000.0 / panel["Population"]
    panel["Rec_Net_Imp_LWE_kg_cap"] = panel["Net_Food_Imports_LWE_t"] * 1000.0 / panel["Population"]

    # Also compute product-weight equivalent using FAO average LWE multiplier of food supply (~1.55)
    panel["Rec_Food_Supply_ProdEquiv_kg_cap"] = panel["Rec_Food_Supply_LWE_kg_cap"] / 1.55
    panel["Macro_Region"] = panel["Country_ISO3"].apply(get_macro_region)

    # 3-year moving average stock-change smoothing per country
    panel = panel.sort_values(["Country_ISO3", "Year"])
    panel["Rec_Food_Supply_LWE_MA3_kg_cap"] = panel.groupby("Country_ISO3")["Rec_Food_Supply_LWE_kg_cap"].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())

    # Print 2024 diagnostic comparison for key outliers (NOR, ISL, DNK, NLD, ESP, DEU, FRA, EST)
    p24 = panel[panel["Year"] == 2024].copy()
    print("\n  2024 Supply Reconciliation Audit (Key Countries, kg/capita/year):")
    cols_show = ["Country_ISO3", "R0_Mixed_Supply_kg_cap", "Rec_Food_Supply_LWE_kg_cap", "Rec_Food_Prod_LWE_kg_cap", "Rec_Net_Imp_LWE_kg_cap", "Reduction_LWE_Tonnes"]
    print(p24[p24["Country_ISO3"].isin(["NOR", "ISL", "DNK", "NLD", "BEL", "EST", "ESP", "FRA", "DEU", "PRT", "POL", "TUR"])][cols_show].round(2).to_string(index=False))

    # Continental 32-nation total reconciliation vs Table 5
    tot24 = p24[["Capture_Tonnes", "Aquaculture_Tonnes", "Total_Production_Tonnes", "Reduction_LWE_Tonnes", "Food_Import_LWE_t", "Food_Export_LWE_t", "Rec_Food_Supply_LWE_t", "Apparent_Consumption_Tonnes", "Population"]].sum()
    print(f"\n  32-Nation 2024 Totals:")
    print(f"    Domestic Capture: {tot24['Capture_Tonnes']/1e6:.3f} MMT | Domestic Aquaculture: {tot24['Aquaculture_Tonnes']/1e6:.3f} MMT | Total Prod: {tot24['Total_Production_Tonnes']/1e6:.3f} MMT")
    print(f"    Domestic Fishmeal Reduction (LWE est.): {tot24['Reduction_LWE_Tonnes']/1e6:.3f} MMT")
    print(f"    Round-0 Mixed-Weight Apparent Supply sum: {tot24['Apparent_Consumption_Tonnes']/1e6:.3f} MMT ({tot24['Apparent_Consumption_Tonnes']*1000/tot24['Population']:.2f} kg/cap)")
    print(f"    Reconciled Human-Food LWE Apparent Supply sum: {tot24['Rec_Food_Supply_LWE_t']/1e6:.3f} MMT ({tot24['Rec_Food_Supply_LWE_t']*1000/tot24['Population']:.2f} kg LWE/cap)")

    # Save 2024 + 2015-2024 mean + 1990-2024 CV table for all 32 countries
    summary_rows = []
    for iso, grp in panel.groupby("Country_ISO3"):
        g24 = grp[grp["Year"] == 2024].iloc[0]
        g1524 = grp[grp["Year"] >= 2015]
        # Raw CVs (1990-2024)
        p_raw = grp["R0_Prod_LWE_kg_cap"].values
        s_raw = grp["R0_Mixed_Supply_kg_cap"].values
        sl_raw = grp["Rec_Food_Supply_LWE_kg_cap"].values
        pl_raw = grp["Rec_Food_Prod_LWE_kg_cap"].values

        def cv_pct(x):
            m = np.mean(x)
            return float(np.std(x, ddof=1) / abs(m) * 100.0) if abs(m) > 1e-6 else np.nan

        def detrend_cv(x):
            m = np.mean(x)
            if abs(m) <= 1e-6:
                return np.nan
            t = np.arange(len(x), dtype=float)
            tr = np.polyval(np.polyfit(t, x, 2), t)
            return float(np.std(x - tr, ddof=1) / abs(m) * 100.0)

        # Variance decomposition: S = H + NI  => Var(S) = Var(H) + Var(NI) + 2*Cov(H, NI) (in detrended LWE/cap)
        t = np.arange(len(grp), dtype=float)
        h_d = pl_raw - np.polyval(np.polyfit(t, pl_raw, 2), t)
        ni_raw = grp["Rec_Net_Imp_LWE_kg_cap"].values
        ni_d = ni_raw - np.polyval(np.polyfit(t, ni_raw, 2), t)
        s_d = h_d + ni_d
        var_h = float(np.var(h_d, ddof=1))
        var_ni = float(np.var(ni_d, ddof=1))
        cov_h_ni = float(np.cov(h_d, ni_d, ddof=1)[0, 1])
        var_s = float(np.var(s_d, ddof=1))

        # Status tags
        if iso in REEXPORT_HUBS:
            status = "Re-export / Reduction Hub"
        elif iso in MICROSTATES:
            status = "Microstate (<1.5M)"
        elif iso == "NOR":
            status = "Major Exporter (Excluded in N=24/N=23)"
        elif iso == "EST":
            status = "Small-Pop Exporter (<1.5M, Excluded in N=23)"
        else:
            status = "Core Consumer (N=23)"

        summary_rows.append({
            "Country_ISO3": iso,
            "Country_Name": g24["Country_Name"],
            "Macro_Region": g24["Macro_Region"],
            "Pop_2024": int(g24["Population"]),
            "Sample_Classification": status,
            "R0_Mixed_Supply_2024_kg_cap": round(g24["R0_Mixed_Supply_kg_cap"], 2),
            "Rec_Food_LWE_2024_kg_cap": round(g24["Rec_Food_Supply_LWE_kg_cap"], 2),
            "Rec_Food_LWE_2015_2024_Mean_kg_cap": round(g1524["Rec_Food_Supply_LWE_kg_cap"].mean(), 2),
            "Rec_Food_LWE_MA3_2024_kg_cap": round(g24["Rec_Food_Supply_LWE_MA3_kg_cap"], 2),
            "Rec_Food_Prod_2024_kg_cap": round(g24["Rec_Food_Prod_LWE_kg_cap"], 2),
            "Rec_Net_Imp_LWE_2024_kg_cap": round(g24["Rec_Net_Imp_LWE_kg_cap"], 2),
            "Reduction_LWE_2024_kt": round(g24["Reduction_LWE_Tonnes"] / 1e3, 2),
            "R0_Prod_CV_Raw_Pct": round(cv_pct(p_raw), 2),
            "R0_Supply_CV_Raw_Pct": round(cv_pct(s_raw), 2),
            "R0_Prod_CV_Det_Pct": round(detrend_cv(p_raw), 2),
            "R0_Supply_CV_Det_Pct": round(detrend_cv(s_raw), 2),
            "Rec_Prod_CV_Raw_Pct": round(cv_pct(pl_raw), 2),
            "Rec_Supply_LWE_CV_Raw_Pct": round(cv_pct(sl_raw), 2),
            "Rec_Prod_CV_Det_Pct": round(detrend_cv(pl_raw), 2),
            "Rec_Supply_LWE_CV_Det_Pct": round(detrend_cv(sl_raw), 2),
            "Det_Var_H": round(var_h, 3),
            "Det_Var_NI": round(var_ni, 3),
            "Det_2Cov_H_NI": round(2.0 * cov_h_ni, 3),
            "Det_Var_S": round(var_s, 3),
            "Corr_H_NI_Det": round(float(np.corrcoef(h_d, ni_d)[0, 1]) if (var_h > 1e-9 and var_ni > 1e-9) else np.nan, 3),
            "Mean_Scaling_Ratio_S_over_H": round(float(np.mean(sl_raw) / np.mean(pl_raw)) if np.mean(pl_raw) > 0.1 else np.nan, 2),
        })

    df_s32 = pd.DataFrame(summary_rows).sort_values("Country_ISO3")
    df_s32.to_csv(OUT_DIR / "Table_R1_2_Reconciled_Food_Supply_Balances_32Nations.csv", index=False)

    # Save panel-level sample sensitivity + econometric shock-offsetting test
    samples = {
        "All 32 Nations (N=32)": set(df_s32["Country_ISO3"]),
        "Non-Hub Sample (N=29, ex NLD/BEL/DNK)": set(df_s32["Country_ISO3"]) - REEXPORT_HUBS,
        "Core R0 Sample (N=25, ex hubs + CYP/MLT/ISL/LUX)": set(df_s32["Country_ISO3"]) - REEXPORT_HUBS - MICROSTATES,
        "Core ex-Norway (N=24)": set(df_s32["Country_ISO3"]) - REEXPORT_HUBS - MICROSTATES - {"NOR"},
        "Core ex-Norway & ex-Estonia (N=23)": set(df_s32["Country_ISO3"]) - REEXPORT_HUBS - MICROSTATES - {"NOR", "EST"},
    }
    test_rows = []
    for s_label, isos in samples.items():
        ss = df_s32[df_s32["Country_ISO3"].isin(isos)]
        # Exclude negative/extreme LWE outlier rows only if reporting reconciled means; keep identical N for raw vs detrended
        r0_pr = ss["R0_Prod_CV_Raw_Pct"].mean()
        r0_sr = ss["R0_Supply_CV_Raw_Pct"].mean()
        r0_pd = ss["R0_Prod_CV_Det_Pct"].mean()
        r0_sd = ss["R0_Supply_CV_Det_Pct"].mean()

        # Reconciled LWE sample where supply > 0 (positive finite CV)
        ss_pos = ss[ss["Rec_Food_LWE_2015_2024_Mean_kg_cap"] > 0]
        rec_pr = ss_pos["Rec_Prod_CV_Raw_Pct"].mean()
        rec_sr = ss_pos["Rec_Supply_LWE_CV_Raw_Pct"].mean()
        rec_pd = ss_pos["Rec_Prod_CV_Det_Pct"].mean()
        rec_sd = ss_pos["Rec_Supply_LWE_CV_Det_Pct"].mean()

        # Share of countries with negative harvest-net-import detrended covariance
        neg_cov_pct = (ss["Det_2Cov_H_NI"] < 0).mean() * 100.0
        med_corr = ss["Corr_H_NI_Det"].median()

        # Panel FE regression: detrended per-capita net imports on detrended per-capita domestic production
        # (both Round-0 mixed units and Reconciled LWE food units)
        p_sub = panel[panel["Country_ISO3"].isin(isos)].copy().sort_values(["Country_ISO3", "Year"])
        for col_h, col_ni, tag in [
            ("R0_Prod_LWE_kg_cap", "Apparent_Consumption_Tonnes", "R0_Mixed"),
            ("Rec_Food_Prod_LWE_kg_cap", "Rec_Net_Imp_LWE_kg_cap", "Rec_LWE"),
        ]:
            tmp = p_sub.copy()
            if tag == "R0_Mixed":
                tmp["ni"] = (tmp["Apparent_Consumption_Tonnes"] - tmp["Total_Production_Tonnes"]) * 1000.0 / tmp["Population"]
                tmp["h"] = tmp[col_h]
            else:
                tmp["ni"] = tmp[col_ni]
                tmp["h"] = tmp[col_h]
            # Detrend within country
            dh_list, dni_list = [], []
            for _, g in tmp.groupby("Country_ISO3"):
                tt = np.arange(len(g), dtype=float)
                dh = g["h"].values - np.polyval(np.polyfit(tt, g["h"].values, 2), tt)
                dni = g["ni"].values - np.polyval(np.polyfit(tt, g["ni"].values, 2), tt)
                dh_list.append(pd.Series(dh, index=g.index))
                dni_list.append(pd.Series(dni, index=g.index))
            tmp["dh"] = pd.concat(dh_list)
            tmp["dni"] = pd.concat(dni_list)
            tmp_fit = tmp.dropna(subset=["dh", "dni", "Country_ISO3", "Year"]).copy()
            mod = smf.ols("dni ~ dh + C(Country_ISO3) + C(Year)", data=tmp_fit).fit(
                cov_type="cluster", cov_kwds={"groups": tmp_fit["Country_ISO3"]}
            )
            if tag == "R0_Mixed":
                gamma_r0, se_r0, p_r0 = float(mod.params["dh"]), float(mod.bse["dh"]), float(mod.pvalues["dh"])
            else:
                gamma_rec, se_rec, p_rec = float(mod.params["dh"]), float(mod.bse["dh"]), float(mod.pvalues["dh"])

        test_rows.append({
            "Sample": s_label,
            "N": len(ss),
            "N_Rec_Pos": len(ss_pos),
            "R0_Raw_Prod_CV": round(r0_pr, 2),
            "R0_Raw_Supply_CV": round(r0_sr, 2),
            "R0_Raw_Red_Pct": round((r0_pr - r0_sr) / r0_pr * 100.0, 2),
            "R0_Det_Prod_CV": round(r0_pd, 2),
            "R0_Det_Supply_CV": round(r0_sd, 2),
            "R0_Det_Red_Pct": round((r0_pd - r0_sd) / r0_pd * 100.0, 2),
            "Rec_LWE_Raw_Prod_CV": round(rec_pr, 2),
            "Rec_LWE_Raw_Supply_CV": round(rec_sr, 2),
            "Rec_LWE_Raw_Red_Pct": round((rec_pr - rec_sr) / rec_pr * 100.0, 2),
            "Rec_LWE_Det_Prod_CV": round(rec_pd, 2),
            "Rec_LWE_Det_Supply_CV": round(rec_sd, 2),
            "Rec_LWE_Det_Red_Pct": round((rec_pd - rec_sd) / rec_pd * 100.0, 2),
            "Pct_Countries_Neg_Cov_H_NI": round(neg_cov_pct, 1),
            "Median_Corr_H_NI_Det": round(med_corr, 3),
            "Shock_Offset_Gamma_R0": round(gamma_r0, 4),
            "Shock_Offset_SE_R0": round(se_r0, 4),
            "Shock_Offset_p_R0": round(p_r0, 5),
            "Shock_Offset_Gamma_RecLWE": round(gamma_rec, 4),
            "Shock_Offset_SE_RecLWE": round(se_rec, 4),
            "Shock_Offset_p_RecLWE": round(p_rec, 5),
        })

    df_t3 = pd.DataFrame(test_rows)
    df_t3.to_csv(OUT_DIR / "Table_R1_3_Supply_Shock_Offsetting_Panel_Tests.csv", index=False)
    print("\n  Sample Sensitivity & Panel Shock-Offsetting Tests:")
    print(df_t3[["Sample", "R0_Raw_Red_Pct", "R0_Det_Red_Pct", "Rec_LWE_Det_Red_Pct", "Pct_Countries_Neg_Cov_H_NI", "Median_Corr_H_NI_Det", "Shock_Offset_Gamma_R0", "Shock_Offset_p_R0", "Shock_Offset_Gamma_RecLWE", "Shock_Offset_p_RecLWE"]].to_string(index=False))

    # Reconciled EU-27 aggregate time series (2015-2024 mean and 2024)
    eu27_24 = panel[(panel["Country_ISO3"].isin(EU27_ISO)) & (panel["Year"] == 2024)]
    pop_eu = eu27_24["Population"].sum()
    print(f"\n  EU-27 2024 Reconciled Human-Food LWE: {eu27_24['Rec_Food_Supply_LWE_t'].sum()*1000/pop_eu:.2f} kg LWE/cap "
          f"(Prod-equiv @1.55: {eu27_24['Rec_Food_Supply_LWE_t'].sum()*1000/pop_eu/1.55:.2f} kg/cap) | "
          f"R0 Mixed: {eu27_24['Apparent_Consumption_Tonnes'].sum()*1000/pop_eu:.2f} kg/cap")


# -----------------------------------------------------------------------------
# Helper: IRLS PPML with High-Dimensional Fixed Effects & Pair-Clustered SEs
# -----------------------------------------------------------------------------
def fit_hdfe_ppml(df: pd.DataFrame, y_col: str, x_cols: list[str], fe_cols: list[str], cluster_col: str, max_iter: int = 30, tol: float = 1e-7):
    """
    Fits exact Poisson Pseudo-Maximum Likelihood (PPML) with one or more high-dimensional
    fixed effects via iteratively reweighted least squares (IRLS) with alternating projections
    (sparse LSMR) and computes exact country-pair-clustered sandwich standard errors.
    """
    # Drop all-zero FE groups iteratively to avoid separation / perfect zero cells
    d = df.copy().reset_index(drop=True)
    y = d[y_col].values.astype(np.float64)
    for _ in range(5):
        keep = np.ones(len(d), dtype=bool)
        for fc in fe_cols:
            grp_sum = pd.Series(y).groupby(d[fc].values).transform("sum").values
            keep &= grp_sum > 0
        if keep.all():
            break
        d = d.loc[keep].reset_index(drop=True)
        y = d[y_col].values.astype(np.float64)

    n = len(d)
    k = len(x_cols)
    X = d[x_cols].values.astype(np.float64)

    # Build sparse design matrix for FEs (drop first level of each subsequent FE)
    fe_mats = []
    fe_names = []
    for i, fc in enumerate(fe_cols):
        cats = pd.Categorical(d[fc])
        codes = cats.codes
        m = len(cats.categories)
        if i == 0:
            mat = sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, m))
            fe_names.extend([f"{fc}={c}" for c in cats.categories])
        else:
            valid = codes > 0
            mat = sparse.csr_matrix((np.ones(valid.sum()), (np.arange(n)[valid], codes[valid] - 1)), shape=(n, m - 1))
            fe_names.extend([f"{fc}={c}" for c in cats.categories[1:]])
        fe_mats.append(mat)

    D_fe = sparse.hstack(fe_mats, format="csr")
    X_sp = sparse.csr_matrix(X)
    Z = sparse.hstack([X_sp, D_fe], format="csc")

    # Initialize mu
    mu = np.full(n, max(y.mean(), 1.0), dtype=np.float64)
    eta = np.log(mu)
    beta = np.zeros(Z.shape[1], dtype=np.float64)

    # IRLS loop using normal equations solved via sparse CG / spsolve on (Z^T W Z)
    from scipy.sparse.linalg import spsolve
    dev_old = np.inf
    for it in range(max_iter):
        w = np.clip(mu, 1e-8, 1e14)
        z_resp = eta + (y - mu) / w
        # Form weighted normal equations
        W_sqrt = np.sqrt(w)
        Zw = Z.multiply(W_sqrt[:, None]).tocsr()
        H = (Zw.T @ Zw).tocsc()
        # Tiny ridge for exact rank stability in near-collinear FE cells
        H = H + sparse.eye(H.shape[0], format="csc") * 1e-10
        rhs = Zw.T @ (W_sqrt * z_resp)
        beta_new = spsolve(H, rhs)
        eta_new = np.clip(Z @ beta_new, -20.0, 25.0)
        mu_new = np.exp(eta_new)
        # Deviance
        mask = y > 0
        dev = 2.0 * (np.sum(y[mask] * np.log(y[mask] / np.maximum(mu_new[mask], 1e-12))) - np.sum(y - mu_new))
        if abs(dev_old - dev) / (abs(dev_old) + 1e-6) < tol and np.max(np.abs(beta_new[:k] - beta[:k])) < tol:
            beta, mu, eta = beta_new, mu_new, eta_new
            break
        beta, mu, eta, dev_old = beta_new, mu_new, eta_new, dev

    # Exact clustered sandwich variance on the full Z matrix (using Schur / direct solve for k score columns)
    w = np.clip(mu, 1e-8, 1e14)
    resid = y - mu
    W_sqrt = np.sqrt(w)
    Zw = Z.multiply(W_sqrt[:, None]).tocsr()
    H = (Zw.T @ Zw).tocsc() + sparse.eye(Z.shape[1], format="csc") * 1e-10

    # Cluster scores Z^T resid by cluster_col
    cl_codes, cl_uniques = pd.factorize(d[cluster_col].values)
    n_cl = len(cl_uniques)
    # Compute G = sum_g s_g s_g^T projected onto top-k via H^{-1} [I_k; 0]
    from scipy.sparse.linalg import splu
    lu = splu(H)
    A_k = np.zeros((Z.shape[1], k), dtype=np.float64)
    for j in range(k):
        ej = np.zeros(Z.shape[1], dtype=np.float64)
        ej[j] = 1.0
        A_k[:, j] = lu.solve(ej)  # H^{-1} e_j

    # Projected residuals onto A_k: U = (Z A_k) * resid  (n x k)
    ZA = Z @ A_k
    U = ZA * resid[:, None]
    # Sum within clusters
    U_cl = np.zeros((n_cl, k), dtype=np.float64)
    np.add.at(U_cl, cl_codes, U)
    # Finite-sample cluster adjustment
    adj = n_cl / max(n_cl - 1, 1)
    V_k = adj * (U_cl.T @ U_cl)
    se_k = np.sqrt(np.maximum(np.diag(V_k), 0.0))

    # Also HC1 robust SEs for comparison
    U_hc = ZA * resid[:, None]
    V_hc = (n / max(n - k, 1)) * (U_hc.T @ U_hc)
    se_hc = np.sqrt(np.maximum(np.diag(V_hc), 0.0))

    from scipy.stats import norm
    out = []
    for j, col in enumerate(x_cols):
        b = float(beta[j])
        s_cl = float(se_k[j])
        z_cl = b / s_cl if s_cl > 0 else np.nan
        p_cl = float(2.0 * (1.0 - norm.cdf(abs(z_cl)))) if np.isfinite(z_cl) else np.nan
        s_hc = float(se_hc[j])
        z_hc = b / s_hc if s_hc > 0 else np.nan
        p_hc = float(2.0 * (1.0 - norm.cdf(abs(z_hc)))) if np.isfinite(z_hc) else np.nan
        out.append({
            "Variable": col,
            "Coef": round(b, 5),
            "SE_PairClustered": round(s_cl, 5),
            "z_PairClustered": round(z_cl, 3),
            "p_PairClustered": round(p_cl, 6),
            "SE_HC1": round(s_hc, 5),
            "p_HC1": round(p_hc, 6),
            "N_Obs": n,
            "N_Clusters": n_cl,
            "Pseudo_R2": round(float(1.0 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2)), 4) if np.var(y) > 0 else np.nan,
        })
    return pd.DataFrame(out)


# -----------------------------------------------------------------------------
# MODULE R1-C: Extended PPML Gravity, Zero-Flow Grid, Unit-Value & ML Ablation
# -----------------------------------------------------------------------------
def module_r1_c():
    print("\n" + "=" * 80)
    print("MODULE R1-C: EXTENDED PPML GRAVITY (EXPORTER-YR/IMPORTER-YR FE, ZEROS, PAIR-CLUSTERS), UV DECOMP & ML ABLATION")
    print("=" * 80)
    t0 = time.time()

    df = pq.read_table(
        DATA_DIR / "eu_species_intra_panel.parquet",
        columns=[
            "Year", "Reporter_ISO3", "Partner_ISO3", "Trade_Flow", "Species_Group",
            "Processing_Form", "Trophic_Level", "Trade_Value_USD", "Weight_KG",
            "Is_Intra_EU27", "Is_Norway_Corridor", "Is_Turkey_Corridor",
            "Is_Iceland_Corridor", "Is_UK_Corridor", "Is_Switzerland_Corridor",
        ],
    ).to_pandas()
    df = df[df["Trade_Flow"] == "Export"].copy()
    df_agg = df.groupby(["Year", "Reporter_ISO3", "Partner_ISO3", "Species_Group", "Processing_Form"]).agg(
        Trade_Value_USD=("Trade_Value_USD", "sum"),
        Weight_KG=("Weight_KG", "sum"),
        Trophic_Level=("Trophic_Level", "first"),
        Is_Intra_EU27=("Is_Intra_EU27", "first"),
        Is_Norway_Corridor=("Is_Norway_Corridor", "first"),
        Is_Turkey_Corridor=("Is_Turkey_Corridor", "first"),
        Is_Iceland_Corridor=("Is_Iceland_Corridor", "first"),
        Is_UK_Corridor=("Is_UK_Corridor", "first"),
        Is_Switzerland_Corridor=("Is_Switzerland_Corridor", "first"),
    ).reset_index()

    # Vectorized geodesic distance & contiguity
    r_lat = df_agg["Reporter_ISO3"].map(lambda x: CAPITAL_COORDS.get(x, (50.0, 10.0))[0]).values
    r_lon = df_agg["Reporter_ISO3"].map(lambda x: CAPITAL_COORDS.get(x, (50.0, 10.0))[1]).values
    p_lat = df_agg["Partner_ISO3"].map(lambda x: CAPITAL_COORDS.get(x, (50.0, 10.0))[0]).values
    p_lon = df_agg["Partner_ISO3"].map(lambda x: CAPITAL_COORDS.get(x, (50.0, 10.0))[1]).values
    dist = haversine_km(r_lat, r_lon, p_lat, p_lon)
    df_agg["Log_Distance"] = np.log(np.maximum(dist, 10.0))
    df_agg["Contiguity"] = [
        1 if ((r, p) in CONTIGUITY_PAIRS or (p, r) in CONTIGUITY_PAIRS) else 0
        for r, p in zip(df_agg["Reporter_ISO3"], df_agg["Partner_ISO3"])
    ]
    df_agg["Processing_Form_Ordinal"] = df_agg["Processing_Form"].map(PF_MAP).fillna(1).astype(float)

    # 2-year lagged FAO SSR
    df_fao = pd.read_csv(DATA_DIR / "eu_fao_consumption_self_sufficiency_1950_2024.csv")
    df_fao_key = df_fao[["Country_ISO3", "Year", "Self_Sufficiency_Pct"]].copy()
    df_fao_key["Merge_Year"] = df_fao_key["Year"] + 2
    df_agg["SSR_Year"] = df_agg["Year"].clip(1952, 2026)
    df_agg = df_agg.merge(
        df_fao_key.rename(columns={"Country_ISO3": "Partner_ISO3", "Merge_Year": "SSR_Year", "Self_Sufficiency_Pct": "Importer_Self_Sufficiency_Pct"})[["Partner_ISO3", "SSR_Year", "Importer_Self_Sufficiency_Pct"]],
        on=["Partner_ISO3", "SSR_Year"], how="left"
    )
    df_agg["Importer_Self_Sufficiency_Pct"] = df_agg["Importer_Self_Sufficiency_Pct"].fillna(50.0)

    # 2-year lagged Exporter RCA (vectorized!)
    exp_sp = df_agg.groupby(["Year", "Reporter_ISO3", "Species_Group"])["Trade_Value_USD"].sum().reset_index().rename(columns={"Trade_Value_USD": "x_sp"})
    exp_tot = df_agg.groupby(["Year", "Reporter_ISO3"])["Trade_Value_USD"].sum().reset_index().rename(columns={"Trade_Value_USD": "x_tot"})
    eu_sp = df_agg.groupby(["Year", "Species_Group"])["Trade_Value_USD"].sum().reset_index().rename(columns={"Trade_Value_USD": "e_sp"})
    eu_tot = df_agg.groupby("Year")["Trade_Value_USD"].sum().reset_index().rename(columns={"Trade_Value_USD": "e_tot"})
    rca_df = exp_sp.merge(exp_tot, on=["Year", "Reporter_ISO3"]).merge(eu_sp, on=["Year", "Species_Group"]).merge(eu_tot, on="Year")
    rca_df["Exporter_RCA"] = ((rca_df["x_sp"] / np.maximum(rca_df["x_tot"], 1.0)) / np.maximum(rca_df["e_sp"] / np.maximum(rca_df["e_tot"], 1.0), 1e-12)).clip(upper=20.0)
    rca_df["RCA_Year"] = rca_df["Year"] + 2
    df_agg["RCA_Year"] = df_agg["Year"].clip(1990, 2027)
    df_agg = df_agg.merge(
        rca_df.rename(columns={"RCA_Year": "RCA_Year"})[["Reporter_ISO3", "Species_Group", "RCA_Year", "Exporter_RCA"]],
        on=["Reporter_ISO3", "Species_Group", "RCA_Year"], how="left"
    )
    df_agg["Exporter_RCA"] = df_agg["Exporter_RCA"].fillna(0.0)

    df_agg["Post_2004_Enlargement"] = (df_agg["Year"] >= 2004).astype(float)
    df_agg["Post_2014_Russian_Ban"] = (df_agg["Year"] >= 2014).astype(float)
    df_agg["Post_2020_Brexit_COVID"] = (df_agg["Year"] >= 2020).astype(float)
    df_agg["Trophic_Level"] = df_agg["Trophic_Level"].fillna(df_agg["Trophic_Level"].median()).astype(float)
    df_agg["Trade_Val_k"] = df_agg["Trade_Value_USD"] / 1e3
    df_agg["Weight_t"] = df_agg["Weight_KG"] / 1e3
    df_agg["Exp_Yr"] = df_agg["Reporter_ISO3"] + "_" + df_agg["Year"].astype(str)
    df_agg["Imp_Yr"] = df_agg["Partner_ISO3"] + "_" + df_agg["Year"].astype(str)
    df_agg["Pair_ID"] = df_agg["Reporter_ISO3"] + "_" + df_agg["Partner_ISO3"]

    results = []

    # (M1) Time-invariant Exp/Imp + Era FEs, Pair-Clustered vs HC1 (matches R0 Table S11)
    x_m1 = ["Log_Distance", "Contiguity", "Trophic_Level", "Processing_Form_Ordinal", "Exporter_RCA", "Importer_Self_Sufficiency_Pct", "Post_2004_Enlargement", "Post_2014_Russian_Ban", "Post_2020_Brexit_COVID"]
    r_m1 = fit_hdfe_ppml(df_agg, "Trade_Val_k", x_m1, ["Reporter_ISO3", "Partner_ISO3"], "Pair_ID")
    r_m1.insert(0, "Specification", "M1_IntraEU_Value_ExpImp_FE_PairClust")
    results.append(r_m1)
    print(f"  Done M1 ({time.time()-t0:.1f}s)")

    # (M2) Time-varying Exporter-Year + Importer-Year FEs, Pair-Clustered
    x_m2 = ["Log_Distance", "Contiguity", "Trophic_Level", "Processing_Form_Ordinal", "Exporter_RCA"]
    r_m2 = fit_hdfe_ppml(df_agg, "Trade_Val_k", x_m2, ["Exp_Yr", "Imp_Yr"], "Pair_ID")
    r_m2.insert(0, "Specification", "M2_IntraEU_Value_ExpYr_ImpYr_FE_PairClust")
    results.append(r_m2)
    print(f"  Done M2 ({time.time()-t0:.1f}s)")

    # (M2b) Quantity PPML with Exporter-Year + Importer-Year FEs, Pair-Clustered (H1 decomposition!)
    r_m2q = fit_hdfe_ppml(df_agg, "Weight_t", x_m2, ["Exp_Yr", "Imp_Yr"], "Pair_ID")
    r_m2q.insert(0, "Specification", "M2b_IntraEU_Quantity_ExpYr_ImpYr_FE_PairClust")
    results.append(r_m2q)
    print(f"  Done M2b Quantity ({time.time()-t0:.1f}s)")

    # (M2c) Unit-Value OLS (log UV) with Exporter-Year + Importer-Year (+ Species) FEs, Pair-Clustered (H1 direct price test!)
    duv = df_agg[(df_agg["Weight_KG"] >= 100.0) & (df_agg["Trade_Value_USD"] >= 1000.0)].copy()
    duv["UV"] = duv["Trade_Value_USD"] / duv["Weight_KG"]
    duv = duv[(duv["UV"] >= 0.25) & (duv["UV"] <= 100.0)].copy()
    duv["Log_UV"] = np.log(duv["UV"])
    # Demean within Exp_Yr, Imp_Yr, and Species using sparse OLS
    # Use fast categorical projections for Log_UV
    from scipy.sparse.linalg import spsolve, splu
    for spec_name, fe_uv, x_uv in [
        ("M4a_IntraEU_LogUV_ExpYr_ImpYr_FE_PairClust", ["Exp_Yr", "Imp_Yr"], ["Log_Distance", "Contiguity", "Trophic_Level", "Processing_Form_Ordinal", "Exporter_RCA"]),
        ("M4b_IntraEU_LogUV_ExpYr_ImpYr_Species_FE_PairClust", ["Exp_Yr", "Imp_Yr", "Species_Group"], ["Log_Distance", "Contiguity", "Processing_Form_Ordinal", "Exporter_RCA"]),
    ]:
        n_u = len(duv)
        k_u = len(x_uv)
        mats = []
        for idx_f, fc in enumerate(fe_uv):
            cat = pd.Categorical(duv[fc])
            codes = cat.codes
            m = len(cat.categories)
            if idx_f == 0:
                mats.append(sparse.csr_matrix((np.ones(n_u), (np.arange(n_u), codes)), shape=(n_u, m)))
            else:
                val = codes > 0
                mats.append(sparse.csr_matrix((np.ones(val.sum()), (np.arange(n_u)[val], codes[val] - 1)), shape=(n_u, m - 1)))
        Z_u = sparse.hstack([sparse.csr_matrix(duv[x_uv].values.astype(float))] + mats, format="csc")
        y_u = duv["Log_UV"].values.astype(float)
        H_u = (Z_u.T @ Z_u).tocsc() + sparse.eye(Z_u.shape[1], format="csc") * 1e-10
        lu_u = splu(H_u)
        b_u = lu_u.solve(Z_u.T @ y_u)
        res_u = y_u - (Z_u @ b_u)
        A_u = np.zeros((Z_u.shape[1], k_u))
        for j in range(k_u):
            ej = np.zeros(Z_u.shape[1]); ej[j] = 1.0
            A_u[:, j] = lu_u.solve(ej)
        cl_c, cl_u = pd.factorize(duv["Pair_ID"].values)
        n_cl = len(cl_u)
        U_u = (Z_u @ A_u) * res_u[:, None]
        U_cl = np.zeros((n_cl, k_u))
        np.add.at(U_cl, cl_c, U_u)
        V_u = (n_cl / max(n_cl - 1, 1)) * (U_cl.T @ U_cl)
        se_u = np.sqrt(np.maximum(np.diag(V_u), 0.0))
        U_hc = U_u
        se_hc = np.sqrt(np.maximum(np.diag((n_u / max(n_u - k_u, 1)) * (U_hc.T @ U_hc)), 0.0))
        from scipy.stats import norm
        r2_u = 1.0 - np.sum(res_u ** 2) / np.sum((y_u - y_u.mean()) ** 2)
        uv_rows = []
        for j, col in enumerate(x_uv):
            bv, sc, sh = float(b_u[j]), float(se_u[j]), float(se_hc[j])
            zc = bv / sc
            uv_rows.append({
                "Specification": spec_name, "Variable": col, "Coef": round(bv, 5),
                "SE_PairClustered": round(sc, 5), "z_PairClustered": round(zc, 3),
                "p_PairClustered": round(float(2 * (1 - norm.cdf(abs(zc)))), 6),
                "SE_HC1": round(sh, 5), "p_HC1": round(float(2 * (1 - norm.cdf(abs(bv / sh)))), 6),
                "N_Obs": n_u, "N_Clusters": n_cl, "Pseudo_R2": round(float(r2_u), 4),
            })
        results.append(pd.DataFrame(uv_rows))
    print(f"  Done M4 Unit-Value OLS ({time.time()-t0:.1f}s)")

    # (M3) Balanced Zero-Flow Grid PPML (2015-2024: active exporter-importer-species-form cells completed with true zeros across years)
    d15 = df_agg[(df_agg["Year"] >= 2015) & (df_agg["Year"] <= 2024)].copy()
    # Active (pair, species, form) cells observed in >=1 year during 2015-2024 -> balanced 10-year panel with explicit zeros!
    cell_keys = d15[["Reporter_ISO3", "Partner_ISO3", "Species_Group", "Processing_Form", "Processing_Form_Ordinal", "Trophic_Level", "Log_Distance", "Contiguity"]].drop_duplicates(["Reporter_ISO3", "Partner_ISO3", "Species_Group", "Processing_Form"])
    years_df = pd.DataFrame({"Year": np.arange(2015, 2025)})
    grid = cell_keys.assign(_k=1).merge(years_df.assign(_k=1), on="_k").drop(columns=["_k"])
    grid = grid.merge(
        d15[["Year", "Reporter_ISO3", "Partner_ISO3", "Species_Group", "Processing_Form", "Trade_Val_k", "Exporter_RCA"]],
        on=["Year", "Reporter_ISO3", "Partner_ISO3", "Species_Group", "Processing_Form"], how="left"
    )
    grid["Trade_Val_k"] = grid["Trade_Val_k"].fillna(0.0)
    # Fill Exporter_RCA using country-species-year lookup (0 if absent)
    rca_lkp = d15[["Year", "Reporter_ISO3", "Species_Group", "Exporter_RCA"]].drop_duplicates(["Year", "Reporter_ISO3", "Species_Group"])
    grid = grid.drop(columns=["Exporter_RCA"]).merge(rca_lkp, on=["Year", "Reporter_ISO3", "Species_Group"], how="left")
    grid["Exporter_RCA"] = grid["Exporter_RCA"].fillna(0.0)
    grid["Exp_Yr"] = grid["Reporter_ISO3"] + "_" + grid["Year"].astype(str)
    grid["Imp_Yr"] = grid["Partner_ISO3"] + "_" + grid["Year"].astype(str)
    grid["Pair_ID"] = grid["Reporter_ISO3"] + "_" + grid["Partner_ISO3"]
    zero_share = (grid["Trade_Val_k"] == 0).mean() * 100.0
    print(f"  Balanced 2015-2024 zero-flow grid: {len(grid):,} cells ({zero_share:.1f}% exact zeros)")
    r_m3 = fit_hdfe_ppml(grid, "Trade_Val_k", x_m2, ["Exp_Yr", "Imp_Yr"], "Pair_ID")
    r_m3.insert(0, "Specification", f"M3_IntraEU_BalancedZeroGrid_2015_2024_{zero_share:.1f}pctZeros")
    results.append(r_m3)
    print(f"  Done M3 Zero-Flow Grid ({time.time()-t0:.1f}s)")

    df_ppml = pd.concat(results, ignore_index=True)
    df_ppml.to_csv(OUT_DIR / "Table_R1_4_Extended_PPML_Gravity_and_UnitValue.csv", index=False)
    print("\n  Key H1 & H4 Gravity Summary (Processing_Form_Ordinal & Log_Distance):")
    print(df_ppml[df_ppml["Variable"].isin(["Processing_Form_Ordinal", "Log_Distance", "Trophic_Level"])][["Specification", "Variable", "Coef", "SE_PairClustered", "p_PairClustered", "N_Obs"]].to_string(index=False))

    # --- ML Chronological Holdout Ablation (WITH vs WITHOUT Processing_Form_Ordinal) & Clean Deduplicated SHAP ---
    # Explicitly exclude Post_2020_Brexit_COVID (identically zero in 1988-2018 training window)
    feats_with = [
        "Log_Distance", "Contiguity", "Is_Intra_EU27", "Is_Norway_Corridor",
        "Is_Turkey_Corridor", "Is_Iceland_Corridor", "Is_UK_Corridor",
        "Is_Switzerland_Corridor", "Trophic_Level", "Processing_Form_Ordinal",
        "Exporter_RCA", "Importer_Self_Sufficiency_Pct", "Post_2004_Enlargement",
        "Post_2014_Russian_Ban",
    ]
    feats_without = [f for f in feats_with if f != "Processing_Form_Ordinal"]
    df_agg["Log_Trade_Value"] = np.log(np.maximum(df_agg["Trade_Value_USD"], 1.0))
    tr_m = df_agg["Year"] <= 2018
    te_m = df_agg["Year"] >= 2019
    y_tr, y_te = df_agg.loc[tr_m, "Log_Trade_Value"].values, df_agg.loc[te_m, "Log_Trade_Value"].values

    ablation_rows = []
    xgb_full = None
    X_te_full = None
    for set_lbl, flist in [("With 6-Step Processing Ladder (14 features)", feats_with), ("Without Processing Ladder (13 features)", feats_without)]:
        Xtr = df_agg.loc[tr_m, flist].astype(float)
        Xte = df_agg.loc[te_m, flist].astype(float)
        models = [
            ("OLS Linear Gravity", LinearRegression()),
            ("Ridge Gravity (alpha=10)", Ridge(alpha=10.0)),
            ("Random Forest (100 trees, d=14)", RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)),
            ("XGBoost (150 trees, lr=0.08, d=8)", xgb.XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=8, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)),
        ]
        for m_name, mdl in models:
            mdl.fit(Xtr, y_tr)
            yp = mdl.predict(Xte)
            ablation_rows.append({
                "Feature_Set": set_lbl,
                "Model": m_name,
                "N_Train": len(Xtr),
                "N_Test": len(Xte),
                "Out_of_Sample_R2": round(float(r2_score(y_te, yp)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_te, yp))), 4),
                "MAE": round(float(mean_absolute_error(y_te, yp)), 4),
                "Pearson_r": round(float(np.corrcoef(y_te, yp)[0, 1]), 4),
            })
            if set_lbl.startswith("With 6-Step") and "XGBoost" in m_name:
                xgb_full = mdl
                X_te_full = Xte

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(OUT_DIR / "Table_R1_5B_ML_Ablation_Comparison.csv", index=False)
    print("\n  ML Holdout Ablation (1988-2018 Train / 2019-2025 Test, Post_2020 removed):")
    print(df_abl[["Feature_Set", "Model", "Out_of_Sample_R2", "RMSE", "MAE", "Pearson_r"]].to_string(index=False))

    # Deduplicated 14-feature TreeSHAP
    rng = np.random.default_rng(42)
    sidx = rng.choice(len(X_te_full), size=min(4000, len(X_te_full)), replace=False)
    X_samp = X_te_full.iloc[sidx]
    expl = shap.TreeExplainer(xgb_full)
    sv = expl.shap_values(X_samp)
    mabs = np.mean(np.abs(sv), axis=0)
    df_shap = pd.DataFrame({
        "Feature": feats_with,
        "Mean_Absolute_SHAP": np.round(mabs, 4),
        "Relative_Importance_Pct": np.round(mabs / mabs.sum() * 100.0, 2),
    }).sort_values("Mean_Absolute_SHAP", ascending=False).reset_index(drop=True)
    df_shap["Cumulative_Importance_Pct"] = df_shap["Relative_Importance_Pct"].cumsum().round(2)
    assert df_shap["Feature"].nunique() == len(df_shap), "Duplicate SHAP feature detected!"
    df_shap.to_csv(OUT_DIR / "Table_R1_5_ML_Holdout_Ablation_and_Clean_SHAP.csv", index=False)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_DIR / "shap_values_sample.npz", shap_values=sv, X_sample=X_samp.values, features=np.array(feats_with))
    print("\n  Clean Deduplicated 14-Feature TreeSHAP Table:")
    print(df_shap.to_string(index=False))


# -----------------------------------------------------------------------------
# MODULE R1-D: RASFF Matching Audit, Regulatory Regime & Importer FE Sensitivity
# -----------------------------------------------------------------------------
def module_r1_d():
    print("\n" + "=" * 80)
    print("MODULE R1-D: RASFF MATCHING AUDIT, EU27/EFTA/UK REGIME & IMPORTER FE SENSITIVITY")
    print("=" * 80)

    import importlib.util
    spec = importlib.util.spec_from_file_location("m09", str(PROJECT_ROOT / "scripts" / "09_hazard_notifications.py"))
    m09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m09)

    focal_32 = EU27_ISO | EFTA_ISO | {"GBR", "TUR"}
    df_rej = pd.read_csv(DATA_DIR / "eu_fao_border_rejections.csv")
    df_rej["Hazard_Class"] = df_rej["Rejection_Cause"].apply(m09.get_hazard_class)
    df_rej["Species_Group"] = df_rej["Product_Category"].map(m09.PRODUCT_TO_SPECIES_GROUP).fillna("Other Marine & Freshwater Finfish")
    df_rej["Trophic_Level"] = df_rej["Product_Category"].apply(m09.get_calibrated_tl)
    df_rej["Exp_ISO"] = df_rej["Exporting_Country_ISO3"].str.strip().str.upper()
    df_rej["Imp_ISO"] = df_rej["Importing_Country_ISO3"].str.strip().str.upper()

    # Load trade imports 2016-2025
    tds = ds.dataset(DATA_DIR / "eu_species_bilateral_panel.parquet", format="parquet")
    tr = tds.to_table(
        filter=(ds.field("Year") >= 2016) & (ds.field("Trade_Flow") == "Import"),
        columns=["Year", "Reporter_ISO3", "Partner_ISO3", "Species_Group", "Weight_KG"],
    ).to_pandas()
    tr["Weight_t"] = tr["Weight_KG"] / 1e3
    tr_cell = tr.groupby(["Reporter_ISO3", "Partner_ISO3", "Species_Group", "Year"])["Weight_t"].sum().reset_index()
    tr_cell_pos = tr_cell[tr_cell["Weight_t"] > 0].copy()

    # Match audit
    rej_cell = df_rej.groupby(["Imp_ISO", "Exp_ISO", "Species_Group", "Year"])["Rejections_Count"].sum().reset_index()
    rej_cell = rej_cell.merge(
        tr_cell_pos.rename(columns={"Reporter_ISO3": "Imp_ISO", "Partner_ISO3": "Exp_ISO"}),
        on=["Imp_ISO", "Exp_ISO", "Species_Group", "Year"], how="left"
    )
    matched_n = rej_cell[rej_cell["Weight_t"].notna()]["Rejections_Count"].sum()
    unmatched_n = rej_cell[rej_cell["Weight_t"].isna()]["Rejections_Count"].sum()
    # Country-pair-year match audit (eliminating species-label mismatch)
    tr_py = tr_cell_pos.groupby(["Reporter_ISO3", "Partner_ISO3", "Year"])["Weight_t"].sum().reset_index()
    rej_py = df_rej.groupby(["Imp_ISO", "Exp_ISO", "Year"])["Rejections_Count"].sum().reset_index()
    rej_py_m = rej_py.merge(tr_py.rename(columns={"Reporter_ISO3": "Imp_ISO", "Partner_ISO3": "Exp_ISO"}), on=["Imp_ISO", "Exp_ISO", "Year"], how="left")
    matched_py = rej_py_m[rej_py_m["Weight_t"].notna()]["Rejections_Count"].sum()
    unmatched_py = rej_py_m[rej_py_m["Weight_t"].isna()]["Rejections_Count"].sum()

    # Regime classification of notifications and import exposure
    def regime_grp(exp_iso, yr):
        if exp_iso in EU27_ISO:
            return "Intra_EU27"
        if exp_iso in EFTA_ISO:
            return "NonEU_EFTA_EEA (NOR/ISL/CHE)"
        if exp_iso == "GBR":
            return "UK_Pre2021_SingleMarket" if yr <= 2020 else "UK_Post2021_BrexitBCP"
        if exp_iso == "TUR":
            return "Turkiye_CustomsUnion"
        return "ExtraEU_RoW_ThirdCountry"

    df_rej["Regime"] = [regime_grp(e, y) for e, y in zip(df_rej["Exp_ISO"], df_rej["Year"])]
    tr["Regime"] = [regime_grp(e, y) for e, y in zip(tr["Partner_ISO3"], tr["Year"])]

    audit_rows = []
    tot_all = df_rej["Rejections_Count"].sum()
    for reg_name in ["Intra_EU27", "NonEU_EFTA_EEA (NOR/ISL/CHE)", "Turkiye_CustomsUnion", "UK_Pre2021_SingleMarket", "UK_Post2021_BrexitBCP", "ExtraEU_RoW_ThirdCountry"]:
        n_r = df_rej[df_rej["Regime"] == reg_name]["Rejections_Count"].sum()
        v_r = tr[tr["Regime"] == reg_name]["Weight_t"].sum()
        rate = (n_r / v_r * 1e5) if v_r > 0 else np.nan
        n_res = df_rej[(df_rej["Regime"] == reg_name) & (df_rej["Hazard_Class"] == "Veterinary Residues & Chemical Additives")]["Rejections_Count"].sum()
        n_mic = df_rej[(df_rej["Regime"] == reg_name) & (df_rej["Hazard_Class"] == "Microbial Pathogens & Parasites")]["Rejections_Count"].sum()
        n_met = df_rej[(df_rej["Regime"] == reg_name) & (df_rej["Hazard_Class"] == "Heavy Metals")]["Rejections_Count"].sum()
        audit_rows.append({
            "Check_Type": "Regulatory_Regime_Split",
            "Group": reg_name,
            "Notifications": int(n_r),
            "Share_of_Total_Pct": round(n_r / tot_all * 100, 2),
            "Import_Volume_MMT": round(v_r / 1e6, 3),
            "Rate_per_100kt": round(rate, 4),
            "Residues_Rate_per_100kt": round(n_res / v_r * 1e5, 4) if v_r > 0 else np.nan,
            "Microbial_Rate_per_100kt": round(n_mic / v_r * 1e5, 4) if v_r > 0 else np.nan,
            "Metals_Rate_per_100kt": round(n_met / v_r * 1e5, 4) if v_r > 0 else np.nan,
        })

    audit_rows.append({
        "Check_Type": "Matching_Audit_DyadSpeciesYear",
        "Group": "Matched_PositiveVolume_Cell",
        "Notifications": int(matched_n), "Share_of_Total_Pct": round(matched_n / tot_all * 100, 2),
        "Import_Volume_MMT": np.nan, "Rate_per_100kt": np.nan, "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
    })
    audit_rows.append({
        "Check_Type": "Matching_Audit_DyadSpeciesYear",
        "Group": "Unmatched_PreClearance_or_GenericLabel",
        "Notifications": int(unmatched_n), "Share_of_Total_Pct": round(unmatched_n / tot_all * 100, 2),
        "Import_Volume_MMT": np.nan, "Rate_per_100kt": np.nan, "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
    })
    audit_rows.append({
        "Check_Type": "Matching_Audit_PairYear",
        "Group": "Matched_PairYear",
        "Notifications": int(matched_py), "Share_of_Total_Pct": round(matched_py / tot_all * 100, 2),
        "Import_Volume_MMT": np.nan, "Rate_per_100kt": np.nan, "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
    })
    audit_rows.append({
        "Check_Type": "Matching_Audit_PairYear",
        "Group": "Unmatched_PairYear",
        "Notifications": int(unmatched_py), "Share_of_Total_Pct": round(unmatched_py / tot_all * 100, 2),
        "Import_Volume_MMT": np.nan, "Rate_per_100kt": np.nan, "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
    })

    # Re-estimate country-pair-year Poisson (eliminating species concordance losses) with Importer FE
    py_df = tr_py.merge(rej_py.rename(columns={"Imp_ISO": "Reporter_ISO3", "Exp_ISO": "Partner_ISO3"}), on=["Reporter_ISO3", "Partner_ISO3", "Year"], how="left")
    py_df["Rejections_Count"] = py_df["Rejections_Count"].fillna(0.0)
    py_df["Extra_EU"] = (~py_df["Partner_ISO3"].isin(focal_32)).astype(float)
    py_df["Pair_ID"] = py_df["Reporter_ISO3"] + "_" + py_df["Partner_ISO3"]
    py_df["Log_Vol"] = np.log(py_df["Weight_t"])
    # Model without and with Importer FE
    for lbl, fml in [
        ("PairYear_NoImpFE", "Rejections_Count ~ Extra_EU + C(Year)"),
        ("PairYear_WithImpFE", "Rejections_Count ~ Extra_EU + C(Year) + C(Reporter_ISO3)"),
    ]:
        mod = smf.glm(fml, data=py_df, family=sm.families.Poisson(), offset=py_df["Log_Vol"]).fit(
            cov_type="cluster", cov_kwds={"groups": py_df["Pair_ID"]}
        )
        b = float(mod.params["Extra_EU"])
        se = float(mod.bse["Extra_EU"])
        p = float(mod.pvalues["Extra_EU"])
        audit_rows.append({
            "Check_Type": "Poisson_Sensitivity_PairYear",
            "Group": f"{lbl}_ExtraEU_IRR={math.exp(b):.3f}_p={p:.5f}_SE={se:.4f}",
            "Notifications": int(py_df["Rejections_Count"].sum()),
            "Share_of_Total_Pct": round(py_df["Rejections_Count"].sum() / tot_all * 100, 2),
            "Import_Volume_MMT": round(py_df["Weight_t"].sum() / 1e6, 3),
            "Rate_per_100kt": round(math.exp(b), 4),
            "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
        })

    # Also test EU-27 importers strictly vs Intra-EU-27 / EFTA / UK / Extra-EU-RoW
    py_eu27 = py_df[py_df["Reporter_ISO3"].isin(EU27_ISO)].copy()
    py_eu27["Regime"] = [regime_grp(e, y) for e, y in zip(py_eu27["Partner_ISO3"], py_eu27["Year"])]
    py_eu27["Is_NonEU_RoW"] = (py_eu27["Regime"] == "ExtraEU_RoW_ThirdCountry").astype(float)
    py_eu27["Is_EFTA"] = (py_eu27["Regime"] == "NonEU_EFTA_EEA (NOR/ISL/CHE)").astype(float)
    py_eu27["Is_TUR"] = (py_eu27["Regime"] == "Turkiye_CustomsUnion").astype(float)
    py_eu27["Is_UK_Pre21"] = (py_eu27["Regime"] == "UK_Pre2021_SingleMarket").astype(float)
    py_eu27["Is_UK_Post21"] = (py_eu27["Regime"] == "UK_Post2021_BrexitBCP").astype(float)
    mod_reg = smf.glm(
        "Rejections_Count ~ Is_NonEU_RoW + Is_EFTA + Is_TUR + Is_UK_Pre21 + Is_UK_Post21 + C(Year) + C(Reporter_ISO3)",
        data=py_eu27, family=sm.families.Poisson(), offset=py_eu27["Log_Vol"]
    ).fit(cov_type="cluster", cov_kwds={"groups": py_eu27["Pair_ID"]})
    for v in ["Is_NonEU_RoW", "Is_EFTA", "Is_TUR", "Is_UK_Pre21", "Is_UK_Post21"]:
        b, p = float(mod_reg.params[v]), float(mod_reg.pvalues[v])
        audit_rows.append({
            "Check_Type": "EU27_Importer_Regime_Poisson_vs_IntraEU27",
            "Group": f"{v}_IRR={math.exp(b):.3f}_p={p:.5f}",
            "Notifications": int(py_eu27["Rejections_Count"].sum()),
            "Share_of_Total_Pct": np.nan, "Import_Volume_MMT": round(py_eu27["Weight_t"].sum() / 1e6, 3),
            "Rate_per_100kt": round(math.exp(b), 4),
            "Residues_Rate_per_100kt": np.nan, "Microbial_Rate_per_100kt": np.nan, "Metals_Rate_per_100kt": np.nan,
        })

    df_d = pd.DataFrame(audit_rows)
    df_d.to_csv(OUT_DIR / "Table_R1_6_RASFF_Matching_and_Regime_Sensitivity.csv", index=False)
    print(df_d[["Check_Type", "Group", "Notifications", "Share_of_Total_Pct", "Import_Volume_MMT", "Rate_per_100kt"]].to_string(index=False))


# -----------------------------------------------------------------------------
# MODULE R1-E: Empirical FAO Wild-vs-Farmed Attribution & FIFO Feed Sensitivity
# -----------------------------------------------------------------------------
def module_r1_e():
    print("\n" + "=" * 80)
    print("MODULE R1-E: WILD-VS-FARMED EMPIRICAL FAO ATTRIBUTION & FIFO FEED BOUNDS")
    print("=" * 80)

    # Load Round-0 attribution logic and extra-EU imports 1990-2024
    tds = ds.dataset(DATA_DIR / "eu_species_bilateral_panel.parquet", format="parquet")
    tr = tds.to_table(
        filter=(ds.field("Year") >= 1990) & (ds.field("Year") <= 2024) & (ds.field("Trade_Flow") == "Import") & (ds.field("Is_Extra_European") == True),
        columns=["Year", "Partner_ISO3", "Species_Group", "Weight_KG"],
    ).to_pandas()
    tr["Weight_t"] = tr["Weight_KG"] / 1e3

    PURE_WILD = {
        "Cod, Hake, Pollock & Whitefish", "Bluefin Tuna & Major Tunas",
        "Herring, Sardines & Small Pelagics", "Mackerel & Horse Mackerel",
        "Squid, Cuttlefish & Octopus", "Crabs, Lobsters & Other Crustaceans",
        "Flatfish & Turbot", "Sea Cucumber, Urchins & Invertebrates",
    }
    PURE_FARMED = {
        "Pangasius, Tilapia & Freshwater Catfish", "European Seabass",
        "Gilthead Seabream", "Rainbow & Freshwater Trout",
        "Live Aquaculture Fry & Ornamental",
    }

    def r0_rule(row):
        sp, p = row["Species_Group"], str(row["Partner_ISO3"]).strip().upper()
        if sp in PURE_WILD:
            return 1.0, "Pure_Wild_Species"
        if sp in PURE_FARMED:
            return 0.0, "Pure_Farmed_Species"
        if sp == "Mussels, Oysters & Bivalves":
            return 0.05, "Assumed_Bivalve_95pct_Farmed"
        if sp == "Atlantic & Pacific Salmon":
            return (0.90, "Assumed_Salmon_PartnerRule") if p in {"USA", "RUS", "CAN"} else (0.05, "Assumed_Salmon_PartnerRule")
        if sp == "Shrimp & Prawns":
            if p in {"ARG", "GRL", "CAN"}:
                return 1.00, "Assumed_Shrimp_PartnerRule"
            if p in {"ECU", "VNM", "IND", "IDN", "BGD", "THA"}:
                return 0.00, "Assumed_Shrimp_PartnerRule"
            if p == "CHN":
                return 0.15, "Assumed_Shrimp_PartnerRule"
            return 0.30, "Assumed_Shrimp_PartnerRule"
        if sp == "Other Marine & Freshwater Finfish":
            return (0.10, "Assumed_OtherFinfish_PartnerRule") if p in {"VNM", "BGD", "IDN"} else (0.85, "Assumed_OtherFinfish_PartnerRule")
        return 0.70, "Assumed_Default"

    res_r0 = tr.apply(r0_rule, axis=1)
    tr["R0_Wild_Share"] = [x[0] for x in res_r0]
    tr["Rule_Type"] = [x[1] for x in res_r0]

    # Build empirical FAO partner x species-group wild ratio from global_capture & global_aquaculture!
    def map_isscaap(g):
        gl = str(g).lower()
        if "salmon" in gl or "trout" in gl or "smelt" in gl:
            return "Atlantic & Pacific Salmon"
        if "shrimp" in gl or "prawn" in gl:
            return "Shrimp & Prawns"
        if any(k in gl for k in ["mussel", "oyster", "clam", "scallop", "cockle", "abalone"]):
            return "Mussels, Oysters & Bivalves"
        if any(k in gl for k in ["cod", "hake", "haddock", "gadiform", "pollock"]):
            return "Cod, Hake, Pollock & Whitefish"
        if "tuna" in gl or "bonito" in gl or "billfish" in gl:
            return "Bluefin Tuna & Major Tunas"
        if any(k in gl for k in ["herring", "sardine", "anchov"]):
            return "Herring, Sardines & Small Pelagics"
        if "squid" in gl or "cuttlefish" in gl or "octopus" in gl:
            return "Squid, Cuttlefish & Octopus"
        if any(k in gl for k in ["crab", "lobster"]):
            return "Crabs, Lobsters & Other Crustaceans"
        if "flounder" in gl or "halibut" in gl or "sole" in gl:
            return "Flatfish & Turbot"
        if any(k in gl for k in ["tilapia", "carp", "barb", "catfish", "pangas", "miscellaneous freshwater"]):
            return "Pangasius, Tilapia & Freshwater Catfish"
        return "Other Marine & Freshwater Finfish"

    dfc = pd.read_parquet(FAO_RR_DIR / "global_capture.parquet", columns=["Country_ISO3", "ISSCAAP_Group", "Year", "Capture_Tonnes"])
    dfc = dfc[(dfc["Year"] >= 1990) & (dfc["Year"] <= 2024)].copy()
    dfc["Species_Group"] = dfc["ISSCAAP_Group"].map(map_isscaap)
    fc_g = dfc.groupby(["Country_ISO3", "Species_Group", "Year"])["Capture_Tonnes"].sum().reset_index()

    dfa = pd.read_parquet(FAO_RR_DIR / "global_aquaculture.parquet", columns=["Country_ISO3", "ISSCAAP_Group", "Year", "Quantity_Tonnes"])
    dfa = dfa[(dfa["Year"] >= 1990) & (dfa["Year"] <= 2024)].copy()
    dfa["Species_Group"] = dfa["ISSCAAP_Group"].map(map_isscaap)
    fa_g = dfa.groupby(["Country_ISO3", "Species_Group", "Year"])["Quantity_Tonnes"].sum().reset_index()

    f_ratio = fc_g.merge(fa_g, on=["Country_ISO3", "Species_Group", "Year"], how="outer").fillna(0.0)
    f_ratio["Tot"] = f_ratio["Capture_Tonnes"] + f_ratio["Quantity_Tonnes"]
    f_ratio["FAO_Emp_Wild_Share"] = np.where(f_ratio["Tot"] > 0, f_ratio["Capture_Tonnes"] / f_ratio["Tot"], np.nan)
    f_ratio = f_ratio.rename(columns={"Country_ISO3": "Partner_ISO3"})

    tr = tr.merge(f_ratio[["Partner_ISO3", "Species_Group", "Year", "FAO_Emp_Wild_Share"]], on=["Partner_ISO3", "Species_Group", "Year"], how="left")
    # Keep reprocessed whitefish from China/Thailand explicitly wild-attributed in empirical check too
    is_reproc_white = (tr["Partner_ISO3"].isin({"CHN", "THA"})) & (tr["Species_Group"].isin({"Cod, Hake, Pollock & Whitefish", "Bluefin Tuna & Major Tunas"}))
    tr["FAO_Emp_Wild_Share_Final"] = np.where(is_reproc_white, 1.0, tr["FAO_Emp_Wild_Share"].fillna(tr["R0_Wild_Share"]))

    # Rule-type share breakdown (2024 and 1990-2024)
    rt24 = tr[tr["Year"] == 2024].groupby("Rule_Type")["Weight_t"].sum()
    rt_tot24 = rt24.sum()
    rows = []
    for k, v in rt24.items():
        rows.append({"Metric": "Rule_Breakdown_2024", "Category": k, "Year": 2024, "Value": round(v / 1e3, 2), "Share_Pct": round(v / rt_tot24 * 100, 2), "Notes": "kt product weight"})

    # Annual wild/farmed comparison for benchmark years
    for yr in [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024]:
        s = tr[tr["Year"] == yr]
        tw = s["Weight_t"].sum()
        r0_farm_pct = (s["Weight_t"] * (1.0 - s["R0_Wild_Share"])).sum() / tw * 100.0
        fao_farm_pct = (s["Weight_t"] * (1.0 - s["FAO_Emp_Wild_Share_Final"])).sum() / tw * 100.0
        # Naive national-ratio-without-whitefish-override check
        raw_farm_pct = (s["Weight_t"] * (1.0 - s["FAO_Emp_Wild_Share"].fillna(s["R0_Wild_Share"]))).sum() / tw * 100.0
        rows.append({
            "Metric": "Farmed_Share_Comparison", "Category": "Round0_SpeciesRule", "Year": yr,
            "Value": round(tw / 1e6, 3), "Share_Pct": round(r0_farm_pct, 2), "Notes": "MMT gross extra-EU imports",
        })
        rows.append({
            "Metric": "Farmed_Share_Comparison", "Category": "FAO_Empirical_Ratio_ReprocOverride", "Year": yr,
            "Value": round(tw / 1e6, 3), "Share_Pct": round(fao_farm_pct, 2), "Notes": "Empirical FAO species-partner ratio + CHN/THA whitefish wild",
        })
        rows.append({
            "Metric": "Farmed_Share_Comparison", "Category": "FAO_Empirical_Ratio_NoOverride", "Year": yr,
            "Value": round(tw / 1e6, 3), "Share_Pct": round(raw_farm_pct, 2), "Notes": "Unadjusted empirical FAO ratio (shows reprocessing bias)",
        })

    # Embodied wild forage-fish feed demand (FIFO bounds from Majluf et al., 2024 / Naylor et al., 2021)
    # 2024 farmed extra-EU imports (~0.942 MMT product weight -> ~1.51 MMT LWE farmed)
    s24 = tr[tr["Year"] == 2024]
    farm24_by_sp = s24.assign(Farm_t=s24["Weight_t"] * (1.0 - s24["R0_Wild_Share"])).groupby("Species_Group")["Farm_t"].sum()
    # FIFO ranges (wild fish LWE per unit farmed LWE) - literature central vs high
    fifo_low = {"Atlantic & Pacific Salmon": 0.65, "Shrimp & Prawns": 0.35, "Pangasius, Tilapia & Freshwater Catfish": 0.15, "Mussels, Oysters & Bivalves": 0.0, "Other Marine & Freshwater Finfish": 0.40}
    fifo_high = {"Atlantic & Pacific Salmon": 1.30, "Shrimp & Prawns": 0.80, "Pangasius, Tilapia & Freshwater Catfish": 0.40, "Mussels, Oysters & Bivalves": 0.0, "Other Marine & Freshwater Finfish": 0.90}
    lwe_approx = {"Atlantic & Pacific Salmon": 1.41, "Shrimp & Prawns": 1.34, "Pangasius, Tilapia & Freshwater Catfish": 2.22, "Mussels, Oysters & Bivalves": 1.42, "Other Marine & Freshwater Finfish": 1.93}
    emb_low = sum(farm24_by_sp.get(sp, 0.0) * lwe_approx.get(sp, 1.5) * fifo_low.get(sp, 0.25) for sp in farm24_by_sp.index)
    emb_high = sum(farm24_by_sp.get(sp, 0.0) * lwe_approx.get(sp, 1.5) * fifo_high.get(sp, 0.60) for sp in farm24_by_sp.index)
    # Check EU extra-European fishmeal exports (2024) for upper-bound double counting
    focal_32 = EU27_ISO | EFTA_ISO | {"GBR", "TUR"}
    df_ta_fm = pd.read_parquet(FAO_RR_DIR / "trade_aggregated.parquet", columns=["Reporter_ISO3", "Trade_Flow", "Commodity_Name", "Year", "Quantity_Tonnes"])
    fm24 = df_ta_fm[(df_ta_fm["Reporter_ISO3"].isin(focal_32)) & (df_ta_fm["Year"] == 2024) & (df_ta_fm["Trade_Flow"] == "Exports") & (df_ta_fm["Commodity_Name"].str.lower().str.contains("fishmeal|flours, meals and pellets", na=False))]["Quantity_Tonnes"].sum()
    rows.append({"Metric": "Embodied_Feed_FIFO_2024", "Category": "Low_FIFO_Bound_MMT_LWE", "Year": 2024, "Value": round(emb_low / 1e6, 3), "Share_Pct": np.nan, "Notes": "Wild forage fish embodied in 2024 farmed extra-EU imports (excludes direct capture)"})
    rows.append({"Metric": "Embodied_Feed_FIFO_2024", "Category": "High_FIFO_Bound_MMT_LWE", "Year": 2024, "Value": round(emb_high / 1e6, 3), "Share_Pct": np.nan, "Notes": "Upper-bound wild forage fish embodied in 2024 farmed extra-EU imports"})
    rows.append({"Metric": "Embodied_Feed_FIFO_2024", "Category": "Gross_EU32_Fishmeal_Exports_2024_MMT_LWE", "Year": 2024, "Value": round(fm24 * 4.5 / 1e6, 3), "Share_Pct": np.nan, "Notes": "Potential feed double-counting upper bound (fishmeal x 4.5)"})

    df_e = pd.DataFrame(rows)
    df_e.to_csv(OUT_DIR / "Table_R1_7_Wild_Farmed_Attribution_and_FIFO_Sensitivity.csv", index=False)
    print(df_e.to_string(index=False))


if __name__ == "__main__":
    t_start = time.time()
    module_r1_a()
    module_r1_b()
    module_r1_c()
    module_r1_d()
    module_r1_e()
    print(f"\n[✓] ALL R1 EMPIRICAL MODULES (R1-A through R1-E) COMPLETED IN {time.time() - t_start:.1f}s.")
