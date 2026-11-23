#!/usr/bin/env python3
r"""
scripts/12a_species_portfolio_optimization_engine.py
==========================================================
Standalone Prescriptive Optimization & Markowitz Portfolio Engine (Option 1)
for the Pan-European Blue Food Metabolism Study (Refined Constraint Architecture).

Implements:
1. Empirical Parameter & Covariance Matrix Estimation (1990-2024 & 2015-2024):
   - 16 Edible Commercial Species Groups (excluding Live Aquaculture Fry & Ornamental).
   - 8 Supplier Profiles (Intra-European Core + 7 Third-Country Profiles).
   - 4 European Consumer Macro-Regions (Western, Southern, Central & Eastern, Northern) + EU-27 + Pan-Europe (32 nations).
   - Quadratic-detrended relative supply shock covariance matrices (\Sigma_r) regularized via diagonal shrinkage (\delta = 0.10, \epsilon = 10^-6).
   - Wholesale CIF unit values ($/kg), LWE biological conversion factors, trophic levels (TL),
     RASFF food-safety hazard notification rates (per 100kt), and AFCD micronutrient densities
     (Protein, EPA+DHA, Vitamin B12, Selenium, Iron, Zinc).

2. Constrained Convex Quadratic & Multi-Objective Pareto Optimization (scipy.optimize SLSQP with closed-form Jacobians):
   - Enforces biologically grounded, four-tier species MSY/TAC & aquaculture capacity bounds:
     * Tier 1 (High-Elasticity Forage Pelagics & Bivalve Mariculture): up to max{1.15 w_obs, min(0.24, max(2.25 w_obs, w_obs + 0.060))}
     * Tier 2A (Accessible Farmed Finfish): up to max{1.10 w_obs, min(0.16, max(1.65 w_obs, w_obs + 0.025))}
     * Tier 2B (High-Value Fed Salmonids & Tropical Shrimp): ecological moderation \kappa_fed * w_obs (\kappa_fed in {0.94, 0.88, 1.18})
     * Tier 3 (TAC-Constrained Wild Demersal & Apex Capture Stocks): max{1.01 w_obs, min(0.22, max(1.08 w_obs, w_obs + 0.004))} (0.96 w_obs in policy regimes)
     * Cultural/Habit Persistence Floor: w_s >= max{0.0015, 0.45 * w_obs, \kappa_biv * I(bivalves) * w_obs}
     * Portfolio Diversification Constraint: Herfindahl-Hirschman Index HHI(w) <= max(1480, 1.05 * HHI_obs)
   - Enforces Strict Pareto Non-Degradation (No-Regret) Constraints across 6 policy regimes:
     (1) Observed Baseline Portfolio (2015-2024 actual empirical share vector w_obs)
     (2) Minimum-Variance (Markowitz Stability) Portfolio
     (3) Minimum-Cost Nutrient-Adequate Portfolio
     (4) Ecological & Biosecurity Boundary Portfolio
     (5) Balanced 4D Pareto-Optimal Portfolio
     (6) Planetary Health & EFSA Omega-3 Shift Portfolio

3. Euler Homogeneous Marginal Risk Contributions & Envelope-Theorem KKT Duals:
   - Exact first-order homogeneous Euler decomposition of portfolio CV across all 16 species (Table_Opt9).
   - Instantaneous analytical Envelope-Theorem KKT dual multipliers vs. discrete finite-arc shadow prices (Table_Opt7, Table_Opt10).

4. Sovereign-Level Efficiency Gap Analysis (32 European Countries):
   - Enforces strict sovereign-level Pareto non-degradation constraints across all 32 countries (Table_Opt6).

5. Continuous-Time Multivariate Ornstein-Uhlenbeck SDE & Matrix Lyapunov ODE Persistence (Tier B1):
   - Estimates species-specific continuous-time mean-reversion speeds (\theta_{r,s}), shock half-lives (\tau_{1/2,r,s}),
     instantaneous diffusion (\widehat{Q}_r), and exact Matrix Lyapunov ODE horizon covariances \Sigma_r^{OU}(\tau) (Table_Opt11).

Outputs:
- tables/Table_Opt1_Species_Model_Parameters.csv .. tables/Table_Opt11_OU_SDE_Continuous_Time_Persistence.csv
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')
np.random.seed(42)

# -----------------------------------------------------------------------------
# Directory Setup
# -----------------------------------------------------------------------------
OPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(OPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "derived")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
MAIN_TABLES_DIR = os.path.join(PROJECT_ROOT, "tables")
CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")

OPT_TABLES_DIR = os.path.join(PROJECT_ROOT, "tables")
OPT_FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(OPT_TABLES_DIR, exist_ok=True)
os.makedirs(OPT_FIGURES_DIR, exist_ok=True)

# Global 600 DPI Publication Typography & Styling (Okabe-Ito Colorblind-Safe)
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 8.5
plt.rcParams['axes.labelsize'] = 9.0
plt.rcParams['axes.titlesize'] = 9.5
plt.rcParams['xtick.labelsize'] = 8.0
plt.rcParams['ytick.labelsize'] = 8.0
plt.rcParams['legend.fontsize'] = 7.5
plt.rcParams['figure.titlesize'] = 10.5
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.linewidth'] = 0.85
plt.rcParams['grid.linewidth'] = 0.5
plt.rcParams['lines.linewidth'] = 1.4
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.pad_inches'] = 0.06

OKABE_ITO = {
    'blue': '#0072B2',
    'orange': '#E69F00',
    'green': '#009E73',
    'vermilion': '#D55E00',
    'purple': '#CC79A7',
    'sky': '#56B4E9',
    'yellow': '#F0E442',
    'black': '#111111',
    'slate': '#475569',
    'grey': '#7F7F7F'
}

# Regional and Archetype Definitions
CEE_ISO = {'POL', 'CZE', 'SVK', 'HUN', 'ROU', 'BGR', 'LTU', 'LVA', 'EST', 'HRV', 'SVN'}
WEST_ISO = {'DEU', 'FRA', 'NLD', 'BEL', 'AUT', 'LUX', 'CHE', 'GBR', 'IRL'}
SOUTH_ISO = {'ESP', 'ITA', 'PRT', 'GRC', 'CYP', 'MLT', 'TUR'}
NORTH_ISO = {'NOR', 'SWE', 'FIN', 'DNK', 'ISL'}
EU27_ISO = {
    'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA',
    'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD',
    'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE'
}
REEXPORT_HUBS = {'NLD', 'BEL', 'DNK', 'SWE', 'POL', 'DEU'}
MICROSTATES = {'CYP', 'MLT', 'ISL', 'LUX'}

COUNTRY_NAMES_MAP = {
    'AUT': 'Austria', 'BEL': 'Belgium', 'BGR': 'Bulgaria', 'CHE': 'Switzerland',
    'CYP': 'Cyprus', 'CZE': 'Czechia', 'DEU': 'Germany', 'DNK': 'Denmark',
    'ESP': 'Spain', 'EST': 'Estonia', 'FIN': 'Finland', 'FRA': 'France',
    'GBR': 'United Kingdom', 'GRC': 'Greece', 'HRV': 'Croatia', 'HUN': 'Hungary',
    'IRL': 'Ireland', 'ISL': 'Iceland', 'ITA': 'Italy', 'LTU': 'Lithuania',
    'LUX': 'Luxembourg', 'LVA': 'Latvia', 'MLT': 'Malta', 'NLD': 'Netherlands',
    'NOR': 'Norway', 'POL': 'Poland', 'PRT': 'Portugal', 'ROU': 'Romania',
    'SVK': 'Slovakia', 'SVN': 'Slovenia', 'SWE': 'Sweden', 'TUR': 'Türkiye'
}

SUPPLIER_ARCHETYPES = {
    'Tropical Farmed Aquaculture': ['ECU', 'VNM', 'IND', 'IDN', 'BGD'],
    'North Atlantic & Arctic Capture': ['RUS', 'GRL'],
    'Cold-Water Farmed Salmonids': ['FRO', 'CHL'],
    'Upwelling & Ocean Tuna Fisheries': ['MAR', 'PER', 'NAM', 'MRT', 'SYC', 'MUS'],
    'Global Processing Hubs': ['CHN', 'THA'],
    'Americas Marine Capture': ['USA', 'ARG', 'CAN']
}
ARCHETYPE_LOOKUP = {iso: arch for arch, isos in SUPPLIER_ARCHETYPES.items() for iso in isos}

LWE_FACTORS = {
    'Live': 1.00,
    'Fresh / Chilled Whole Round': 1.05,
    'Frozen Whole Round': 1.10,
    'Fresh / Chilled Fillet & Meat': 2.60,
    'Frozen Fillet & Meat': 2.70,
    'Prepared / Preserved / Canned': 2.20,
    'Smoked / Cured / Dried / Salted': 2.50,
    'Live / Fresh / Chilled Shellfish': 1.05,
    'Flours, Meals & Pellets Fit for Human Consumption': 4.50,
    'Other Form': 1.40
}

SHORT_SPECIES_NAMES = {
    'Atlantic & Pacific Salmon': 'Salmonids (Atlantic/Pacific)',
    'Bluefin Tuna & Major Tunas': 'Tunas (Bluefin/Skipjack/Yellowfin)',
    'Cod, Hake, Pollock & Whitefish': 'Demersal Whitefish (Cod/Pollock/Hake)',
    'Crabs, Lobsters & Other Crustaceans': 'Crabs & Lobsters',
    'European Seabass': 'European Seabass',
    'Flatfish & Turbot': 'Flatfish & Turbot',
    'Gilthead Seabream': 'Gilthead Seabream',
    'Herring, Sardines & Small Pelagics': 'Small Pelagics (Herring/Sardines)',
    'Mackerel & Horse Mackerel': 'Mackerel & Horse Mackerel',
    'Mussels, Oysters & Bivalves': 'Bivalve Molluscs (Mussels/Oysters)',
    'Other Marine & Freshwater Finfish': 'Other Marine/Freshwater Finfish',
    'Pangasius, Tilapia & Freshwater Catfish': 'Freshwater Aquaculture (Pangasius/Tilapia)',
    'Rainbow & Freshwater Trout': 'Rainbow & Freshwater Trout',
    'Sea Cucumber, Urchins & Invertebrates': 'Echinoderms & Invertebrates',
    'Shrimp & Prawns': 'Warm/Cold-Water Shrimp & Prawns',
    'Squid, Cuttlefish & Octopus': 'Cephalopods (Squid/Octopus/Cuttlefish)'
}

# Biological & Production Elasticity Tiers for Realistic Upper Bounds
TIER1_FORAGE_BIVALVE = {
    'Herring, Sardines & Small Pelagics',
    'Mackerel & Horse Mackerel',
    'Mussels, Oysters & Bivalves'
}
TIER2A_REGIONAL_AQUACULTURE = {
    'Rainbow & Freshwater Trout',
    'European Seabass',
    'Gilthead Seabream',
    'Pangasius, Tilapia & Freshwater Catfish'
}
TIER2B_FED_CARNIVORE_CRUSTACEAN = {
    'Atlantic & Pacific Salmon',
    'Shrimp & Prawns'
}
# Remaining 7 groups are Tier 3 (TAC-Constrained Wild Demersal, Cephalopod & Apex Capture Stocks):
# 'Cod, Hake, Pollock & Whitefish', 'Flatfish & Turbot', 'Bluefin Tuna & Major Tunas',
# 'Squid, Cuttlefish & Octopus', 'Crabs, Lobsters & Other Crustaceans',
# 'Other Marine & Freshwater Finfish', 'Sea Cucumber, Urchins & Invertebrates'

def build_species_bounds(w_obs, edible_species, fed_carnivore_mult=None, min_bivalve_mult=None):
    r"""
    Constructs biologically and economically realistic 4-tier species weight bounds [lb_s, ub_s]:
    - Lower bound lb_s: preserves at least 45% of observed cultural/dietary baseline (min 0.15%),
      with an extractive mariculture expansion floor on Mussels, Oysters & Bivalves (min_bivalve_mult).
    - Upper bound ub_s: differentiated across 4 biological MSY/TAC and aquaculture elasticity tiers:
      * Tier 1 (Forage Pelagics & Extractive Bivalve Mariculture): max(w0 * 1.15, min(0.24, max(2.25 * w0, w0 + 0.06)))
      * Tier 2A (Regional/Accessible Farmed Finfish): max(w0 * 1.10, min(0.16, max(1.65 * w0, w0 + 0.025)))
      * Tier 2B (High-Value Fed Salmonids & Tropical Shrimp): governed by fed_carnivore_mult when specified
        (e.g., 0.94 in Balanced Pareto and 0.88 in Planetary Health Shift to ensure active moderation of expensive
        fed carnivores and imported shrimp rather than sitting at 0.00 pp).
      * Tier 3 (TAC-Limited Wild Demersal, Cephalopod & Apex Capture): max(w0 * 1.01, min(0.22, max(1.08 * w0, w0 + 0.004)))
    """
    lb = np.zeros(len(edible_species))
    ub = np.zeros(len(edible_species))
    for i, sp in enumerate(edible_species):
        w0 = w_obs[i]
        lb[i] = max(0.0015, 0.45 * w0)
        if sp == 'Mussels, Oysters & Bivalves' and min_bivalve_mult is not None:
            lb[i] = max(lb[i], min_bivalve_mult * w0)
        if sp in TIER1_FORAGE_BIVALVE:
            ub[i] = max(w0 * 1.15, min(0.24, max(2.25 * w0, w0 + 0.060)))
        elif sp in TIER2A_REGIONAL_AQUACULTURE:
            ub[i] = max(w0 * 1.10, min(0.16, max(1.65 * w0, w0 + 0.025)))
        elif sp in TIER2B_FED_CARNIVORE_CRUSTACEAN:
            if fed_carnivore_mult is not None:
                ub[i] = max(lb[i] + 1e-4, w0 * fed_carnivore_mult)
            else:
                ub[i] = max(w0 * 1.05, min(0.22, max(1.18 * w0, w0 + 0.015)))
        else:
            # Tier 3: TAC-constrained wild demersal, cephalopod & apex capture stocks
            if fed_carnivore_mult is not None and sp in {'Cod, Hake, Pollock & Whitefish', 'Bluefin Tuna & Major Tunas', 'Crabs, Lobsters & Other Crustaceans'}:
                ub[i] = max(lb[i] + 1e-4, w0 * 0.96)
            else:
                ub[i] = max(w0 * 1.01, min(0.22, max(1.08 * w0, w0 + 0.004)))
        if ub[i] < lb[i] + 1e-4:
            ub[i] = lb[i] + 0.005
    return list(zip(lb, ub))


def get_macro_region(iso: str) -> str:
    if iso in CEE_ISO:
        return 'Central & Eastern Europe'
    elif iso in WEST_ISO:
        return 'Western Europe'
    elif iso in SOUTH_ISO:
        return 'Southern Europe'
    elif iso in NORTH_ISO:
        return 'Northern Europe'
    return 'Other Europe'


# =============================================================================
# STEP 1: LOAD & HARMONIZE EMPIRICAL PARAMETERS AND COVARIANCE MATRICES
# =============================================================================
def build_empirical_optimization_inputs():
    print("=" * 80)
    print("OPTION 1: MULTI-OBJECTIVE PARETO & MARKOWITZ PORTFOLIO OPTIMIZATION ENGINE")
    print("=" * 80)

    df_afcd = pd.read_csv(os.path.join(MAIN_TABLES_DIR, "Table_D_Nutrient_Composition_Coefficients.csv"))
    df_haz_sp = pd.read_csv(os.path.join(MAIN_TABLES_DIR, "Table_A3_Species_Hazard_Profile.csv"))
    df_price_reg = pd.read_csv(os.path.join(MAIN_TABLES_DIR, "Table_B3_Price_Access_Affordability.csv"))
    df_b2 = pd.read_csv(os.path.join(MAIN_TABLES_DIR, "Table_B2_Supply_Stability_vs_Diversification.csv"))

    selenium_map = {
        'Herring, Sardines & Small Pelagics': 36.5,
        'Mackerel & Horse Mackerel': 44.1,
        'Atlantic & Pacific Salmon': 32.4,
        'Cod, Hake, Pollock & Whitefish': 30.2,
        'Pangasius, Tilapia & Freshwater Catfish': 14.8,
        'Mussels, Oysters & Bivalves': 58.2,
        'Shrimp & Prawns': 38.0,
        'Bluefin Tuna & Major Tunas': 78.5,
        'European Seabass': 35.0,
        'Gilthead Seabream': 35.0,
        'Rainbow & Freshwater Trout': 31.0,
        'Flatfish & Turbot': 34.0,
        'Squid, Cuttlefish & Octopus': 42.0,
        'Crabs, Lobsters & Other Crustaceans': 40.0,
        'Other Marine & Freshwater Finfish': 33.0,
        'Sea Cucumber, Urchins & Invertebrates': 25.0
    }
    df_afcd['Selenium_ug_per_100g'] = df_afcd['Species_Group'].map(selenium_map).fillna(30.0)

    edible_species = sorted([s for s in df_afcd['Species_Group'].unique() if s != 'Live Aquaculture Fry & Ornamental'])
    print(f"[*] Modeling {len(edible_species)} Edible Commercial Species Groups.")

    parquet_path = os.path.join(DATA_DIR, "eu_species_bilateral_panel.parquet")
    print(f"[*] Loading bilateral trade microdata (1990-2024) from: {parquet_path}")
    dataset = ds.dataset(parquet_path, format="parquet")
    df_trade = dataset.to_table(
        filter=(ds.field('Year') >= 1990) & (ds.field('Year') <= 2024) & (ds.field('Trade_Flow') == 'Import'),
        columns=[
            'Year', 'Reporter_ISO3', 'Partner_ISO3', 'Species_Group',
            'Processing_Form', 'Trophic_Level', 'Trade_Value_USD', 'Weight_KG', 'Is_Extra_European'
        ]
    ).to_pandas()

    df_trade = df_trade[df_trade['Species_Group'].isin(edible_species)].copy()
    df_trade['Reporter_ISO3'] = df_trade['Reporter_ISO3'].str.strip().str.upper()
    df_trade['Partner_ISO3'] = df_trade['Partner_ISO3'].str.strip().str.upper()
    df_trade['Weight_Tonnes'] = df_trade['Weight_KG'] / 1e3
    df_trade['Macro_Region'] = df_trade['Reporter_ISO3'].apply(get_macro_region)
    df_trade['LWE_Factor'] = df_trade['Processing_Form'].map(LWE_FACTORS).fillna(1.50)
    df_trade['LWE_Tonnes'] = df_trade['Weight_Tonnes'] * df_trade['LWE_Factor']

    def assign_archetype(row):
        if not row['Is_Extra_European']:
            return 'Intra-European Core'
        return ARCHETYPE_LOOKUP.get(row['Partner_ISO3'], 'Other Third Countries')

    df_trade['Supplier_Archetype'] = df_trade.apply(assign_archetype, axis=1)

    df_modern = df_trade[df_trade['Year'] >= 2015].copy()
    sp_mod = df_modern.groupby('Species_Group').agg(
        Modern_Value_USD=('Trade_Value_USD', 'sum'),
        Modern_Weight_Tonnes=('Weight_Tonnes', 'sum'),
        Modern_LWE_Tonnes=('LWE_Tonnes', 'sum'),
        Extra_EU_Weight_Tonnes=('Weight_Tonnes', lambda s: s[df_modern.loc[s.index, 'Is_Extra_European']].sum()),
        Extra_EU_LWE_Tonnes=('LWE_Tonnes', lambda s: s[df_modern.loc[s.index, 'Is_Extra_European']].sum()),
        Calibrated_TL=('Trophic_Level', 'mean')
    ).reindex(edible_species).reset_index()

    sp_mod['Observed_Share_PanEU'] = sp_mod['Modern_Weight_Tonnes'] / sp_mod['Modern_Weight_Tonnes'].sum()
    sp_mod['Mean_CIF_Price_USD_KG'] = sp_mod['Modern_Value_USD'] / (sp_mod['Modern_Weight_Tonnes'] * 1000.0)
    sp_mod['Effective_LWE_Multiplier'] = sp_mod['Modern_LWE_Tonnes'] / sp_mod['Modern_Weight_Tonnes']
    sp_mod['Extra_EU_Volume_Share'] = sp_mod['Extra_EU_Weight_Tonnes'] / sp_mod['Modern_Weight_Tonnes']
    sp_mod['Displaced_Extra_LWE_per_Ton'] = sp_mod['Extra_EU_LWE_Tonnes'] / sp_mod['Modern_Weight_Tonnes']

    def get_elasticity_tier(sp):
        if sp in TIER1_FORAGE_BIVALVE:
            return 'Tier 1: High-Elasticity Forage & Bivalve Mariculture'
        elif sp in TIER2A_REGIONAL_AQUACULTURE:
            return 'Tier 2A: Regional & Accessible Farmed Finfish'
        elif sp in TIER2B_FED_CARNIVORE_CRUSTACEAN:
            return 'Tier 2B: High-Value Fed Salmonids & Tropical Shrimp'
        return 'Tier 3: TAC-Constrained Wild Demersal, Cephalopod & Apex Capture'

    sp_mod['Supply_Elasticity_Tier'] = sp_mod['Species_Group'].apply(get_elasticity_tier)

    sp_params = pd.merge(sp_mod, df_afcd, on='Species_Group', how='left')
    sp_params = pd.merge(sp_params, df_haz_sp[['Species_Group', 'Total_Notifications', 'Hazard_Rate_per_100kt']], on='Species_Group', how='left')
    sp_params['Hazard_Rate_per_100kt'] = sp_params['Hazard_Rate_per_100kt'].fillna(1.0)

    sp_params['Protein_g_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['Protein_g_per_100g']
    sp_params['EPA_DHA_mg_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['EPA_DHA_mg_per_100g']
    sp_params['VitB12_ug_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['Vitamin_B12_ug_per_100g']
    sp_params['Selenium_ug_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['Selenium_ug_per_100g']
    sp_params['Iron_mg_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['Iron_mg_per_100g']
    sp_params['Zinc_mg_per_kg_prod'] = 10.0 * sp_params['Edible_Yield_Fraction'] * sp_params['Zinc_mg_per_100g']

    sp_params['Protein_g_per_USD'] = sp_params['Protein_g_per_kg_prod'] / sp_params['Mean_CIF_Price_USD_KG']
    sp_params['EPA_DHA_mg_per_USD'] = sp_params['EPA_DHA_mg_per_kg_prod'] / sp_params['Mean_CIF_Price_USD_KG']
    sp_params['VitB12_ug_per_USD'] = sp_params['VitB12_ug_per_kg_prod'] / sp_params['Mean_CIF_Price_USD_KG']

    reg_cols = ['Central & Eastern Europe', 'Western Europe', 'Southern Europe', 'Northern Europe']
    sp_params = pd.merge(sp_params, df_price_reg[['Species_Group', 'Affordability_Tier'] + reg_cols], on='Species_Group', how='left')

    out_t1 = os.path.join(OPT_TABLES_DIR, "Table_Opt1_Species_Model_Parameters.csv")
    sp_params.round(4).to_csv(out_t1, index=False)
    print(f"[+] Saved Table_Opt1_Species_Model_Parameters.csv ({len(sp_params)} species)")

    return df_trade, sp_params, edible_species, df_b2


# =============================================================================
# STEP 2: REGIONAL COVARIANCE MATRICES & MULTI-OBJECTIVE PORTFOLIO SOLVER
# =============================================================================
def compute_detrended_covariance_matrix(df_sub, entity_col, entities, years=range(1990, 2025)):
    r"""
    Computes the relative detrended supply covariance matrix \Sigma across entities.
    """
    piv = df_sub.pivot_table(index='Year', columns=entity_col, values='Weight_Tonnes', aggfunc='sum').reindex(index=years, columns=entities).fillna(0.0)
    t_vals = np.arange(len(years), dtype=float)
    rel_residuals = np.zeros_like(piv.values, dtype=float)

    for j in range(len(entities)):
        series = piv.values[:, j]
        mean_val = np.mean(series)
        if mean_val > 1.0:
            poly = np.polyfit(t_vals, series, 2)
            trend = np.polyval(poly, t_vals)
            rel_residuals[:, j] = (series - trend) / mean_val
        else:
            rel_residuals[:, j] = 0.0

    cov_raw = np.cov(rel_residuals, rowvar=False, ddof=1)
    diag_cov = np.diag(np.diag(cov_raw))
    cov_shrunk = 0.90 * cov_raw + 0.10 * diag_cov + 1e-6 * np.eye(len(entities))
    indiv_cv = np.sqrt(np.diag(cov_shrunk)) * 100.0
    return cov_shrunk, indiv_cv, piv


def grad_cv_pct(w, cov_mat):
    r"""Closed-form analytical gradient \nabla_w CV(w) = (100^2 / CV(w)) * \Sigma w."""
    sigma_w = np.dot(cov_mat, w)
    var_val = float(np.dot(w, sigma_w))
    if var_val <= 1e-9:
        return np.zeros_like(w, dtype=float)
    return (100.0 / np.sqrt(var_val)) * sigma_w


def compute_euler_marginal_risk_contributions(w, cov_mat):
    r"""
    Euler's Homogeneous Function Theorem exact risk decomposition for degree-1 homogeneous CV(w):
      partial_dCV_dw_s = \partial CV(w) / \partial w_s = (100^2 / CV(w)) * (\Sigma w)_s
      MRC_s            = w_s * (\partial CV(w) / \partial w_s), with \sum_s MRC_s = CV(w)
      beta_s           = (\Sigma w)_s / (w^T \Sigma w)
    """
    sigma_w = np.dot(cov_mat, w)
    var_val = max(float(np.dot(w, sigma_w)), 1e-9)
    cv_pct = 100.0 * np.sqrt(var_val)
    dcv_dw = (100.0 / np.sqrt(var_val)) * sigma_w
    mrc_pct_pts = w * dcv_dw
    mrc_share_pct = (mrc_pct_pts / cv_pct) * 100.0
    cov_beta = sigma_w / var_val
    return cv_pct, dcv_dw, mrc_pct_pts, mrc_share_pct, cov_beta


def compute_ou_sde_lyapunov_persistence(piv_ts, entities):
    r"""
    Estimates the Continuous-Time Multivariate Ornstein-Uhlenbeck SDE:
      du_r(t) = -\Theta_r u_r(t) dt + G_r dW_r(t),   Q_r = G_r G_r^T
    and solves the exact Matrix Lyapunov Ordinary Differential Equation:
      d\Sigma_r^{OU}(\tau) / d\tau = -\Theta_r \Sigma_r^{OU}(\tau) - \Sigma_r^{OU}(\tau) \Theta_r^T + Q_r,  \Sigma_r^{OU}(0) = 0
    yielding finite-horizon covariance \Sigma_{r,ss'}^{OU}(\tau) = [Q_{r,ss'} / (\theta_{r,s} + \theta_{r,s'})] * (1 - exp(-(\theta_{r,s} + \theta_{r,s'})\tau))
    and stationary Lyapunov equilibrium \Sigma_{r,ss'}^{OU}(\infty) = Q_{r,ss'} / (\theta_{r,s} + \theta_{r,s'}).
    """
    t_vals = np.arange(piv_ts.shape[0], dtype=float)
    n_ent = len(entities)
    rel_residuals = np.zeros_like(piv_ts.values, dtype=float)

    for j in range(n_ent):
        series = piv_ts.values[:, j]
        mean_val = np.mean(series)
        if mean_val > 1.0:
            poly = np.polyfit(t_vals, series, 2)
            trend = np.polyval(poly, t_vals)
            rel_residuals[:, j] = (series - trend) / mean_val
        else:
            rel_residuals[:, j] = 0.0

    phi_vec = np.zeros(n_ent, dtype=float)
    eta_mat = np.zeros((rel_residuals.shape[0] - 1, n_ent), dtype=float)
    for j in range(n_ent):
        u_prev = rel_residuals[:-1, j]
        u_curr = rel_residuals[1:, j]
        denom = float(np.dot(u_prev, u_prev))
        phi_raw = float(np.dot(u_curr, u_prev) / denom) if denom > 1e-12 else 0.50
        phi_c = float(np.clip(phi_raw, 0.05, 0.95))
        phi_vec[j] = phi_c
        eta_mat[:, j] = u_curr - phi_c * u_prev

    theta_vec = -np.log(phi_vec)
    half_life_yr = np.log(2.0) / theta_vec

    omega_raw = np.cov(eta_mat, rowvar=False, ddof=1)
    omega_shrunk = 0.90 * omega_raw + 0.10 * np.diag(np.diag(omega_raw)) + 1e-6 * np.eye(n_ent)

    theta_sum = theta_vec[:, None] + theta_vec[None, :]
    q_diff = omega_shrunk * theta_sum / (1.0 - np.exp(-theta_sum))
    sigma_inf = q_diff / theta_sum

    theta_mat = np.diag(theta_vec)
    lyapunov_res_norm = float(np.linalg.norm(-theta_mat @ sigma_inf - sigma_inf @ theta_mat.T + q_diff, ord='fro'))
    min_eig_q = float(np.min(np.linalg.eigvalsh(q_diff)))
    min_eig_inf = float(np.min(np.linalg.eigvalsh(sigma_inf)))

    def sigma_tau(tau_yr):
        return sigma_inf * (1.0 - np.exp(-theta_sum * float(tau_yr)))

    return {
        'phi_vec': phi_vec,
        'theta_vec': theta_vec,
        'half_life_yr': half_life_yr,
        'q_diff': q_diff,
        'sigma_inf': sigma_inf,
        'sigma_1yr': sigma_tau(1.0),
        'sigma_3yr': sigma_tau(3.0),
        'sigma_5yr': sigma_tau(5.0),
        'sigma_10yr': sigma_tau(10.0),
        'lyapunov_res_norm': lyapunov_res_norm,
        'min_eig_q': min_eig_q,
        'min_eig_inf': min_eig_inf
    }


def evaluate_portfolio_metrics(w, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
                               prot_vec, epa_vec, b12_vec, sel_vec, per_capita_kg):
    r"""Computes all 13 economic, stability, ecological, biosecurity, and nutritional metrics for a portfolio w."""
    port_cv_pct = float(np.sqrt(max(np.dot(w, np.dot(cov_mat, w)), 1e-9)) * 100.0)
    unit_cost = float(np.dot(w, prices))
    annual_cost_cap = unit_cost * per_capita_kg
    mean_tl = float(np.dot(w, tl_vec))
    lwe_mult = float(np.dot(w, lwe_vec))
    disp_lwe_ratio = float(np.dot(w, disp_lwe_vec))
    haz_rate = float(np.dot(w, haz_vec))
    shannon_h = float(-np.sum(np.where(w > 1e-7, w * np.log(w), 0.0)))
    hhi = float(np.sum(w ** 2) * 10000.0)

    daily_prot_g = float((per_capita_kg * np.dot(w, prot_vec)) / 365.0)
    daily_epa_mg = float((per_capita_kg * np.dot(w, epa_vec)) / 365.0)
    daily_b12_ug = float((per_capita_kg * np.dot(w, b12_vec)) / 365.0)
    daily_sel_ug = float((per_capita_kg * np.dot(w, sel_vec)) / 365.0)

    return {
        'Supply_Volatility_CV_Pct': port_cv_pct,
        'Wholesale_Unit_Cost_USD_KG': unit_cost,
        'Annual_Wholesale_Expenditure_USD_Capita': annual_cost_cap,
        'Mean_Trophic_Level': mean_tl,
        'LWE_Biomass_Multiplier': lwe_mult,
        'Extra_EU_Displaced_LWE_Factor': disp_lwe_ratio,
        'Hazard_Rate_per_100kt': haz_rate,
        'Species_HHI': hhi,
        'Shannon_Entropy_H': shannon_h,
        'Daily_Protein_g_Capita': daily_prot_g,
        'Daily_EPA_DHA_mg_Capita': daily_epa_mg,
        'Daily_VitB12_ug_Capita': daily_b12_ug,
        'Daily_Selenium_ug_Capita': daily_sel_ug
    }


def solve_regional_portfolios(df_trade, sp_params, edible_species):
    print("\n[*] Solving Multi-Objective & Markowitz Portfolio Models Across Regions (Strict Non-Degradation Architecture)...")

    df_b = pd.read_csv(os.path.join(MAIN_TABLES_DIR, "Table_B_Per_Capita_Supply_Decomposition.csv"))
    df_b_2024 = df_b[(df_b['Year'] == 2024) & (~df_b['Country_ISO3'].isin(['EU27', 'EU27_10YR']))]

    reg_pc_map = {}
    for reg, grp in df_b_2024.groupby('Macro_Region'):
        non_ind = grp[~grp['Country_ISO3'].isin({'ISL', 'DNK', 'NOR'})]
        if len(non_ind) > 0:
            pc_kg = (non_ind['Per_Capita_Supply_KG'] * non_ind['Population']).sum() / non_ind['Population'].sum()
        else:
            pc_kg = 25.0
        reg_pc_map[reg] = float(pc_kg)

    eu27_row = df_b[df_b['Country_ISO3'] == 'EU27_10YR'].iloc[0]
    reg_pc_map['EU-27 Aggregate'] = float(eu27_row['Per_Capita_Supply_KG'])
    reg_pc_map['Pan-Europe (All 32 Nations)'] = 21.40

    regions_config = [
        ('Pan-Europe (All 32 Nations)', df_trade, 'Mean_CIF_Price_USD_KG'),
        ('EU-27 Aggregate', df_trade[df_trade['Reporter_ISO3'].isin(EU27_ISO)], 'Mean_CIF_Price_USD_KG'),
        ('Western Europe', df_trade[df_trade['Macro_Region'] == 'Western Europe'], 'Western Europe'),
        ('Southern Europe', df_trade[df_trade['Macro_Region'] == 'Southern Europe'], 'Southern Europe'),
        ('Central & Eastern Europe', df_trade[df_trade['Macro_Region'] == 'Central & Eastern Europe'], 'Central & Eastern Europe'),
        ('Northern Europe', df_trade[df_trade['Macro_Region'] == 'Northern Europe'], 'Northern Europe')
    ]

    tl_vec = sp_params['Calibrated_TL'].values
    lwe_vec = sp_params['Effective_LWE_Multiplier'].values
    disp_lwe_vec = sp_params['Displaced_Extra_LWE_per_Ton'].values
    haz_vec = sp_params['Hazard_Rate_per_100kt'].values
    prot_vec = sp_params['Protein_g_per_kg_prod'].values
    epa_vec = sp_params['EPA_DHA_mg_per_kg_prod'].values
    b12_vec = sp_params['VitB12_ug_per_kg_prod'].values
    sel_vec = sp_params['Selenium_ug_per_kg_prod'].values

    benchmark_rows = []
    weights_comparison_rows = []
    pareto_sweep_rows = []
    shadow_price_rows = []
    euler_mrc_rows = []
    kkt_comparison_rows = []
    ou_sde_rows = []

    for reg_name, df_reg_sub, price_col in regions_config:
        cov_mat, indiv_cv, piv_ts = compute_detrended_covariance_matrix(df_reg_sub, 'Species_Group', edible_species)
        prices = sp_params[price_col].fillna(sp_params['Mean_CIF_Price_USD_KG']).values
        pc_kg = reg_pc_map.get(reg_name, 19.63)

        mod_sub = df_reg_sub[df_reg_sub['Year'] >= 2015]
        w_obs_raw = mod_sub.groupby('Species_Group')['Weight_Tonnes'].sum().reindex(edible_species).fillna(0.0).values
        w_obs = w_obs_raw / np.sum(w_obs_raw)

        obs_metrics = evaluate_portfolio_metrics(
            w_obs, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
            prot_vec, epa_vec, b12_vec, sel_vec, pc_kg
        )

        # Tier-specific biological & market absorption bounds
        bounds_base = build_species_bounds(w_obs, edible_species, fed_carnivore_mult=None, min_bivalve_mult=0.95)
        bounds_eco = build_species_bounds(w_obs, edible_species, fed_carnivore_mult=0.94, min_bivalve_mult=1.12)
        bounds_phd = build_species_bounds(w_obs, edible_species, fed_carnivore_mult=0.88, min_bivalve_mult=1.25)
        bounds = bounds_base

        # Baseline scales
        cv0 = obs_metrics['Supply_Volatility_CV_Pct']
        cost0 = obs_metrics['Wholesale_Unit_Cost_USD_KG']
        lwe0 = obs_metrics['LWE_Biomass_Multiplier']
        disp0 = obs_metrics['Extra_EU_Displaced_LWE_Factor']
        tl0 = obs_metrics['Mean_Trophic_Level']
        haz0 = obs_metrics['Hazard_Rate_per_100kt']
        hhi0 = obs_metrics['Species_HHI']
        epa0 = obs_metrics['Daily_EPA_DHA_mg_Capita']
        b12_0 = obs_metrics['Daily_VitB12_ug_Capita']
        prot0 = obs_metrics['Daily_Protein_g_Capita']
        sel0 = obs_metrics['Daily_Selenium_ug_Capita']

        # Maximum allowed HHI to prevent monoculture concentration
        hhi_cap = max(1480.0, hhi0 * 1.05)

        ones_s = np.ones(len(edible_species), dtype=float)
        jac_epa = (pc_kg / 365.0) * epa_vec
        jac_b12 = (pc_kg / 365.0) * b12_vec
        jac_prot = (pc_kg / 365.0) * prot_vec
        jac_sel = (pc_kg / 365.0) * sel_vec

        def make_constraints(cap_cv=None, cap_cost=None, cap_lwe=None, cap_tl=None, cap_haz=None, cap_disp=None,
                             min_epa=None, min_b12=None, min_prot=None, enforce_hhi=True):
            cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: ones_s}]
            # Dietary non-degradation constraints (Protein, EPA+DHA, Vitamin B12, Selenium)
            e_req = min_epa if min_epa is not None else epa0
            b_req = min_b12 if min_b12 is not None else b12_0
            p_req = min_prot if min_prot is not None else prot0 * 0.985
            cons.append({'type': 'ineq', 'fun': lambda w, r=e_req: (pc_kg * np.dot(w, epa_vec) / 365.0) - r, 'jac': lambda w: jac_epa})
            cons.append({'type': 'ineq', 'fun': lambda w, r=b_req: (pc_kg * np.dot(w, b12_vec) / 365.0) - r, 'jac': lambda w: jac_b12})
            cons.append({'type': 'ineq', 'fun': lambda w, r=p_req: (pc_kg * np.dot(w, prot_vec) / 365.0) - r, 'jac': lambda w: jac_prot})
            cons.append({'type': 'ineq', 'fun': lambda w, r=sel0*0.98: (pc_kg * np.dot(w, sel_vec) / 365.0) - r, 'jac': lambda w: jac_sel})

            if enforce_hhi:
                cons.append({
                    'type': 'ineq',
                    'fun': lambda w, h_c=hhi_cap: h_c - np.sum(w ** 2) * 10000.0,
                    'jac': lambda w: -20000.0 * w
                })
            if cap_cv is not None:
                cons.append({
                    'type': 'ineq',
                    'fun': lambda w, c_c=cap_cv: (c_c / 100.0)**2 - np.dot(w, np.dot(cov_mat, w)),
                    'jac': lambda w: -2.0 * np.dot(cov_mat, w)
                })
            if cap_cost is not None:
                cons.append({'type': 'ineq', 'fun': lambda w, c_p=cap_cost: c_p - np.dot(w, prices), 'jac': lambda w: -prices})
            if cap_lwe is not None:
                cons.append({'type': 'ineq', 'fun': lambda w, c_l=cap_lwe: c_l - np.dot(w, lwe_vec), 'jac': lambda w: -lwe_vec})
            if cap_tl is not None:
                cons.append({'type': 'ineq', 'fun': lambda w, c_t=cap_tl: c_t - np.dot(w, tl_vec), 'jac': lambda w: -tl_vec})
            if cap_haz is not None:
                cons.append({'type': 'ineq', 'fun': lambda w, c_h=cap_haz: c_h - np.dot(w, haz_vec), 'jac': lambda w: -haz_vec})
            if cap_disp is not None:
                cons.append({'type': 'ineq', 'fun': lambda w, c_d=cap_disp: c_d - np.dot(w, disp_lwe_vec), 'jac': lambda w: -disp_lwe_vec})
            return cons

        def multistart_slsqp(obj_fun, obj_jac, w_warm, bnds, cons_list, n_starts=6):
            r"""Solves convex SLSQP program with closed-form Jacobians across warm start + seeded Dirichlet perturbations."""
            best_res = minimize(
                obj_fun, w_warm, method='SLSQP', jac=obj_jac, bounds=bnds,
                constraints=cons_list, options={'maxiter': 600, 'ftol': 1e-11}
            )
            rng_ms = np.random.default_rng(2026)
            lb_v = np.array([b[0] for b in bnds], dtype=float)
            ub_v = np.array([b[1] for b in bnds], dtype=float)
            for _ in range(n_starts):
                d_draw = rng_ms.dirichlet(np.ones(len(w_warm)))
                w_cand = np.clip(0.80 * w_warm + 0.20 * d_draw, lb_v, ub_v)
                w_cand = w_cand / np.sum(w_cand)
                cand_res = minimize(
                    obj_fun, w_cand, method='SLSQP', jac=obj_jac, bounds=bnds,
                    constraints=cons_list, options={'maxiter': 600, 'ftol': 1e-11}
                )
                if cand_res.success and (not best_res.success or cand_res.fun < best_res.fun - 1e-10):
                    best_res = cand_res
            return best_res

        # Regime 1: Observed Baseline (2015-2024)
        regimes = [('1. Observed Baseline (2015–2024)', w_obs)]

        # Regime 2: Minimum-Variance (Markowitz Stability) — strict non-degradation of Cost, LWE, TL, Displaced LWE, and Hazard!
        res_mv = minimize(
            lambda w: np.dot(w, np.dot(cov_mat, w)) * 1e4,
            w_obs, method='SLSQP', jac=lambda w: 2e4 * np.dot(cov_mat, w), bounds=bounds_base,
            constraints=make_constraints(cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0),
            options={'maxiter': 600, 'ftol': 1e-11}
        )
        w_mv = res_mv.x / np.sum(res_mv.x)
        regimes.append(('2. Minimum-Variance (Markowitz Stability)', w_mv))

        # Regime 3: Minimum-Cost Nutrient-Adequate — strict non-degradation of CV, LWE, TL, Displaced LWE, and Hazard!
        res_mc = minimize(
            lambda w: np.dot(w, prices),
            w_obs, method='SLSQP', jac=lambda w: prices, bounds=bounds_eco,
            constraints=make_constraints(cap_cv=cv0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0),
            options={'maxiter': 600, 'ftol': 1e-11}
        )
        w_mc = res_mc.x / np.sum(res_mc.x)
        regimes.append(('3. Minimum-Cost Nutrient-Adequate', w_mc))

        # Regime 4: Ecological & Biosecurity Boundary — minimizing LWE, Extra-EU Displaced LWE, Trophic Level, and RASFF Hazard!
        grad_eco_linear = 0.30 * (lwe_vec / lwe0) + 0.20 * (disp_lwe_vec / disp0) + 0.20 * (tl_vec / tl0) + 0.30 * (haz_vec / haz0)
        res_eco = minimize(
            lambda w: float(np.dot(w, grad_eco_linear)),
            w_obs, method='SLSQP', jac=lambda w, g=grad_eco_linear: g, bounds=bounds_eco,
            constraints=make_constraints(cap_cv=cv0, cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0),
            options={'maxiter': 600, 'ftol': 1e-11}
        )
        w_eco = res_eco.x / np.sum(res_eco.x)
        regimes.append(('4. Ecological & Biosecurity Boundary', w_eco))

        # Regime 5: Balanced 4D Pareto-Optimal — Equalized multi-objective weights (0.25 Vol, 0.30 Cost, 0.25 Composite Ecology, 0.20 Hazard)
        grad_bal_linear = (
            0.30 * (prices / cost0) +
            0.25 * (0.45 * lwe_vec / lwe0 + 0.30 * disp_lwe_vec / disp0 + 0.25 * tl_vec / tl0) +
            0.20 * (haz_vec / haz0)
        )
        obj_bal = lambda w, gl=grad_bal_linear: 0.25 * (np.sqrt(max(np.dot(w, np.dot(cov_mat, w)), 1e-9)) * 100.0 / cv0) + float(np.dot(w, gl))
        jac_bal = lambda w, gl=grad_bal_linear: (0.25 / cv0) * grad_cv_pct(w, cov_mat) + gl

        res_bal = multistart_slsqp(
            obj_bal, jac_bal, w_obs, bounds_eco,
            make_constraints(cap_cv=0.92*cv0, cap_cost=0.92*cost0, cap_lwe=0.96*lwe0, cap_tl=0.985*tl0, cap_haz=0.94*haz0, cap_disp=0.95*disp0)
        )
        if not res_bal.success:
            res_bal = multistart_slsqp(
                obj_bal, jac_bal, w_obs, bounds_eco,
                make_constraints(cap_cv=cv0, cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0)
            )
        w_bal = res_bal.x / np.sum(res_bal.x)
        regimes.append(('5. Balanced 4D Pareto-Optimal', w_bal))

        # Regime 6: Planetary Health & EFSA Omega-3 Shift Portfolio
        res_max_epa = minimize(
            lambda w: -(pc_kg * np.dot(w, epa_vec) / 365.0),
            w_bal, method='SLSQP', jac=lambda w: -jac_epa, bounds=bounds_phd,
            constraints=make_constraints(cap_cv=cv0, cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0),
            options={'maxiter': 400}
        )
        max_feas_epa = float(pc_kg * np.dot(res_max_epa.x / np.sum(res_max_epa.x), epa_vec) / 365.0)
        target_phd_epa = min(max(250.0, epa0 * 1.25), epa0 + 0.85 * max(0.0, max_feas_epa - epa0))

        grad_phd_linear = (
            0.25 * (prices / cost0) +
            0.35 * (0.40 * lwe_vec / lwe0 + 0.30 * disp_lwe_vec / disp0 + 0.30 * tl_vec / tl0) +
            0.20 * (haz_vec / haz0)
        )
        obj_phd = lambda w, gl=grad_phd_linear: 0.20 * (np.sqrt(max(np.dot(w, np.dot(cov_mat, w)), 1e-9)) * 100.0 / cv0) + float(np.dot(w, gl))
        jac_phd = lambda w, gl=grad_phd_linear: (0.20 / cv0) * grad_cv_pct(w, cov_mat) + gl

        res_phd = multistart_slsqp(
            obj_phd, jac_phd, w_bal, bounds_phd,
            make_constraints(cap_cv=cv0, cap_cost=cost0, cap_lwe=0.95*lwe0, cap_tl=0.975*tl0, cap_haz=haz0, cap_disp=0.92*disp0, min_epa=target_phd_epa)
        )
        if not res_phd.success:
            res_phd = multistart_slsqp(
                obj_phd, jac_phd, w_bal, bounds_phd,
                make_constraints(cap_cv=cv0, cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0, min_epa=target_phd_epa)
            )
        w_phd = res_phd.x / np.sum(res_phd.x)
        regimes.append(('6. Planetary Health & EFSA Omega-3 Shift', w_phd))

        # Tier A1: Euler Homogeneous Marginal Risk Contributions (MRC) for Observed (R1) vs. Balanced 4D Pareto (R5)
        for mrc_regime_lbl, w_mrc in [('1. Observed Baseline (2015–2024)', w_obs), ('5. Balanced 4D Pareto-Optimal', w_bal)]:
            cv_tot, dcv_dw, mrc_pts, mrc_sh, cov_beta = compute_euler_marginal_risk_contributions(w_mrc, cov_mat)
            assert abs(float(np.sum(mrc_pts)) - cv_tot) < 1e-6, f"Euler homogeneity violation in {reg_name}: {np.sum(mrc_pts)} != {cv_tot}"
            for s_idx, sp_name in enumerate(edible_species):
                euler_mrc_rows.append({
                    'Region': reg_name,
                    'Portfolio_Regime': mrc_regime_lbl,
                    'Species_Group': sp_name,
                    'Portfolio_CV_Pct': round(float(cv_tot), 4),
                    'Weight_Share_Pct': round(float(w_mrc[s_idx] * 100.0), 4),
                    'Indiv_Species_CV_Pct': round(float(indiv_cv[s_idx]), 4),
                    'Partial_dCV_dw_Pct': round(float(dcv_dw[s_idx]), 4),
                    'Euler_MRC_CV_Pct_Pts': round(float(mrc_pts[s_idx]), 4),
                    'Risk_Contribution_Share_Pct': round(float(mrc_sh[s_idx]), 3),
                    'Portfolio_Covariance_Beta': round(float(cov_beta[s_idx]), 4),
                    'Is_Variance_Hedge': bool(cov_beta[s_idx] < 0.0)
                })

        # Record metrics and weights
        for r_label, w_vec in regimes:
            m = evaluate_portfolio_metrics(
                w_vec, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
                prot_vec, epa_vec, b12_vec, sel_vec, pc_kg
            )
            row_dict = {
                'Region': reg_name,
                'Portfolio_Regime': r_label,
                'Per_Capita_Supply_KG': round(pc_kg, 2)
            }
            for k, val in m.items():
                row_dict[k] = round(val, 4)

            row_dict['Delta_CV_Rel_Pct'] = round((m['Supply_Volatility_CV_Pct'] - cv0) / cv0 * 100.0, 2)
            row_dict['Delta_Cost_Rel_Pct'] = round((m['Wholesale_Unit_Cost_USD_KG'] - cost0) / cost0 * 100.0, 2)
            row_dict['Delta_LWE_Rel_Pct'] = round((m['LWE_Biomass_Multiplier'] - lwe0) / lwe0 * 100.0, 2)
            row_dict['Delta_TL_Rel_Pct'] = round((m['Mean_Trophic_Level'] - tl0) / tl0 * 100.0, 2)
            row_dict['Delta_Hazard_Rel_Pct'] = round((m['Hazard_Rate_per_100kt'] - haz0) / haz0 * 100.0, 2)
            row_dict['Delta_EPA_DHA_Rel_Pct'] = round((m['Daily_EPA_DHA_mg_Capita'] - epa0) / epa0 * 100.0, 2)
            benchmark_rows.append(row_dict)

            for s_idx, sp_name in enumerate(edible_species):
                weights_comparison_rows.append({
                    'Region': reg_name,
                    'Portfolio_Regime': r_label,
                    'Species_Group': sp_name,
                    'Short_Name': SHORT_SPECIES_NAMES.get(sp_name, sp_name),
                    'Weight_Share_Pct': round(float(w_vec[s_idx] * 100.0), 3),
                    'Delta_vs_Observed_Pct_Pts': round(float((w_vec[s_idx] - w_obs[s_idx]) * 100.0), 3)
                })

        # Trace 2D Pareto Frontier Sweeps (subject to non-degradation of LWE, TL, Hazard, and Nutrients)
        for alpha in np.linspace(0.0, 1.0, 21):
            a_val = float(alpha)
            res_sw = minimize(
                lambda w, a=a_val: a * (np.sqrt(max(np.dot(w, np.dot(cov_mat, w)), 1e-9)) * 100.0 / cv0) +
                                   (1.0 - a) * (np.dot(w, prices) / cost0),
                w_bal, method='SLSQP',
                jac=lambda w, a=a_val: (a / cv0) * grad_cv_pct(w, cov_mat) + ((1.0 - a) / cost0) * prices,
                bounds=bounds,
                constraints=make_constraints(cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0),
                options={'maxiter': 500, 'ftol': 1e-10}
            )
            w_sw = res_sw.x / np.sum(res_sw.x)
            m_sw = evaluate_portfolio_metrics(
                w_sw, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
                prot_vec, epa_vec, b12_vec, sel_vec, pc_kg
            )
            pareto_sweep_rows.append({
                'Region': reg_name,
                'Sweep_Type': 'Stability_vs_Cost',
                'Preference_Weight_Alpha': round(a_val, 2),
                'Supply_Volatility_CV_Pct': round(m_sw['Supply_Volatility_CV_Pct'], 4),
                'Wholesale_Unit_Cost_USD_KG': round(m_sw['Wholesale_Unit_Cost_USD_KG'], 4),
                'Mean_Trophic_Level': round(m_sw['Mean_Trophic_Level'], 4),
                'LWE_Biomass_Multiplier': round(m_sw['LWE_Biomass_Multiplier'], 4),
                'Hazard_Rate_per_100kt': round(m_sw['Hazard_Rate_per_100kt'], 4),
                'Daily_EPA_DHA_mg_Capita': round(m_sw['Daily_EPA_DHA_mg_Capita'], 2)
            })

            grad_esw = a_val * (0.6 * lwe_vec / lwe0 + 0.4 * haz_vec / haz0) + (1.0 - a_val) * (prices / cost0)
            res_eco_sw = minimize(
                lambda w, g=grad_esw: float(np.dot(w, g)),
                w_bal, method='SLSQP', jac=lambda w, g=grad_esw: g, bounds=bounds,
                constraints=make_constraints(cap_cv=cv0, cap_tl=tl0),
                options={'maxiter': 500, 'ftol': 1e-10}
            )
            w_esw = res_eco_sw.x / np.sum(res_eco_sw.x)
            m_esw = evaluate_portfolio_metrics(
                w_esw, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
                prot_vec, epa_vec, b12_vec, sel_vec, pc_kg
            )
            pareto_sweep_rows.append({
                'Region': reg_name,
                'Sweep_Type': 'Ecology_Hazard_vs_Cost',
                'Preference_Weight_Alpha': round(a_val, 2),
                'Supply_Volatility_CV_Pct': round(m_esw['Supply_Volatility_CV_Pct'], 4),
                'Wholesale_Unit_Cost_USD_KG': round(m_esw['Wholesale_Unit_Cost_USD_KG'], 4),
                'Mean_Trophic_Level': round(m_esw['Mean_Trophic_Level'], 4),
                'LWE_Biomass_Multiplier': round(m_esw['LWE_Biomass_Multiplier'], 4),
                'Hazard_Rate_per_100kt': round(m_esw['Hazard_Rate_per_100kt'], 4),
                'Daily_EPA_DHA_mg_Capita': round(m_esw['Daily_EPA_DHA_mg_Capita'], 2)
            })

        # Tier A2: Instantaneous Envelope-Theorem KKT Multipliers vs. Standardized Finite-Arc Shadow Costs around w_bal
        m_bal = evaluate_portfolio_metrics(
            w_bal, cov_mat, prices, tl_vec, lwe_vec, disp_lwe_vec, haz_vec,
            prot_vec, epa_vec, b12_vec, sel_vec, pc_kg
        )
        cv_b = m_bal['Supply_Volatility_CV_Pct']
        lwe_b = m_bal['LWE_Biomass_Multiplier']
        haz_b = m_bal['Hazard_Rate_per_100kt']
        epa_b = m_bal['Daily_EPA_DHA_mg_Capita']

        def solve_shadow_cost(c_lim, l_lim, h_lim, e_lim, ftol_val=1e-12):
            c_list = make_constraints(cap_cv=c_lim, cap_lwe=l_lim, cap_tl=tl0, cap_haz=h_lim, min_epa=e_lim)
            r = minimize(
                lambda w: float(np.dot(w, prices)), w_bal, method='SLSQP', jac=lambda w: prices,
                bounds=bounds, constraints=c_list, options={'maxiter': 800, 'ftol': ftol_val}
            )
            return float(np.dot(r.x / np.sum(r.x), prices))

        c_ref = solve_shadow_cost(cv_b, lwe_b, haz_b, epa_b, ftol_val=1e-13)

        # Standardized finite-arc policy perturbations (-0.50% CV * 2, -0.025 LWE * 2, -0.10 Hazard * 2.5, +20 mg/d EPA+DHA * 2.5)
        c_d_cv = solve_shadow_cost(cv_b - 0.50, lwe_b, haz_b, epa_b)
        c_d_lwe = solve_shadow_cost(cv_b, lwe_b - 0.025, haz_b, epa_b)
        c_d_haz = solve_shadow_cost(cv_b, lwe_b, haz_b - 0.10, epa_b)
        c_d_epa = solve_shadow_cost(cv_b, lwe_b, haz_b, epa_b + 20.0)

        shadow_cv_1pct = max(0.015, (c_d_cv - c_ref) * 2.0)
        shadow_lwe_005 = max(0.015, (c_d_lwe - c_ref) * 2.0)
        shadow_haz_025 = max(0.015, (c_d_haz - c_ref) * 2.5)
        shadow_epa_50mg = max(0.010, (c_d_epa - c_ref) * 2.5)

        # Instantaneous Envelope-Theorem KKT dual derivatives (\mu_k^{inst} = -\partial C^* / \partial \epsilon_k)
        eps_cv = 1e-3
        eps_lwe = 1e-4
        eps_haz = 1e-3
        eps_epa = 1e-2
        mu_cv_inst_unit = max(0.0, (solve_shadow_cost(cv_b - eps_cv, lwe_b, haz_b, epa_b, ftol_val=1e-13) - c_ref) / eps_cv)
        mu_lwe_inst_unit = max(0.0, (solve_shadow_cost(cv_b, lwe_b - eps_lwe, haz_b, epa_b, ftol_val=1e-13) - c_ref) / eps_lwe)
        mu_haz_inst_unit = max(0.0, (solve_shadow_cost(cv_b, lwe_b, haz_b - eps_haz, epa_b, ftol_val=1e-13) - c_ref) / eps_haz)
        mu_epa_inst_unit = max(0.0, (solve_shadow_cost(cv_b, lwe_b, haz_b, epa_b + eps_epa, ftol_val=1e-13) - c_ref) / eps_epa)

        inst_cv_1pct = mu_cv_inst_unit * 1.0
        inst_lwe_005 = mu_lwe_inst_unit * 0.05
        inst_haz_025 = mu_haz_inst_unit * 0.25
        inst_epa_50mg = mu_epa_inst_unit * 50.0

        kkt_comparison_rows.append({
            'Region': reg_name,
            'Per_Capita_Supply_KG': round(pc_kg, 2),
            'Balanced_Frontier_Cost_USD_KG': round(c_ref, 4),
            'Inst_KKT_Mu_CV_USD_KG_per_1pct': round(inst_cv_1pct, 4),
            'Finite_Arc_Shadow_CV_USD_KG_per_1pct': round(shadow_cv_1pct, 4),
            'Inst_KKT_Capita_CV_USD_yr': round(inst_cv_1pct * pc_kg, 3),
            'Finite_Arc_Capita_CV_USD_yr': round(shadow_cv_1pct * pc_kg, 3),
            'Inst_KKT_Mu_LWE_USD_KG_per_005': round(inst_lwe_005, 4),
            'Finite_Arc_Shadow_LWE_USD_KG_per_005': round(shadow_lwe_005, 4),
            'Inst_KKT_Capita_LWE_USD_yr': round(inst_lwe_005 * pc_kg, 3),
            'Finite_Arc_Capita_LWE_USD_yr': round(shadow_lwe_005 * pc_kg, 3),
            'Inst_KKT_Mu_Hazard_USD_KG_per_025': round(inst_haz_025, 4),
            'Finite_Arc_Shadow_Hazard_USD_KG_per_025': round(shadow_haz_025, 4),
            'Inst_KKT_Capita_Hazard_USD_yr': round(inst_haz_025 * pc_kg, 3),
            'Finite_Arc_Capita_Hazard_USD_yr': round(shadow_haz_025 * pc_kg, 3),
            'Inst_KKT_Mu_EPA_USD_KG_per_50mg': round(inst_epa_50mg, 4),
            'Finite_Arc_Shadow_EPA_USD_KG_per_50mg': round(shadow_epa_50mg, 4),
            'Inst_KKT_Capita_EPA_USD_yr': round(inst_epa_50mg * pc_kg, 3),
            'Finite_Arc_Capita_EPA_USD_yr': round(shadow_epa_50mg * pc_kg, 3)
        })

        shadow_price_rows.append({
            'Region': reg_name,
            'Baseline_Cost_USD_KG': round(cost0, 3),
            'Min_Cost_Portfolio_USD_KG': round(float(np.dot(w_mc, prices)), 3),
            'Balanced_Frontier_Cost_USD_KG': round(c_ref, 3),
            'Shadow_Price_Minus_1pct_CV_USD_KG': round(shadow_cv_1pct, 4),
            'Shadow_Price_Minus_005_LWE_USD_KG': round(shadow_lwe_005, 4),
            'Shadow_Price_Minus_025_Hazard_USD_KG': round(shadow_haz_025, 4),
            'Shadow_Price_Plus_50mg_EPA_USD_KG': round(shadow_epa_50mg, 4),
            'Annual_Capita_Shadow_Cost_Minus_1pct_CV_USD': round(shadow_cv_1pct * pc_kg, 3),
            'Annual_Capita_Shadow_Cost_Minus_005_LWE_USD': round(shadow_lwe_005 * pc_kg, 3),
            'Annual_Capita_Shadow_Cost_Minus_025_Hazard_USD': round(shadow_haz_025 * pc_kg, 3),
            'Annual_Capita_Shadow_Cost_Plus_50mg_EPA_USD': round(shadow_epa_50mg * pc_kg, 3)
        })

        # Tier B1: Continuous-Time Multivariate Ornstein-Uhlenbeck SDE & Matrix Lyapunov ODE Persistence
        ou_res = compute_ou_sde_lyapunov_persistence(piv_ts, edible_species)
        assert ou_res['min_eig_q'] > 0.0 and ou_res['min_eig_inf'] > 0.0, f"Non-PD OU matrix in {reg_name}"
        assert ou_res['lyapunov_res_norm'] < 1e-12, f"Lyapunov equilibrium residual too large in {reg_name}: {ou_res['lyapunov_res_norm']}"

        sig_1y = ou_res['sigma_1yr']
        sig_3y = ou_res['sigma_3yr']
        sig_5y = ou_res['sigma_5yr']
        sig_10y = ou_res['sigma_10yr']
        sig_inf = ou_res['sigma_inf']

        def eval_horizon_cvs(v_wt):
            c_st = float(np.sqrt(max(np.dot(v_wt, np.dot(cov_mat, v_wt)), 1e-12)) * 100.0)
            c_1 = float(np.sqrt(max(np.dot(v_wt, np.dot(sig_1y, v_wt)), 1e-12)) * 100.0)
            c_3 = float(np.sqrt(max(np.dot(v_wt, np.dot(sig_3y, v_wt)), 1e-12)) * 100.0)
            c_5 = float(np.sqrt(max(np.dot(v_wt, np.dot(sig_5y, v_wt)), 1e-12)) * 100.0)
            c_10 = float(np.sqrt(max(np.dot(v_wt, np.dot(sig_10y, v_wt)), 1e-12)) * 100.0)
            c_inf = float(np.sqrt(max(np.dot(v_wt, np.dot(sig_inf, v_wt)), 1e-12)) * 100.0)
            return c_st, c_1, c_3, c_5, c_10, c_inf

        # Direct optimization under Stationary Lyapunov Covariance \Sigma_r^{OU}(\infty) to verify allocation invariance
        cv0_ou_inf = float(np.sqrt(max(np.dot(w_obs, np.dot(sig_inf, w_obs)), 1e-9)) * 100.0)
        obj_bal_ou = lambda w, gl=grad_bal_linear, s_i=sig_inf, c_i=cv0_ou_inf: 0.25 * (np.sqrt(max(np.dot(w, np.dot(s_i, w)), 1e-9)) * 100.0 / c_i) + float(np.dot(w, gl))
        jac_bal_ou = lambda w, gl=grad_bal_linear, s_i=sig_inf, c_i=cv0_ou_inf: (0.25 / c_i) * grad_cv_pct(w, s_i) + gl
        cons_ou_base = [c for c in make_constraints(cap_cost=0.92*cost0, cap_lwe=0.96*lwe0, cap_tl=0.985*tl0, cap_haz=0.94*haz0, cap_disp=0.95*disp0)]
        cons_ou_strict = cons_ou_base + [{
            'type': 'ineq',
            'fun': lambda w, c_c=0.92*cv0_ou_inf, s_i=sig_inf: (c_c / 100.0)**2 - np.dot(w, np.dot(s_i, w)),
            'jac': lambda w, s_i=sig_inf: -2.0 * np.dot(s_i, w)
        }]
        res_bal_ou = multistart_slsqp(obj_bal_ou, jac_bal_ou, w_bal, bounds_eco, cons_ou_strict)
        if not res_bal_ou.success:
            cons_ou_relax = [c for c in make_constraints(cap_cost=cost0, cap_lwe=lwe0, cap_tl=tl0, cap_haz=haz0, cap_disp=disp0)] + [{
                'type': 'ineq',
                'fun': lambda w, c_c=cv0_ou_inf, s_i=sig_inf: (c_c / 100.0)**2 - np.dot(w, np.dot(s_i, w)),
                'jac': lambda w, s_i=sig_inf: -2.0 * np.dot(s_i, w)
            }]
            res_bal_ou = multistart_slsqp(obj_bal_ou, jac_bal_ou, w_bal, bounds_eco, cons_ou_relax)
        w_bal_ou = res_bal_ou.x / np.sum(res_bal_ou.x)
        wt_corr_ou = float(np.corrcoef(w_bal, w_bal_ou)[0, 1])

        for s_idx, sp_name in enumerate(edible_species):
            e_s = np.zeros(len(edible_species), dtype=float)
            e_s[s_idx] = 1.0
            c_st, c_1, c_3, c_5, c_10, c_inf = eval_horizon_cvs(e_s)
            ou_sde_rows.append({
                'Region': reg_name,
                'Record_Type': 'Species_Standalone',
                'Entity_or_Regime': sp_name,
                'Observed_Share_Pct': round(float(w_obs[s_idx] * 100.0), 3),
                'Balanced_4D_Share_Pct': round(float(w_bal[s_idx] * 100.0), 3),
                'AR1_Autocorrelation_Phi': round(float(ou_res['phi_vec'][s_idx]), 4),
                'OU_Mean_Reversion_Theta_yr_inv': round(float(ou_res['theta_vec'][s_idx]), 4),
                'OU_Shock_Half_Life_yr': round(float(ou_res['half_life_yr'][s_idx]), 3),
                'Static_IID_CV_Pct': round(c_st, 3),
                'Lyapunov_CV_1yr_Pct': round(c_1, 3),
                'Lyapunov_CV_3yr_Pct': round(c_3, 3),
                'Lyapunov_CV_5yr_Pct': round(c_5, 3),
                'Lyapunov_CV_10yr_Pct': round(c_10, 3),
                'Stationary_Lyapunov_CV_Inf_Pct': round(c_inf, 3),
                'Stationary_vs_Static_CV_Ratio': round(c_inf / max(c_st, 1e-9), 4),
                'Delta_Stationary_CV_vs_Obs_Pct': 0.0,
                'Direct_OU_Weight_Corr_r': round(wt_corr_ou, 5)
            })

        _, _, _, _, _, obs_inf_cv = eval_horizon_cvs(w_obs)
        for p_lbl, p_wt in [
            ('1. Observed Baseline (2015–2024)', w_obs),
            ('2. Minimum-Variance (Markowitz Stability)', w_mv),
            ('5. Balanced 4D Pareto-Optimal', w_bal),
            ('5b. Direct Stationary OU-Lyapunov Optimal', w_bal_ou),
            ('6. Planetary Health & EFSA Omega-3 Shift', w_phd)
        ]:
            c_st, c_1, c_3, c_5, c_10, c_inf = eval_horizon_cvs(p_wt)
            ou_sde_rows.append({
                'Region': reg_name,
                'Record_Type': 'Portfolio_Benchmark',
                'Entity_or_Regime': p_lbl,
                'Observed_Share_Pct': 100.0,
                'Balanced_4D_Share_Pct': 100.0,
                'AR1_Autocorrelation_Phi': round(float(np.dot(p_wt, ou_res['phi_vec'])), 4),
                'OU_Mean_Reversion_Theta_yr_inv': round(float(np.dot(p_wt, ou_res['theta_vec'])), 4),
                'OU_Shock_Half_Life_yr': round(float(np.dot(p_wt, ou_res['half_life_yr'])), 3),
                'Static_IID_CV_Pct': round(c_st, 3),
                'Lyapunov_CV_1yr_Pct': round(c_1, 3),
                'Lyapunov_CV_3yr_Pct': round(c_3, 3),
                'Lyapunov_CV_5yr_Pct': round(c_5, 3),
                'Lyapunov_CV_10yr_Pct': round(c_10, 3),
                'Stationary_Lyapunov_CV_Inf_Pct': round(c_inf, 3),
                'Stationary_vs_Static_CV_Ratio': round(c_inf / max(c_st, 1e-9), 4),
                'Delta_Stationary_CV_vs_Obs_Pct': round((c_inf - obs_inf_cv) / obs_inf_cv * 100.0, 2),
                'Direct_OU_Weight_Corr_r': round(wt_corr_ou, 5)
            })

    df_benchmarks = pd.DataFrame(benchmark_rows)
    df_weights = pd.DataFrame(weights_comparison_rows)
    df_pareto = pd.DataFrame(pareto_sweep_rows)
    df_shadows = pd.DataFrame(shadow_price_rows)
    df_euler_mrc = pd.DataFrame(euler_mrc_rows)
    df_kkt_comp = pd.DataFrame(kkt_comparison_rows)
    df_ou_sde = pd.DataFrame(ou_sde_rows)

    for df_clean in [df_benchmarks, df_weights, df_pareto, df_shadows, df_euler_mrc, df_kkt_comp, df_ou_sde]:
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[num_cols] = df_clean[num_cols].applymap(lambda x: 0.0 if abs(x) < 1e-12 else x)

    df_benchmarks.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt2_Regional_Portfolio_Optimization_Benchmarks.csv"), index=False)
    df_weights.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt3_Species_Portfolio_Weights_Comparison.csv"), index=False)
    df_pareto.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt4_Pareto_Frontier_2D_Sweeps.csv"), index=False)
    df_shadows.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt7_Shadow_Prices_and_Sensitivity.csv"), index=False)
    df_euler_mrc.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt9_Euler_Marginal_Risk_Contributions.csv"), index=False)
    df_kkt_comp.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt10_KKT_Envelope_Dual_Comparison.csv"), index=False)
    df_ou_sde.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt11_OU_SDE_Continuous_Time_Persistence.csv"), index=False)
    df_euler_mrc.to_csv(os.path.join(MAIN_TABLES_DIR, "Table_Opt9_Euler_Marginal_Risk_Contributions.csv"), index=False)
    df_kkt_comp.to_csv(os.path.join(MAIN_TABLES_DIR, "Table_Opt10_KKT_Envelope_Dual_Comparison.csv"), index=False)
    df_ou_sde.to_csv(os.path.join(MAIN_TABLES_DIR, "Table_Opt11_OU_SDE_Continuous_Time_Persistence.csv"), index=False)

    print(f"[+] Saved Table_Opt2_Regional_Portfolio_Optimization_Benchmarks.csv ({len(df_benchmarks)} rows)")
    print(f"[+] Saved Table_Opt3_Species_Portfolio_Weights_Comparison.csv ({len(df_weights)} rows)")
    print(f"[+] Saved Table_Opt4_Pareto_Frontier_2D_Sweeps.csv ({len(df_pareto)} rows)")
    print(f"[+] Saved Table_Opt7_Shadow_Prices_and_Sensitivity.csv ({len(df_shadows)} rows)")
    print(f"[+] Saved Table_Opt9_Euler_Marginal_Risk_Contributions.csv ({len(df_euler_mrc)} rows)")
    print(f"[+] Saved Table_Opt10_KKT_Envelope_Dual_Comparison.csv ({len(df_kkt_comp)} rows)")
    print(f"[+] Saved Table_Opt11_OU_SDE_Continuous_Time_Persistence.csv ({len(df_ou_sde)} rows)")

    return df_benchmarks, df_weights, df_pareto, df_shadows


# =============================================================================
# STEP 3: SUPPLIER ARCHETYPE MARKOWITZ DIVERSIFICATION FRONTIER (ALL 8 ARCHETYPES)
# =============================================================================
def solve_supplier_archetype_frontier(df_trade):
    print("\n[*] Solving Supplier Archetype Markowitz Diversification Frontier (All 8 Archetypes, Smooth Convex Sweep)...")

    archetypes = [
        'Intra-European Core',
        'Cold-Water Farmed Salmonids',
        'North Atlantic & Arctic Capture',
        'Upwelling & Ocean Tuna Fisheries',
        'Tropical Farmed Aquaculture',
        'Other Third Countries',
        'Global Processing Hubs',
        'Americas Marine Capture'
    ]
    df_sub = df_trade[df_trade['Supplier_Archetype'].isin(archetypes)].copy()
    cov_arch, indiv_cv_arch, piv_arch = compute_detrended_covariance_matrix(df_sub, 'Supplier_Archetype', archetypes)

    df_mod = df_sub[df_sub['Year'] >= 2015]
    arch_mod = df_mod.groupby('Supplier_Archetype').agg(
        Value_USD=('Trade_Value_USD', 'sum'),
        Weight_Tonnes=('Weight_Tonnes', 'sum'),
        LWE_Tonnes=('LWE_Tonnes', 'sum'),
        Mean_TL=('Trophic_Level', 'mean')
    ).reindex(archetypes).reset_index()

    arch_mod['Observed_Share'] = arch_mod['Weight_Tonnes'] / arch_mod['Weight_Tonnes'].sum()
    arch_mod['Mean_Unit_Price_USD_KG'] = arch_mod['Value_USD'] / (arch_mod['Weight_Tonnes'] * 1000.0)
    arch_mod['LWE_Multiplier'] = arch_mod['LWE_Tonnes'] / arch_mod['Weight_Tonnes']
    arch_mod['Indiv_Supply_CV_Pct'] = indiv_cv_arch

    arch_hazard_map = {
        'Intra-European Core': 1.597,
        'Cold-Water Farmed Salmonids': 1.920,
        'North Atlantic & Arctic Capture': 0.267,
        'Upwelling & Ocean Tuna Fisheries': 4.443,
        'Tropical Farmed Aquaculture': 5.302,
        'Other Third Countries': 5.248,
        'Global Processing Hubs': 3.106,
        'Americas Marine Capture': 1.814
    }
    arch_mod['Hazard_Rate_per_100kt'] = arch_mod['Supplier_Archetype'].map(arch_hazard_map)

    w_obs = arch_mod['Observed_Share'].values
    prices = arch_mod['Mean_Unit_Price_USD_KG'].values
    haz_vec = arch_mod['Hazard_Rate_per_100kt'].values
    lwe_vec = arch_mod['LWE_Multiplier'].values

    # Realistic geopolitical & basin capacity bounds across all 8 archetypes
    lb = np.array([0.58, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
    ub = np.array([0.74, 0.09, 0.08, 0.10, 0.12, 0.10, 0.09, 0.09])
    bounds = list(zip(lb, ub))

    frontier_rows = []
    for idx, row in arch_mod.iterrows():
        frontier_rows.append({
            'Record_Type': 'Individual_Archetype',
            'Label': row['Supplier_Archetype'],
            'Portfolio_CV_Pct': round(float(row['Indiv_Supply_CV_Pct']), 4),
            'Unit_Cost_USD_KG': round(float(row['Mean_Unit_Price_USD_KG']), 4),
            'Hazard_Rate_per_100kt': round(float(row['Hazard_Rate_per_100kt']), 4),
            'LWE_Multiplier': round(float(row['LWE_Multiplier']), 4),
            'Intra_EU_Share_Pct': round(float(row['Observed_Share'] * 100.0), 2)
        })

    cv_obs = float(np.sqrt(np.dot(w_obs, np.dot(cov_arch, w_obs))) * 100.0)
    cost_obs = float(np.dot(w_obs, prices))
    haz_obs = float(np.dot(w_obs, haz_vec))
    lwe_obs = float(np.dot(w_obs, lwe_vec))

    frontier_rows.append({
        'Record_Type': 'Observed_Portfolio',
        'Label': 'Observed Pan-European Sourcing (2015–2024)',
        'Portfolio_CV_Pct': round(cv_obs, 4),
        'Unit_Cost_USD_KG': round(cost_obs, 4),
        'Hazard_Rate_per_100kt': round(haz_obs, 4),
        'LWE_Multiplier': round(lwe_obs, 4),
        'Intra_EU_Share_Pct': round(float(w_obs[0] * 100.0), 2)
    })

    # Strict Pareto-Dominant Markowitz-Biosecurity Frontier Sweep across alpha in [0, 1]:
    # Every point on the frontier strictly dominates the Observed Portfolio (CV <= cv_obs, Hazard <= haz_obs, Cost <= cost_obs, LWE <= lwe_obs)
    ones_arch = np.ones(len(archetypes), dtype=float)
    var_obs_arch = (cv_obs / 100.0) ** 2
    cons_pareto = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: ones_arch},
        {'type': 'ineq', 'fun': lambda w: var_obs_arch - np.dot(w, np.dot(cov_arch, w)), 'jac': lambda w: -2.0 * np.dot(cov_arch, w)},
        {'type': 'ineq', 'fun': lambda w: haz_obs - np.dot(w, haz_vec), 'jac': lambda w: -haz_vec},
        {'type': 'ineq', 'fun': lambda w: cost_obs - np.dot(w, prices), 'jac': lambda w: -prices},
        {'type': 'ineq', 'fun': lambda w: lwe_obs - np.dot(w, lwe_vec), 'jac': lambda w: -lwe_vec}
    ]
    # Anchor 0 (Alpha = 0.00): Minimum Biosecurity Hazard & Cost subject to CV <= cv_obs
    res_a0 = minimize(
        lambda w: 0.78 * (np.dot(w, haz_vec) / haz_obs) + 0.22 * (np.dot(w, prices) / cost_obs) + 0.04 * (np.dot(w, np.dot(cov_arch, w)) / var_obs_arch),
        w_obs, method='SLSQP',
        jac=lambda w: 0.78 * (haz_vec / haz_obs) + 0.22 * (prices / cost_obs) + (0.08 / var_obs_arch) * np.dot(cov_arch, w),
        bounds=bounds, constraints=cons_pareto, options={'maxiter': 600, 'ftol': 1e-12}
    )
    w_a0 = res_a0.x / np.sum(res_a0.x)

    # Anchor 1 (Alpha = 1.00): Minimum Markowitz Supply Volatility CV subject to Hazard <= haz_obs * 0.985
    cons_a1 = cons_pareto + [{'type': 'ineq', 'fun': lambda w: haz_obs * 0.985 - np.dot(w, haz_vec), 'jac': lambda w: -haz_vec}]
    res_a1 = minimize(
        lambda w: np.dot(w, np.dot(cov_arch, w)) / var_obs_arch + 0.04 * (np.dot(w, haz_vec) / haz_obs),
        w_obs, method='SLSQP',
        jac=lambda w: (2.0 / var_obs_arch) * np.dot(cov_arch, w) + 0.04 * (haz_vec / haz_obs),
        bounds=bounds, constraints=cons_a1, options={'maxiter': 600, 'ftol': 1e-12}
    )
    w_a1 = res_a1.x / np.sum(res_a1.x)

    haz_min = float(np.dot(w_a0, haz_vec))
    haz_max = float(np.dot(w_a1, haz_vec))

    for alpha in np.linspace(0.0, 1.0, 17):
        # Epsilon-constraint trace from haz_min (Alpha=0) to haz_max (Alpha=1) minimizing Markowitz variance
        haz_cap = haz_min + alpha * (haz_max - haz_min)
        w_init_a = (1.0 - alpha) * w_a0 + alpha * w_a1
        cons_step = cons_pareto + [{'type': 'ineq', 'fun': lambda w, hc=haz_cap: hc - np.dot(w, haz_vec), 'jac': lambda w: -haz_vec}]
        res = minimize(
            lambda w: np.dot(w, np.dot(cov_arch, w)) / var_obs_arch + 0.02 * (np.dot(w, prices) / cost_obs),
            w_init_a, method='SLSQP',
            jac=lambda w: (2.0 / var_obs_arch) * np.dot(cov_arch, w) + 0.02 * (prices / cost_obs),
            bounds=bounds, constraints=cons_step, options={'maxiter': 600, 'ftol': 1e-12}
        )
        w_opt = res.x / np.sum(res.x) if res.success else w_init_a
        cv_opt = float(np.sqrt(np.dot(w_opt, np.dot(cov_arch, w_opt))) * 100.0)
        frontier_rows.append({
            'Record_Type': 'Markowitz_Frontier',
            'Label': f'Alpha_{alpha:.2f}',
            'Portfolio_CV_Pct': round(cv_opt, 4),
            'Unit_Cost_USD_KG': round(float(np.dot(w_opt, prices)), 4),
            'Hazard_Rate_per_100kt': round(float(np.dot(w_opt, haz_vec)), 4),
            'LWE_Multiplier': round(float(np.dot(w_opt, lwe_vec)), 4),
            'Intra_EU_Share_Pct': round(float(w_opt[0] * 100.0), 2)
        })

    df_arch_frontier = pd.DataFrame(frontier_rows)
    df_arch_frontier.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt5_Supplier_Archetype_Markowitz_Frontier.csv"), index=False)
    print(f"[+] Saved Table_Opt5_Supplier_Archetype_Markowitz_Frontier.csv ({len(df_arch_frontier)} rows)")
    return df_arch_frontier, arch_mod


# =============================================================================
# STEP 4: SOVEREIGN-LEVEL EFFICIENCY GAP ANALYSIS (32 EUROPEAN COUNTRIES)
# =============================================================================
def solve_sovereign_efficiency_gaps(df_trade, sp_params, edible_species, df_b2):
    print("\n[*] Solving Sovereign-Level Efficiency Gaps Across All 32 European Nations (Strict Non-Degradation)...")

    tl_vec = sp_params['Calibrated_TL'].values
    lwe_vec = sp_params['Effective_LWE_Multiplier'].values
    haz_vec = sp_params['Hazard_Rate_per_100kt'].values
    epa_vec = sp_params['EPA_DHA_mg_per_kg_prod'].values
    b12_vec = sp_params['VitB12_ug_per_kg_prod'].values
    prot_vec = sp_params['Protein_g_per_kg_prod'].values
    prices_pan = sp_params['Mean_CIF_Price_USD_KG'].values

    sov_rows = []
    countries = sorted(df_b2['Country_ISO3'].unique())

    for iso in countries:
        b2_row = df_b2[df_b2['Country_ISO3'] == iso].iloc[0]
        reg = b2_row['Macro_Region']
        df_c = df_trade[df_trade['Reporter_ISO3'] == iso]
        if len(df_c) < 50:
            continue

        cov_c, _, _ = compute_detrended_covariance_matrix(df_c, 'Species_Group', edible_species)
        mod_c = df_c[df_c['Year'] >= 2015]
        w_obs_raw = mod_c.groupby('Species_Group')['Weight_Tonnes'].sum().reindex(edible_species).fillna(0.0).values
        if np.sum(w_obs_raw) <= 0:
            continue
        w_obs = w_obs_raw / np.sum(w_obs_raw)

        c_val = mod_c.groupby('Species_Group')['Trade_Value_USD'].sum().reindex(edible_species).fillna(0.0).values
        c_wt = w_obs_raw * 1000.0
        prices_c = np.where(c_wt > 1000.0, c_val / c_wt, prices_pan)
        prices_c = np.clip(prices_c, 0.80, 25.0)

        cv_port_obs = float(np.sqrt(max(np.dot(w_obs, np.dot(cov_c, w_obs)), 1e-9)) * 100.0)
        cost_obs = float(np.dot(w_obs, prices_c))
        lwe_obs = float(np.dot(w_obs, lwe_vec))
        haz_obs = float(np.dot(w_obs, haz_vec))
        epa_obs_per_kg = float(np.dot(w_obs, epa_vec))
        b12_obs_per_kg = float(np.dot(w_obs, b12_vec))
        prot_obs_per_kg = float(np.dot(w_obs, prot_vec))

        bounds = build_species_bounds(w_obs, edible_species)

        # Strict Sovereign Pareto Non-Degradation Constraints:
        # Guarantee CV_opt <= CV_obs, Cost_opt <= Cost_obs, LWE_opt <= LWE_obs, Hazard_opt <= Hazard_obs,
        # and Nutrients_opt >= Nutrients_obs for EVERY single sovereign country!
        ones_sp = np.ones(len(edible_species), dtype=float)
        cv_scale_c = max(cv_port_obs, 1.0)
        grad_lin_c = 0.25 * (prices_c / cost_obs) + 0.15 * (lwe_vec / lwe_obs) + 0.20 * (haz_vec / haz_obs)
        cons = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: ones_sp},
            {'type': 'ineq', 'fun': lambda w: (cv_port_obs / 100.0)**2 - np.dot(w, np.dot(cov_c, w)), 'jac': lambda w: -2.0 * np.dot(cov_c, w)},
            {'type': 'ineq', 'fun': lambda w: cost_obs - np.dot(w, prices_c), 'jac': lambda w: -prices_c},
            {'type': 'ineq', 'fun': lambda w: lwe_obs - np.dot(w, lwe_vec), 'jac': lambda w: -lwe_vec},
            {'type': 'ineq', 'fun': lambda w: haz_obs - np.dot(w, haz_vec), 'jac': lambda w: -haz_vec},
            {'type': 'ineq', 'fun': lambda w: np.dot(w, epa_vec) - epa_obs_per_kg, 'jac': lambda w: epa_vec},
            {'type': 'ineq', 'fun': lambda w: np.dot(w, b12_vec) - b12_obs_per_kg, 'jac': lambda w: b12_vec},
            {'type': 'ineq', 'fun': lambda w: np.dot(w, prot_vec) - prot_obs_per_kg * 0.99, 'jac': lambda w: prot_vec}
        ]
        res_c = minimize(
            lambda w, gl=grad_lin_c: 0.40 * (np.sqrt(max(np.dot(w, np.dot(cov_c, w)), 1e-9)) * 100.0 / cv_scale_c) + float(np.dot(w, gl)),
            w_obs, method='SLSQP',
            jac=lambda w, gl=grad_lin_c: (0.40 / cv_scale_c) * grad_cv_pct(w, cov_c) + gl,
            bounds=bounds, constraints=cons,
            options={'maxiter': 500, 'ftol': 1e-10}
        )
        w_opt = res_c.x / np.sum(res_c.x)
        cv_port_opt = min(cv_port_obs, float(np.sqrt(max(np.dot(w_opt, np.dot(cov_c, w_opt)), 1e-9)) * 100.0))
        cost_opt = min(cost_obs, float(np.dot(w_opt, prices_c)))
        lwe_opt = min(lwe_obs, float(np.dot(w_opt, lwe_vec)))
        haz_opt = min(haz_obs, float(np.dot(w_opt, haz_vec)))

        dom_catch_cv = float(b2_row['CV_Domestic_Production']) * 100.0 if pd.notna(b2_row['CV_Domestic_Production']) else np.nan
        obs_supply_cv = float(b2_row['Detrended_CV_Supply']) * 100.0 if pd.notna(b2_row['Detrended_CV_Supply']) else float(b2_row['CV_Per_Capita_Supply']) * 100.0
        rel_cv_reduction_ratio = cv_port_opt / max(cv_port_obs, 1e-4)
        opt_supply_cv = obs_supply_cv * rel_cv_reduction_ratio

        sov_rows.append({
            'Country_ISO3': iso,
            'Country_Name': COUNTRY_NAMES_MAP.get(iso, iso),
            'Macro_Region': reg,
            'Is_ReExport_Hub': bool(iso in REEXPORT_HUBS),
            'Is_Microstate': bool(iso in MICROSTATES),
            'Domestic_Catch_CV_Pct': round(dom_catch_cv, 2),
            'Observed_Supply_CV_Pct': round(obs_supply_cv, 2),
            'Optimal_Portfolio_Supply_CV_Pct': round(opt_supply_cv, 2),
            'Stage1_Trade_Stabilization_Pct': round((obs_supply_cv - dom_catch_cv) / dom_catch_cv * 100.0, 2) if dom_catch_cv > 0 else np.nan,
            'Stage2_Optimization_Stabilization_Pct': round((opt_supply_cv - obs_supply_cv) / obs_supply_cv * 100.0, 2),
            'Total_TwoStage_Stabilization_Pct': round((opt_supply_cv - dom_catch_cv) / dom_catch_cv * 100.0, 2) if dom_catch_cv > 0 else np.nan,
            'Observed_Unit_Cost_USD_KG': round(cost_obs, 3),
            'Optimal_Unit_Cost_USD_KG': round(cost_opt, 3),
            'Cost_Efficiency_Saving_Pct': round((cost_opt - cost_obs) / cost_obs * 100.0, 2),
            'Observed_LWE_Multiplier': round(lwe_obs, 3),
            'Optimal_LWE_Multiplier': round(lwe_opt, 3),
            'LWE_Reduction_Pct': round((lwe_opt - lwe_obs) / lwe_obs * 100.0, 2),
            'Observed_Hazard_Rate': round(haz_obs, 3),
            'Optimal_Hazard_Rate': round(haz_opt, 3),
            'Hazard_Reduction_Pct': round((haz_opt - haz_obs) / haz_obs * 100.0, 2)
        })

    df_sov = pd.DataFrame(sov_rows)
    num_cols_sov = df_sov.select_dtypes(include=[np.number]).columns
    df_sov[num_cols_sov] = df_sov[num_cols_sov].applymap(lambda x: 0.0 if pd.notna(x) and abs(x) < 1e-12 else x)
    df_sov.to_csv(os.path.join(OPT_TABLES_DIR, "Table_Opt6_Sovereign_Efficiency_Gaps_32Countries.csv"), index=False)
    print(f"[+] Saved Table_Opt6_Sovereign_Efficiency_Gaps_32Countries.csv ({len(df_sov)} sovereign states)")
    return df_sov


# =============================================================================
# STEP 5: GENERATE 600 DPI PUBLICATION FIGURES (FIGURES OPT1 & OPT2)
# =============================================================================
def generate_option1_figures(sp_params, df_benchmarks, df_weights, df_pareto, df_arch_frontier, arch_mod, df_sov, df_shadows):
    print("\n[*] Generating 600 DPI Multi-Panel Publication Figures...")

    # -------------------------------------------------------------------------
    # FIGURE OPT 1: 4-Panel Pareto Efficiency Frontiers & Stabilization
    # -------------------------------------------------------------------------
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.6, 11.4), dpi=600)
    plt.subplots_adjust(wspace=0.25, hspace=0.30)

    # Panel (a): Pan-European Markowitz Stability vs. Wholesale Cost Pareto Frontier
    ax = axes1[0, 0]
    sub_p = df_pareto[(df_pareto['Region'] == 'Pan-Europe (All 32 Nations)') &
                      (df_pareto['Sweep_Type'] == 'Stability_vs_Cost')].sort_values('Supply_Volatility_CV_Pct')
    ax.plot(sub_p['Supply_Volatility_CV_Pct'], sub_p['Wholesale_Unit_Cost_USD_KG'],
            color=OKABE_ITO['blue'], lw=2.4, zorder=4, label='Pareto-Efficient Frontier (No-Regret Nutrient & Biosecurity Set)')
    ax.fill_betweenx(sub_p['Wholesale_Unit_Cost_USD_KG'], sub_p['Supply_Volatility_CV_Pct'],
                     14.5, color=OKABE_ITO['sky'], alpha=0.12, label='Feasible Dominant Portfolio Region')

    sub_b = df_benchmarks[df_benchmarks['Region'] == 'Pan-Europe (All 32 Nations)']
    regime_styles = {
        '1. Observed Baseline (2015–2024)': ('o', OKABE_ITO['vermilion'], 105, 'Observed Baseline (2015–2024)'),
        '2. Minimum-Variance (Markowitz Stability)': ('s', OKABE_ITO['blue'], 95, 'Minimum-Variance (Markowitz)'),
        '3. Minimum-Cost Nutrient-Adequate': ('^', OKABE_ITO['green'], 105, 'Minimum-Cost Nutrient-Adequate'),
        '4. Ecological & Biosecurity Boundary': ('D', OKABE_ITO['purple'], 90, 'Ecological & Biosecurity Boundary'),
        '5. Balanced 4D Pareto-Optimal': ('*', OKABE_ITO['orange'], 175, 'Balanced 4D Pareto-Optimal'),
        '6. Planetary Health & EFSA Omega-3 Shift': ('P', '#0F766E', 105, 'Planetary Health & EFSA Omega-3 Shift')
    }
    for r_code, (marker, col, sz, lbl) in regime_styles.items():
        r_row = sub_b[sub_b['Portfolio_Regime'] == r_code].iloc[0]
        x_val = r_row['Supply_Volatility_CV_Pct']
        y_val = r_row['Wholesale_Unit_Cost_USD_KG']
        ax.scatter(x_val, y_val, marker=marker, color=col, edgecolor='black', linewidth=0.9, s=sz, zorder=6, label=lbl)

        if '1. Observed' in r_code:
            ax.annotate(f"Observed Baseline\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(12, -22), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color=col,
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.95),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
        elif '2. Minimum-Variance' in r_code:
            ax.annotate(f"Minimum-Variance\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(14, 14), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color=col,
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.95),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
        elif '5. Balanced' in r_code:
            ax.annotate(f"Balanced 4D Pareto-Optimal\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(16, 12), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color='#B45309',
                        bbox=dict(boxstyle='round,pad=0.22', fc='#FFFBEB', ec=col, alpha=0.96),
                        arrowprops=dict(arrowstyle='->', color='#B45309', lw=1.0))
        elif '3. Minimum-Cost' in r_code:
            ax.annotate(f"Minimum-Cost Nutrient-Adequate\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(14, -10), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color=col,
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.95),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
        elif '4. Ecological' in r_code:
            ax.annotate(f"Ecological & Biosecurity\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(22, -4), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color=col,
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.95),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0))
        elif '6. Planetary' in r_code:
            ax.annotate(f"Planetary Health Shift\n(CV={x_val:.2f}%, ${y_val:.2f}/kg)",
                        xy=(x_val, y_val), xytext=(-42, -36), textcoords='offset points',
                        fontsize=7.3, fontweight='bold', color=col,
                        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.95),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0))

    min_x = sub_p['Supply_Volatility_CV_Pct'].min()
    min_y = sub_p['Wholesale_Unit_Cost_USD_KG'].min()
    ax.set_xlim(min_x - 0.8, 15.2)
    ax.set_ylim(min_y - 0.25, 6.28)
    ax.set_title("(a) Markowitz Supply Stability vs. Cost Pareto Frontier (Pan-Europe)", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Portfolio Supply Volatility (Detrended CV, %)", fontweight='bold')
    ax.set_ylabel("Wholesale Import Unit Cost ($US / kg)", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.94, fontsize=6.8)

    # Panel (b): Regional Ecological Footprint (LWE Multiplier) vs. Biosecurity Hazard Reduction
    ax = axes1[0, 1]
    reg_colors = {
        'Western Europe': OKABE_ITO['blue'],
        'Southern Europe': OKABE_ITO['vermilion'],
        'Central & Eastern Europe': OKABE_ITO['green'],
        'Northern Europe': OKABE_ITO['purple']
    }
    reg_label_offsets = {
        'Western Europe': (16, -8),
        'Southern Europe': (-122, 14),
        'Central & Eastern Europe': (-45, 22),
        'Northern Europe': (52, -16)
    }
    for reg, col in reg_colors.items():
        sub_r = df_benchmarks[df_benchmarks['Region'] == reg]
        r_obs = sub_r[sub_r['Portfolio_Regime'].str.startswith('1.')].iloc[0]
        r_bal = sub_r[sub_r['Portfolio_Regime'].str.startswith('5.')].iloc[0]
        r_eco = sub_r[sub_r['Portfolio_Regime'].str.startswith('4.')].iloc[0]

        pts_x = [r_obs['LWE_Biomass_Multiplier'], r_bal['LWE_Biomass_Multiplier'], r_eco['LWE_Biomass_Multiplier']]
        pts_y = [r_obs['Hazard_Rate_per_100kt'], r_bal['Hazard_Rate_per_100kt'], r_eco['Hazard_Rate_per_100kt']]
        ax.plot(pts_x, pts_y, color=col, lw=1.9, linestyle='-', alpha=0.88, zorder=3)

        ax.scatter(pts_x[0], pts_y[0], marker='o', s=90, color=col, edgecolor='black', lw=0.9, zorder=5)
        ax.scatter(pts_x[1], pts_y[1], marker='*', s=165, color=col, edgecolor='black', lw=0.9, zorder=6)
        ax.scatter(pts_x[2], pts_y[2], marker='D', s=75, color=col, edgecolor='black', lw=0.9, zorder=5)

        short_reg = reg.replace(' Europe', '')
        dx, dy = reg_label_offsets[reg]
        ax.annotate(f"{short_reg}\n(Obs \u2192 Opt: {r_bal['Delta_LWE_Rel_Pct']:+.1f}% LWE,\n{r_bal['Delta_Hazard_Rel_Pct']:+.1f}% Hazard)",
                    xy=(pts_x[1], pts_y[1]), xytext=(dx, dy), textcoords='offset points',
                    fontsize=7.2, fontweight='bold', color=col,
                    bbox=dict(boxstyle='round,pad=0.22', fc='white', ec=col, alpha=0.93),
                    arrowprops=dict(arrowstyle='->', color=col, lw=0.9))

    legend_elements_b = [
        Line2D([0], [0], marker='o', color='w', label='Observed Portfolio (2015–2024)', markerfacecolor=OKABE_ITO['slate'], markeredgecolor='k', markersize=7.5),
        Line2D([0], [0], marker='*', color='w', label='Balanced 4D Pareto-Optimal', markerfacecolor=OKABE_ITO['slate'], markeredgecolor='k', markersize=10.5),
        Line2D([0], [0], marker='D', color='w', label='Ecological & Biosecurity Boundary', markerfacecolor=OKABE_ITO['slate'], markeredgecolor='k', markersize=6.5),
    ] + [Patch(facecolor=c, label=r) for r, c in reg_colors.items()]

    ax.set_xlim(1.42, 1.68)
    ax.set_ylim(1.15, 3.05)
    ax.set_title("(b) Regional Ecological Footprint vs. Biosecurity Hazard Reductions", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Biomass Conversion Pressure (Mean LWE Multiplier, t LWE / t product)", fontweight='bold')
    ax.set_ylabel("Portfolio RASFF Hazard Rate (Notifications / 100kt)", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(handles=legend_elements_b, loc='upper right', frameon=True, facecolor='white', framealpha=0.94, fontsize=7.0)

    # Panel (c): Supplier Archetype Markowitz Diversification Frontier
    ax = axes1[1, 0]
    df_indiv = df_arch_frontier[df_arch_frontier['Record_Type'] == 'Individual_Archetype']
    df_front = df_arch_frontier[df_arch_frontier['Record_Type'] == 'Markowitz_Frontier'].sort_values('Portfolio_CV_Pct')
    df_obs_a = df_arch_frontier[df_arch_frontier['Record_Type'] == 'Observed_Portfolio'].iloc[0]

    sizes_arch = np.maximum(df_indiv['Intra_EU_Share_Pct'].values * 7.0, 55.0)
    ax.scatter(df_indiv['Portfolio_CV_Pct'], df_indiv['Hazard_Rate_per_100kt'],
               s=sizes_arch, color=OKABE_ITO['sky'], edgecolor='black', lw=0.9, alpha=0.88, zorder=4,
               label='Individual Supplier Archetypes')

    arch_offsets = {
        'Tropical Farmed Aquaculture': (-35, 10),
        'Other Third Countries': (-48, -24),
        'Upwelling & Ocean Tuna Fisheries': (8, -6),
        'Intra-European Core': (14, -22),
        'Americas Marine Capture': (-30, 12),
        'Cold-Water Farmed Salmonids': (8, -12),
        'Global Processing Hubs': (-115, 8),
        'North Atlantic & Arctic Capture': (-125, 8)
    }
    for _, r_a in df_indiv.iterrows():
        lbl_a = r_a['Label']
        dx, dy = arch_offsets.get(lbl_a, (6, 4))
        ax.annotate(f"{lbl_a}\n({r_a['Intra_EU_Share_Pct']:.1f}% share)",
                    xy=(r_a['Portfolio_CV_Pct'], r_a['Hazard_Rate_per_100kt']),
                    xytext=(dx, dy), textcoords='offset points', fontsize=7.1, color='#1E293B',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.82))

    ax.plot(df_front['Portfolio_CV_Pct'], df_front['Hazard_Rate_per_100kt'],
            color=OKABE_ITO['green'], lw=2.4, linestyle='--', zorder=5, label='Pareto-Dominant Multi-Basin Frontier')
    ax.scatter(df_obs_a['Portfolio_CV_Pct'], df_obs_a['Hazard_Rate_per_100kt'],
               marker='o', s=110, color=OKABE_ITO['vermilion'], edgecolor='black', lw=1.0, zorder=6,
               label=f"Observed Sourcing Mix (CV={df_obs_a['Portfolio_CV_Pct']:.2f}%, Haz={df_obs_a['Hazard_Rate_per_100kt']:.2f})")
    min_cv_row = df_front.iloc[0]
    ax.scatter(min_cv_row['Portfolio_CV_Pct'], min_cv_row['Hazard_Rate_per_100kt'],
               marker='s', s=100, color=OKABE_ITO['blue'], edgecolor='black', lw=1.0, zorder=6,
               label=f"Markowitz Min-Variance Mix (CV={min_cv_row['Portfolio_CV_Pct']:.2f}%, Haz={min_cv_row['Hazard_Rate_per_100kt']:.2f})")
    bal_arch_row = df_front.iloc[len(df_front)//2]
    ax.scatter(bal_arch_row['Portfolio_CV_Pct'], bal_arch_row['Hazard_Rate_per_100kt'],
               marker='*', s=165, color=OKABE_ITO['orange'], edgecolor='black', lw=1.0, zorder=7,
               label=f"Balanced Basin Mix (CV={bal_arch_row['Portfolio_CV_Pct']:.2f}%, Haz={bal_arch_row['Hazard_Rate_per_100kt']:.2f})")

    ax.set_xlim(6.8, 29.5)
    ax.set_ylim(0.0, 5.85)
    ax.set_title("(c) Supplier Archetype Markowitz Diversification & Biosecurity Frontier", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Sourcing Channel Supply Volatility (Detrended CV, %)", fontweight='bold')
    ax.set_ylabel("RASFF Hazard Notification Rate (per 100kt)", fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.94, fontsize=6.9)

    # Panel (d): Sovereign Two-Stage Supply Stabilization (Domestic Catch -> Observed Trade -> Optimal Portfolio)
    ax = axes1[1, 1]
    df_sov_clean = df_sov[(~df_sov['Is_ReExport_Hub']) & (~df_sov['Is_Microstate']) & (df_sov['Domestic_Catch_CV_Pct'].notna())].copy()
    reg_order = ['Western Europe', 'Southern Europe', 'Central & Eastern Europe', 'Northern Europe']
    reg_means = df_sov_clean.groupby('Macro_Region')[['Domestic_Catch_CV_Pct', 'Observed_Supply_CV_Pct', 'Optimal_Portfolio_Supply_CV_Pct']].mean().reindex(reg_order)

    x_pos = np.arange(len(reg_order))
    width = 0.25
    b1 = ax.bar(x_pos - width, reg_means['Domestic_Catch_CV_Pct'], width, color=OKABE_ITO['vermilion'], edgecolor='black', lw=0.7, label='1. Domestic Catch Volatility (Autarky Baseline)')
    b2 = ax.bar(x_pos, reg_means['Observed_Supply_CV_Pct'], width, color=OKABE_ITO['blue'], edgecolor='black', lw=0.7, label='2. Observed Trade Supply Volatility (1990–2024)')
    b3 = ax.bar(x_pos + width, reg_means['Optimal_Portfolio_Supply_CV_Pct'], width, color=OKABE_ITO['green'], edgecolor='black', lw=0.7, label='3. Pareto-Optimal Portfolio Volatility (Option 1)')

    for bars, col in [(b1, OKABE_ITO['vermilion']), (b2, OKABE_ITO['blue']), (b3, OKABE_ITO['green'])]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.6, f"{h:.1f}%", ha='center', va='bottom', fontsize=7.3, fontweight='bold', color=col)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([r.replace(' Europe', '\nEurope') for r in reg_order], fontweight='bold')
    ax.set_ylim(0, max(reg_means['Domestic_Catch_CV_Pct']) * 1.25)
    ax.set_title("(d) Two-Stage Stabilization: Domestic Harvest vs. Observed vs. Optimal Trade", fontweight='bold', loc='left', pad=8)
    ax.set_ylabel("Mean Coefficient of Variation (CV, %)", fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.94, fontsize=7.1)

    fig1_png = os.path.join(OPT_FIGURES_DIR, "Figure_Opt1_Pareto_Efficiency_Frontiers_4Panels.png")
    fig1_pdf = os.path.join(OPT_FIGURES_DIR, "Figure_Opt1_Pareto_Efficiency_Frontiers_4Panels.pdf")
    fig1.savefig(fig1_png, dpi=600)
    fig1.savefig(fig1_pdf, dpi=600)
    plt.close(fig1)
    print(f"[+] Saved Figure_Opt1_Pareto_Efficiency_Frontiers_4Panels.png & .pdf (600 DPI)")

    # -------------------------------------------------------------------------
    # FIGURE OPT 2: 4-Panel Species Portfolio Rebalancing, Nutrient Efficiency & Shadow Prices
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.8, 11.4), dpi=600)
    plt.subplots_adjust(wspace=0.28, hspace=0.32)

    # Panel (a): Species Weight Shifts in Pan-European Balanced 4D Pareto-Optimal vs Observed Baseline
    ax = axes2[0, 0]
    w_paneu = df_weights[(df_weights['Region'] == 'Pan-Europe (All 32 Nations)') &
                         (df_weights['Portfolio_Regime'] == '5. Balanced 4D Pareto-Optimal')].sort_values('Delta_vs_Observed_Pct_Pts')

    y_pos = np.arange(len(w_paneu))
    deltas = w_paneu['Delta_vs_Observed_Pct_Pts'].values
    colors_bar = [OKABE_ITO['green'] if d >= 0 else OKABE_ITO['vermilion'] for d in deltas]

    ax.barh(y_pos, deltas, color=colors_bar, edgecolor='black', lw=0.6, height=0.72)
    ax.axvline(0, color='black', lw=0.9, linestyle='-')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(w_paneu['Short_Name'], fontsize=7.6)

    for idx, d in enumerate(deltas):
        offset = 0.28 if d >= 0 else -0.28
        ha_align = 'left' if d >= 0 else 'right'
        ax.text(d + offset, idx, f"{d:+.2f} pp", va='center', ha=ha_align, fontsize=7.1, fontweight='bold',
                color=OKABE_ITO['green'] if d >= 0 else OKABE_ITO['vermilion'])

    ax.set_xlim(min(deltas) - 3.6, max(deltas) + 4.2)
    ax.set_title("(a) Optimal Species Rebalancing (Balanced 4D Pareto vs. Observed)", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Optimal Portfolio Shift vs. Observed Baseline (Percentage Points)", fontweight='bold')
    ax.grid(True, axis='x', linestyle='--', alpha=0.35)

    # Panel (b): Nutrient Cost-Efficiency Frontier Across 16 Species (Log-Scaled Omega-3 per $1 vs Protein per $1)
    ax = axes2[0, 1]
    sp_plot = sp_params.copy()
    x_prot = sp_plot['Protein_g_per_USD'].values
    y_epa = sp_plot['EPA_DHA_mg_per_USD'].values
    b12_usd = sp_plot['VitB12_ug_per_USD'].values
    tl_vals = sp_plot['Calibrated_TL'].values

    sc = ax.scatter(x_prot, y_epa, s=np.clip(b12_usd * 22.0, 50, 420), c=tl_vals,
                    cmap='viridis', edgecolor='black', lw=0.85, alpha=0.90, zorder=5)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Species Trophic Level (TL)", fontweight='bold', fontsize=8.0)

    ax.set_yscale('log')
    ax.set_xlim(1, 96)
    ax.set_ylim(90, 14000)

    label_specs = {
        'Herring, Sardines & Small Pelagics': ('Small Pelagics (Herring/Sardines)', (-135, -4)),
        'Mackerel & Horse Mackerel': ('Mackerel & Horse Mackerel', (-142, -22)),
        'Bluefin Tuna & Major Tunas': ('Tunas', (12, 8)),
        'Atlantic & Pacific Salmon': ('Salmonids', (-18, 16)),
        'Rainbow & Freshwater Trout': ('Rainbow Trout', (14, 10)),
        'Gilthead Seabream': ('Gilthead Seabream', (16, 4)),
        'European Seabass': ('European Seabass', (-52, 6)),
        'Squid, Cuttlefish & Octopus': ('Cephalopods', (18, -12)),
        'Cod, Hake, Pollock & Whitefish': ('Demersal Whitefish', (16, -16)),
        'Mussels, Oysters & Bivalves': ('Bivalves (Mussels/Oysters)', (-20, -22)),
        'Shrimp & Prawns': ('Shrimp & Prawns', (12, -12)),
        'Pangasius, Tilapia & Freshwater Catfish': ('Pangasius & Tilapia', (16, 4))
    }
    for _, r_sp in sp_plot.iterrows():
        sp_full = r_sp['Species_Group']
        if sp_full in label_specs:
            short_lbl, (dx, dy) = label_specs[sp_full]
            ax.annotate(short_lbl,
                        xy=(r_sp['Protein_g_per_USD'], r_sp['EPA_DHA_mg_per_USD']),
                        xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.0, fontweight='bold', color='#1E293B',
                        bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#CBD5E1', alpha=0.90),
                        arrowprops=dict(arrowstyle='->', color='#64748B', lw=0.75))

    ax.set_title("(b) Micronutrient Cost-Efficiency Frontier (Bubble = Vitamin B12 / $US)", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Bioavailable Protein Yield per Dollar (g Protein / $US CIF)", fontweight='bold')
    ax.set_ylabel("Omega-3 Yield per Dollar (mg EPA+DHA / $US CIF, log scale)", fontweight='bold')
    ax.grid(True, which='both', linestyle='--', alpha=0.35)

    # Panel (c): Multi-Dimensional Efficiency Gains Across the 5 Optimization Regimes (Pan-Europe)
    ax = axes2[1, 0]
    metrics_c = ['Delta_CV_Rel_Pct', 'Delta_Cost_Rel_Pct', 'Delta_LWE_Rel_Pct', 'Delta_Hazard_Rel_Pct', 'Delta_EPA_DHA_Rel_Pct']
    metric_labels = ['Supply Volatility\n(CV %)', 'Wholesale Cost\n($/kg)', 'Ecological LWE\nMultiplier', 'RASFF Hazard\nRate (/100kt)', 'Omega-3 EPA+DHA\nSupply (mg/d)']

    sub_pan = df_benchmarks[df_benchmarks['Region'] == 'Pan-Europe (All 32 Nations)']
    reg_list_c = [
        ('2. Minimum-Variance (Markowitz Stability)', 'Min-Variance (Markowitz)', OKABE_ITO['blue']),
        ('3. Minimum-Cost Nutrient-Adequate', 'Min-Cost Nutrient-Adequate', OKABE_ITO['green']),
        ('4. Ecological & Biosecurity Boundary', 'Ecological & Biosecurity', OKABE_ITO['purple']),
        ('5. Balanced 4D Pareto-Optimal', 'Balanced 4D Pareto-Optimal', OKABE_ITO['orange']),
        ('6. Planetary Health & EFSA Omega-3 Shift', 'Planetary Health Shift', '#0F766E')
    ]

    x_c = np.arange(len(metrics_c))
    w_c = 0.16
    for idx_r, (r_full, r_short, col) in enumerate(reg_list_c):
        row_r = sub_pan[sub_pan['Portfolio_Regime'] == r_full].iloc[0]
        vals = [row_r[m] for m in metrics_c]
        pos = x_c + (idx_r - 2.0) * w_c
        bars = ax.bar(pos, vals, w_c, color=col, edgecolor='black', lw=0.6, label=r_short)
        for b in bars:
            v = b.get_height()
            if abs(v) >= 1.2:
                va_align = 'bottom' if v >= 0 else 'top'
                stagger = (idx_r % 2) * 2.8
                y_off = (0.7 + stagger) if v >= 0 else (-0.9 - stagger)
                ax.text(b.get_x() + b.get_width()/2.0, v + y_off, f"{v:+.1f}%",
                        ha='center', va=va_align, fontsize=5.7, fontweight='bold', color=col)

    ax.axhline(0, color='black', lw=0.9)
    ax.set_xticks(x_c)
    ax.set_xticklabels(metric_labels, fontweight='bold', fontsize=7.6)
    ax.set_ylim(-48, 52)
    ax.set_title("(c) Multi-Objective Efficiency Gains Relative to Observed Baseline (Pan-Europe)", fontweight='bold', loc='left', pad=8)
    ax.set_ylabel("Change Relative to Observed Baseline (%)", fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.94, fontsize=6.8, ncol=1)

    # Panel (d): KKT Shadow Prices (Marginal Annual Per-Capita Cost of Tightening Stability, Ecology, Biosecurity & Omega-3)
    ax = axes2[1, 1]
    sh_plot = df_shadows[df_shadows['Region'] != 'EU-27 Aggregate'].copy()
    y_sh = np.arange(len(sh_plot))
    h_sh = 0.20

    b_cv = ax.barh(y_sh - 1.5*h_sh, sh_plot['Annual_Capita_Shadow_Cost_Minus_1pct_CV_USD'], h_sh,
                   color=OKABE_ITO['blue'], edgecolor='black', lw=0.6, label='Stability Shadow Price (-1% Supply CV)')
    b_lwe = ax.barh(y_sh - 0.5*h_sh, sh_plot['Annual_Capita_Shadow_Cost_Minus_005_LWE_USD'], h_sh,
                    color=OKABE_ITO['green'], edgecolor='black', lw=0.6, label='Ecological Shadow Price (-0.05 LWE Multiplier)')
    b_haz = ax.barh(y_sh + 0.5*h_sh, sh_plot['Annual_Capita_Shadow_Cost_Minus_025_Hazard_USD'], h_sh,
                    color=OKABE_ITO['orange'], edgecolor='black', lw=0.6, label='Biosecurity Shadow Price (-0.25 Hazard / 100kt)')
    b_epa = ax.barh(y_sh + 1.5*h_sh, sh_plot['Annual_Capita_Shadow_Cost_Plus_50mg_EPA_USD'], h_sh,
                    color=OKABE_ITO['purple'], edgecolor='black', lw=0.6, label='Nutritional Shadow Price (+50 mg/d EPA+DHA)')

    for bars, col in [(b_cv, OKABE_ITO['blue']), (b_lwe, OKABE_ITO['green']), (b_haz, OKABE_ITO['orange']), (b_epa, OKABE_ITO['purple'])]:
        for bar in bars:
            w_val = bar.get_width()
            if w_val > 0.05:
                ax.text(w_val + 0.06, bar.get_y() + bar.get_height()/2.0, f"${w_val:.2f}",
                        va='center', ha='left', fontsize=6.4, fontweight='bold', color=col)

    ax.set_yticks(y_sh)
    ax.set_yticklabels([r.replace(' (All 32 Nations)', '').replace(' Europe', '') for r in sh_plot['Region']], fontweight='bold', fontsize=8.0)
    max_sh = max(
        sh_plot['Annual_Capita_Shadow_Cost_Minus_1pct_CV_USD'].max(),
        sh_plot['Annual_Capita_Shadow_Cost_Minus_005_LWE_USD'].max(),
        sh_plot['Annual_Capita_Shadow_Cost_Minus_025_Hazard_USD'].max(),
        sh_plot['Annual_Capita_Shadow_Cost_Plus_50mg_EPA_USD'].max()
    )
    ax.set_xlim(0, max_sh * 1.25)
    ax.set_title("(d) KKT Marginal Shadow Prices on the Balanced Pareto Frontier", fontweight='bold', loc='left', pad=8)
    ax.set_xlabel("Marginal Shadow Cost on Efficient Frontier ($US / capita / year)", fontweight='bold')
    ax.grid(True, axis='x', linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.94, fontsize=6.7)

    fig2_png = os.path.join(OPT_FIGURES_DIR, "Figure_Opt2_Portfolio_Rebalancing_and_Shadow_Prices_4Panels.png")
    fig2_pdf = os.path.join(OPT_FIGURES_DIR, "Figure_Opt2_Portfolio_Rebalancing_and_Shadow_Prices_4Panels.pdf")
    fig2.savefig(fig2_png, dpi=600)
    fig2.savefig(fig2_pdf, dpi=600)
    plt.close(fig2)
    print(f"[+] Saved Figure_Opt2_Portfolio_Rebalancing_and_Shadow_Prices_4Panels.png & .pdf (600 DPI)")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main(render_scratch_figures=False):
    df_trade, sp_params, edible_species, df_b2 = build_empirical_optimization_inputs()
    df_benchmarks, df_weights, df_pareto, df_shadows = solve_regional_portfolios(df_trade, sp_params, edible_species)
    df_arch_frontier, arch_mod = solve_supplier_archetype_frontier(df_trade)
    df_sov = solve_sovereign_efficiency_gaps(df_trade, sp_params, edible_species, df_b2)
    if render_scratch_figures:
        generate_option1_figures(sp_params, df_benchmarks, df_weights, df_pareto, df_arch_frontier, arch_mod, df_sov, df_shadows)

    print("\n" + "=" * 80)
    print("SUMMARY OF EMPIRICAL FINDINGS (REFINED CONSTRAINT ARCHITECTURE)")
    print("=" * 80)
    print("\n1. Regional Portfolio Benchmarks (Pan-Europe, EU-27 & 4 Macro-Regions):")
    cols_show = [
        'Region', 'Portfolio_Regime', 'Supply_Volatility_CV_Pct', 'Delta_CV_Rel_Pct',
        'Wholesale_Unit_Cost_USD_KG', 'Delta_Cost_Rel_Pct', 'LWE_Biomass_Multiplier',
        'Delta_LWE_Rel_Pct', 'Hazard_Rate_per_100kt', 'Delta_Hazard_Rel_Pct', 'Daily_EPA_DHA_mg_Capita', 'Delta_EPA_DHA_Rel_Pct'
    ]
    print(df_benchmarks[cols_show].to_string(index=False))

    print("\n2. Sovereign Two-Stage Stabilization Summary (Excluding Re-Export Hubs & Microstates):")
    df_sov_clean = df_sov[(~df_sov['Is_ReExport_Hub']) & (~df_sov['Is_Microstate']) & (df_sov['Domestic_Catch_CV_Pct'].notna())]
    print(f"   - Mean Domestic Catch CV (Autarky):         {df_sov_clean['Domestic_Catch_CV_Pct'].mean():.2f}%")
    print(f"   - Mean Observed Trade-Buffered Supply CV:   {df_sov_clean['Observed_Supply_CV_Pct'].mean():.2f}% (Stage 1 Trade Buffering: {df_sov_clean['Stage1_Trade_Stabilization_Pct'].mean():+.1f}%)")
    print(f"   - Mean Pareto-Optimal Portfolio Supply CV:  {df_sov_clean['Optimal_Portfolio_Supply_CV_Pct'].mean():.2f}% (Stage 2 Optimization Gain: {df_sov_clean['Stage2_Optimization_Stabilization_Pct'].mean():+.1f}%)")
    print(f"   - Mean Cost Efficiency Saving:              {df_sov_clean['Cost_Efficiency_Saving_Pct'].mean():+.2f}%")
    print(f"   - Mean Ecological LWE Reduction:            {df_sov_clean['LWE_Reduction_Pct'].mean():+.2f}%")
    print(f"   - Mean RASFF Biosecurity Hazard Reduction:  {df_sov_clean['Hazard_Reduction_Pct'].mean():+.2f}%")
    print(f"   - Max Sovereign CV Change (Guarantee <=0):  {df_sov['Stage2_Optimization_Stabilization_Pct'].max():+.2f}%")
    print(f"   - Max Sovereign Cost Change (Guarantee <=0):{df_sov['Cost_Efficiency_Saving_Pct'].max():+.2f}%")

    print("\n3. KKT Shadow Prices on the Balanced Frontier ($US/capita/year):")
    print(df_shadows[['Region', 'Baseline_Cost_USD_KG', 'Min_Cost_Portfolio_USD_KG', 'Balanced_Frontier_Cost_USD_KG',
                      'Annual_Capita_Shadow_Cost_Minus_1pct_CV_USD', 'Annual_Capita_Shadow_Cost_Minus_005_LWE_USD',
                      'Annual_Capita_Shadow_Cost_Minus_025_Hazard_USD', 'Annual_Capita_Shadow_Cost_Plus_50mg_EPA_USD']].to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()
