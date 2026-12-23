# European Aquatic Food Trade Security: Replication Codebase

[![Release](https://img.shields.io/badge/Release-v1.1.0-0072B2.svg)](https://github.com/SezginTunca/european-aquatic-food-trade-security/releases/tag/v1.1.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24085138.svg)](https://doi.org/10.5281/zenodo.24085138)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

This repository contains the complete empirical replication pipeline, econometric models, machine learning ablation scripts, Round 1 validation modules, and 600 DPI figure generation scripts for the study:

> **Scenario-Based Rebalancing of European Seafood Sourcing Portfolios Enhances Supply Stability and Moderates Ecological and Notification Risks**  
> **Author:** Sezgin Tunca  
> *Frontiers in Sustainable Food Systems* (2026; Round 1 Major Revision, v1.1.0)  
> **Zenodo Archive:** [https://zenodo.org/records/24085138](https://zenodo.org/records/24085138) (DOI: `10.5281/zenodo.24085138`)  
> **GitHub Repository:** [https://github.com/SezginTunca/european-aquatic-food-trade-security](https://github.com/SezginTunca/european-aquatic-food-trade-security)

---

## 1. Study Overview

European aquatic food supply is sustained through a continental division of labor that separates domestic consumption from local harvest limits. Combining a 63-year macroeconomic trade series (1962–2024) with a 38-year bilateral species-processing customs network (1988–2025) across 32 European reporting economies (EU-27, Norway, Iceland, Switzerland, the United Kingdom, and Türkiye) and 16 edible commercial species groups, this codebase implements:

1. **Macroeconomic and Real Deflation Transitions:** Nominal and constant-2024-USD (US BLS CPI-U) turnover, physical volume growth, global human-food import shares, and processing unit-value spreads across the six-step processing ladder.
2. **Specialization and Intra-Industry Trade:** Leave-one-out Balassa Revealed Comparative Advantage (RCA) and Grubel-Lloyd / Greenaway-Hine-Milner (GHM) vertical versus horizontal intra-industry trade decompositions.
3. **Structural Gravity and Machine Learning Ablations:** Exporter-year/importer-year fixed-effects Poisson Pseudo-Maximum Likelihood (PPML) gravity, balanced 2015–2024 zero-flow grid estimation, unit-value versus quantity decomposition, and deduplicated 14-feature chronological holdout XGBoost/Random Forest benchmarks with TreeSHAP attributions.
4. **Official Food-Safety Notification Geography:** Exposure-adjusted Poisson and negative binomial models of 2,384 European Commission RASFF notifications (2016–2025), matching audits, and regulatory-regime disaggregations (intra-EU-27, EFTA/EEA, Türkiye, pre-/post-Brexit UK, and third countries).
5. **Apparent Supply Alignment and Volatility Stabilization:** Live-weight-aligned human-food supply balances excluding fishmeal/oil reduction products, sample sensitivity (`N = 32, 29, 25, 24, 23`), variance decomposition, two-way fixed-effects net-import shock-offsetting regressions, and edible protein/omega-3 density per wholesale dollar.
6. **Ecological Harvest Pressure and Historical Benchmarks:** Live-weight equivalent (LWE) displaced extraction, empirical FAO species-by-partner wild/farmed attribution, embodied forage-fish feed (FIFO) bounds, and comparable 1997 historical production benchmarks (14.87 MMT total; 13.38 MMT capture).
7. **Scenario-Based Portfolio Optimization and Stress Tests:** Constrained Markowitz-Pareto optimization over wholesale volume shares (`16` edible species groups and `8` supplier profiles) with Euler marginal risk contributions, instantaneous vs. finite-arc KKT shadow costs, continuous-time Ornstein-Uhlenbeck persistence, analytical Ledoit-Wolf shrinkage checks, 2017–2024 out-of-sample holdouts, 10,000-draw nutrient Monte Carlo uncertainty, post-waste intake proxies, and conservative one-sided endogenous price feedback.

---

## 2. Repository Architecture

```
european-aquatic-food-trade-security/
├── .zenodo.json             <- Zenodo metadata and DOI configuration (v1.1.0)
├── CITATION.cff             <- Machine-readable citation metadata (v1.1.0)
├── LICENSE                  <- MIT open-source license
├── README.md                <- Project documentation and replication guide
├── requirements.txt         <- Python dependencies
├── run_all.sh               <- Master replication orchestrator (--figures | --r1-validations | --all)
├── config/                  <- Country mappings, taxonomies, GIS geometries, and BLS CPI-U deflator
│   ├── european_country_mapping.csv
│   ├── ne_50m_euro_med_countries.geojson
│   ├── sitc_commodity_taxonomy.csv
│   ├── species_taxonomy_master.csv
│   └── us_cpi_u_annual.csv
├── data/                    <- Data directory (raw microdata excluded per data governance)
│   └── README.md            <- Custodian links, directory placement, and env-var overrides
├── tables/                  <- Bundled analytical outputs, Opt1-Opt11, and Table_R1_1..Table_R1_12 CSVs
│   ├── Table_1_European_Seafood_Macro_Panel_1962_2025.csv
│   ├── Table_9_ML_vs_Econometric_Gravity_Comparison.csv     <- Clean 14-feature R1 ablation
│   ├── Table_10_SHAP_Feature_Importance.csv                 <- Deduplicated 14-feature TreeSHAP
│   ├── Table_Opt1..Table_Opt11_*.csv                        <- Optimization & OU persistence outputs
│   ├── Table_R1_1_Macro_Nominal_vs_Real_1962_2024.csv       <- Nominal vs. real 2024 USD summary
│   ├── Table_R1_1_Macro_Annual_Nominal_vs_Real_1962_2024.csv
│   ├── Table_R1_1B_Global_Import_Shares_2015_2024.csv
│   ├── Table_R1_2_Reconciled_Food_Supply_Balances_32Nations.csv
│   ├── Table_R1_3_Supply_Shock_Offsetting_Panel_Tests.csv
│   ├── Table_R1_4_Extended_PPML_Gravity_and_UnitValue.csv
│   ├── Table_R1_5_ML_Holdout_Ablation_and_Clean_SHAP.csv
│   ├── Table_R1_5B_ML_Ablation_Comparison.csv
│   ├── Table_R1_6_RASFF_Matching_and_Regime_Sensitivity.csv
│   ├── Table_R1_7_Wild_Farmed_Attribution_and_FIFO_Sensitivity.csv
│   ├── Table_R1_8_Sourcing_vs_Supply_Validation.csv
│   ├── Table_R1_9_Pelagic_Bivalve_Tonnage_and_Quota_Audit.csv
│   ├── Table_R1_10_Constraint_Audit_and_OutOfSample_Holdout.csv
│   ├── Table_R1_11_Shrinkage_Delta_Sensitivity.csv
│   ├── Table_R1_12_Nutrient_Price_Hazard_Uncertainty.csv
│   └── Table_R1_Pelagic_Capture_Breakdown_2015_2024.csv
├── figures/                 <- Output directory for publication figures (600 DPI PNG & vector PDF)
└── scripts/                 <- Sequenced analysis, validation, and visualization scripts (01-16)
```

---

## 3. Sequenced Pipeline Scripts (`scripts/`)

| Script | Purpose & Methodological Scope |
| :--- | :--- |
| [`01_data_extraction_and_filtering.py`](scripts/01_data_extraction_and_filtering.py) | Harmonizes bilateral customs microdata (UN Comtrade HS-6 and Eurostat/BACI), maps species groups, and builds derived parquet panels using portable env-var-overridable paths. |
| [`02_compute_eu_econometric_indices.py`](scripts/02_compute_eu_econometric_indices.py) | Calculates leave-one-out Balassa RCA, Grubel-Lloyd / GHM intra-industry trade shares, unit values, and Herfindahl-Hirschman concentration (HHI). |
| [`03_network_centrality_and_modularity.py`](scripts/03_network_centrality_and_modularity.py) | Constructs directed bilateral trade networks, community modularity, hub/inflow centrality, and regional clusters. |
| [`04_advanced_ml_gravity_and_simulations.py`](scripts/04_advanced_ml_gravity_and_simulations.py) | Trains structural PPML gravity models and 14-feature chronological holdout ML models (XGBoost, Random Forest; excludes zero-variance pre-2019 `Post_2020_Brexit_COVID`) with TreeSHAP and shock simulations. |
| [`05_hazard_notifications.py`](scripts/05_hazard_notifications.py) | Models European Commission RASFF official notifications via additive and centered cross-partial interaction Poisson and negative binomial GLMs across species and trophic levels. |
| [`06_consumer_access.py`](scripts/06_consumer_access.py) | Analyzes national per-capita apparent supply decomposition, import dependency, price tiers, and volatility metrics. |
| [`07_harvest_pressure.py`](scripts/07_harvest_pressure.py) | Quantifies displaced marine harvest in live-weight equivalents (LWE), wild/farmed shares, and zero-import production benchmarks. |
| [`08_nutrient_supply.py`](scripts/08_nutrient_supply.py) | Computes edible protein, EPA+DHA, vitamin B12, and selenium availability delivered per wholesale dollar across species. |
| [`09_partner_matrix.py`](scripts/09_partner_matrix.py) | Builds the top-20 extra-European partner sourcing matrix and supplier-profile summaries. |
| [`10_extra_european_gravity.py`](scripts/10_extra_european_gravity.py) | Estimates structural PPML gravity restricted to extra-European trade corridors. |
| [`11_mirror_check.py`](scripts/11_mirror_check.py) | Audits CEPII BACI FOB versus UN Comtrade CIF mirror consistency across top-20 corridors. |
| [`12a_species_portfolio_optimization_engine.py`](scripts/12a_species_portfolio_optimization_engine.py) | Analytical-Jacobian SLSQP quadratic programming engine across 16 edible species groups, 6 regional aggregates, and 32 reporting economies (`Table_Opt1`–`Table_Opt11`, Euler MRC, KKT duals vs. finite-arc shadow costs, and Ornstein-Uhlenbeck persistence). |
| [`12_markowitz_pareto_portfolio_optimization.py`](scripts/12_markowitz_pareto_portfolio_optimization.py) | Evaluates species and 8-supplier-profile frontiers and renders Main Figure 9 and Supplementary Figures S11–S12 at 600 DPI. |
| [`13_generate_main_publication_figures.py`](scripts/13_generate_main_publication_figures.py) | Renders main publication Figures 1–8 at 600 DPI with Okabe-Ito palettes, real-2024-USD overlay (Figure 2a), official notification rates (Figure 6), and comparable 1997 historical benchmarks (Figure 8c). |
| [`14_generate_supplementary_figures.py`](scripts/14_generate_supplementary_figures.py) | Renders supplementary Figures S1–S10 including clean 14-feature TreeSHAP diagnostics (Figure S7, holdout `R² = 0.2929`). |
| [`15_r1_empirical_revisions.py`](scripts/15_r1_empirical_revisions.py) | Round 1 empirical validation suite (`Table_R1_1`–`Table_R1_7`): BLS CPI-U real USD deflation, global import shares, LWE-aligned human-food supply balances, panel shock-offsetting tests, HDFE PPML + zero-flow grid + unit-value decomposition, ML processing-ladder ablation, RASFF matching/regime audits, and FAO wild/farmed + FIFO bounds. |
| [`16_r1_optimization_validations.py`](scripts/16_r1_optimization_validations.py) | Round 1 optimization validation suite (`Table_R1_8`–`Table_R1_12`): sourcing-vs-supply validation, pelagic tonnage/quota audit, constraint relaxation and 2017–2024 out-of-sample holdout, analytical Ledoit-Wolf shrinkage sensitivity, 10,000-draw nutrient uncertainty, post-waste deductions, and conservative one-sided endogenous price feedback. |

---

## 4. Installation & Environment Setup

```bash
git clone https://github.com/SezginTunca/european-aquatic-food-trade-security.git
cd european-aquatic-food-trade-security

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ and Git.

---

## 5. Replication Instructions

### Option A: Immediate Figure & Optimization Replication (Bundled Tables)

All pre-computed analytical tables (including Round 1 `Table_R1_1`–`Table_R1_12`) are bundled in `tables/`, enabling immediate figure replication without raw customs microdata:

```bash
./run_all.sh --figures
```

Outputs are written to `figures/` (600 DPI `.png` and vector `.pdf`).

### Option B: Round 1 Validation Suite (Requires Derived Panels)

```bash
./run_all.sh --r1-validations
```

### Option C: Full End-to-End Pipeline from Raw Microdata

1. Download public custodian data as documented in [`data/README.md`](data/README.md) (or pass `SEAFOOD_SPECIES_SOURCE_DIR`, `FAO_DATA_DIR`, etc.).
2. Execute:

```bash
./run_all.sh --all
```

---

## 6. Data Governance & Access

Raw bilateral microdata files are **not** bundled in this repository. All primary datasets are accessible from public custodians:

- **UN Comtrade Database:** [https://comtradeplus.un.org/](https://comtradeplus.un.org/)
- **CEPII BACI World Trade Database:** [http://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37](http://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37)
- **FAO Fisheries and Aquaculture Statistics (FishStatJ & FAOSTAT):** [https://www.fao.org/fishery/en/statistics](https://www.fao.org/fishery/en/statistics)
- **European Commission RASFF & FAO GLOBEFISH:** [https://food.ec.europa.eu/food-safety/rasff_en](https://food.ec.europa.eu/food-safety/rasff_en) / [https://www.fao.org/in-action/globefish/en/](https://www.fao.org/in-action/globefish/en/)
- **FishBase & SeaLifeBase:** [https://www.fishbase.org/](https://www.fishbase.org/)

See [`data/README.md`](data/README.md) for field mappings and environment-variable configuration.

---

## 7. Citation

```bibtex
@article{tunca2026continental,
  author    = {Tunca, Sezgin},
  title     = {Scenario-Based Rebalancing of European Seafood Sourcing Portfolios Enhances Supply Stability and Moderates Ecological and Notification Risks},
  journal   = {Frontiers in Sustainable Food Systems},
  year      = {2026},
  doi       = {10.5281/zenodo.24085138},
  url       = {https://github.com/SezginTunca/european-aquatic-food-trade-security}
}
```

---

## 8. License

This project is licensed under the terms of the [MIT License](LICENSE).
