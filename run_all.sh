#!/usr/bin/env bash
# ==============================================================================
# Replication Orchestrator: European Aquatic Food Trade Security (v1.1.0)
# Frontiers in Sustainable Food Systems (2026)
# Author: Sezgin Tunca (University of Southern Denmark)
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================================================"
echo "European Aquatic Food Trade Security - Replication Codebase (v1.1.0)"
echo "========================================================================"

MODE="${1:---all}"

run_figures() {
    echo ""
    echo ">>> Step 1/3: Running Markowitz-Pareto Portfolio Figures 9, S11, S12 (Script 12)..."
    python3 scripts/12_markowitz_pareto_portfolio_optimization.py

    echo ""
    echo ">>> Step 2/3: Generating Main Publication Figures 1-8 (Script 13)..."
    python3 scripts/13_generate_main_publication_figures.py

    echo ""
    echo ">>> Step 3/3: Generating Supplementary Figures S1-S10 (Script 14)..."
    python3 scripts/14_generate_supplementary_figures.py

    echo ""
    echo "[OK] All publication figures generated in figures/."
}

run_r1_validations() {
    if [ ! -d "data/derived" ] || [ ! -f "data/derived/eu_species_bilateral_panel.parquet" ]; then
        echo "[ERROR] Derived parquet panels not found in data/derived/."
        echo "        Download raw microdata per data/README.md and run Script 01 first."
        exit 1
    fi
    echo ""
    echo ">>> Running Round 1 Empirical Re-Estimation Suite (Script 15)..."
    python3 scripts/15_r1_empirical_revisions.py

    echo ""
    echo ">>> Running Round 1 Optimization Validation Suite (Script 16)..."
    python3 scripts/16_r1_optimization_validations.py

    echo ""
    echo "[OK] Round 1 validation tables updated in tables/."
}

run_full_pipeline() {
    echo ""
    echo ">>> Executing full econometric, ML, validation, and figure pipeline (Scripts 01-16)..."
    echo "NOTE: Script 01 requires raw UN Comtrade, FAO, and WTO microdata (see data/README.md)."

    scripts=(
        "01_data_extraction_and_filtering.py"
        "02_compute_eu_econometric_indices.py"
        "03_network_centrality_and_modularity.py"
        "04_advanced_ml_gravity_and_simulations.py"
        "05_hazard_notifications.py"
        "06_consumer_access.py"
        "07_harvest_pressure.py"
        "08_nutrient_supply.py"
        "09_partner_matrix.py"
        "10_extra_european_gravity.py"
        "11_mirror_check.py"
        "15_r1_empirical_revisions.py"
        "16_r1_optimization_validations.py"
        "12_markowitz_pareto_portfolio_optimization.py"
        "13_generate_main_publication_figures.py"
        "14_generate_supplementary_figures.py"
    )

    for s in "${scripts[@]}"; do
        echo ""
        echo ">>> Executing scripts/$s..."
        python3 "scripts/$s"
    done

    echo ""
    echo "[OK] Full pipeline execution completed successfully."
}

case "$MODE" in
    --figures|--figures-only)
        run_figures
        ;;
    --r1-validations|--validations)
        run_r1_validations
        ;;
    --all|--pipeline)
        if [ ! -d "data/derived" ] || [ ! -f "data/derived/eu_species_bilateral_panel.parquet" ]; then
            echo ""
            echo "[INFO] Raw microdata / derived parquet files not detected in data/derived/."
            echo "[INFO] Running figures using bundled analytical tables..."
            run_figures
        else
            run_full_pipeline
        fi
        ;;
    *)
        echo "Usage: ./run_all.sh [--figures | --r1-validations | --all]"
        exit 1
        ;;
esac
