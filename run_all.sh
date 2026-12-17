#!/usr/bin/env bash
# run_all.sh -- regenerate every number, table and figure of Sec. VI and
# Appendices E and F of the paper, in dependency order.
#
#   bash data/download_data.sh     # once: fetch the DNS statistics
#   bash run_all.sh                # about 2 hours on a laptop
#
# Results go to data/ (json, npy), figures to figures/.
# Python 3 with numpy, scipy, sympy and matplotlib (requirements.txt);
# Fig. 1 also needs a LaTeX installation.
set -euo pipefail
cd "$(dirname "$0")/scripts"

run() { echo "=== $1"; python3 "$1"; }

# Sec. VI B: channel and Couette profiles (Table II, Fig. 2)
run profiles_dns.py
run profiles_grid.py
run profiles_cdf.py
# Sec. VI C: ducts (Table III, Fig. 3)
run ducts_dns.py
run ducts_cosine_exact.py
# Sec. VI D: guaranteed counts (Table IV, Fig. 4)
run guaranteed_profiles.py
run plugin_ducts.py
run guaranteed_cosine_profiles.py
run oracle_cosine_model_profiles.py
run check_duct_seminorms.py
run guaranteed_cosine_ducts.py
run fair_comparison.py
# Sec. VI E: end-to-end simulation (Fig. 5)
run endtoend.py
# Appendix E: the scaling factor beta(P_m) = 1
run verify_beta.py
# Figures
run make_wall_figures.py
run make_endtoend_figure.py
if command -v latex >/dev/null 2>&1; then
    run make_schematic_figure.py
else
    echo "=== make_schematic_figure.py skipped: Fig. 1 needs LaTeX"
fi
