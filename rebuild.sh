#!/usr/bin/env bash
# Rebuilds every result of the paper and the supplement from the data files.
set -euo pipefail
cd "$(dirname "$0")"
export LOCKER_ROOT="$PWD"
rm -f results_rev.json tau_fit_hyb.json sites_cache.npz
python popweight.py warsaw_pop.csv.gz
python run_rev.py base owner scan twopart disc regimes size sep rhohet robust ownsize volume colo missing
python check_volume.py
python check_tours.py
# census validation needs the operator's list, which is not redistributed (see README.md):
if [ -f inpost_points.csv ]; then python check_census.py inpost_points.csv; fi
python fig_access.py fig_access.pdf
# checks of the formulas of Section 4 (independent of the data); the second writes proof_checks/refute_closed_forms.json
python proof_checks/refute_props.py
python proof_checks/refute_closed_forms.py
python make_supp.py supp.tex
