# Access pricing and carrier participation in open parcel locker networks: data and code

This folder reproduces every number, table, and figure of the paper and of its supplementary material.

## Contents

| File | Purpose |
|---|---|
| `warsaw_lockers.geojson` | Census of parcel lockers in the region (OpenStreetMap points with operator or brand tags) |
| `warsaw_pop.csv.gz` | Population grid of the region (Global Human Settlement Layer, 100 m cells) |
| `popweight.py` | Builds `popgrid.npz`: population inside the convex hull of the lockers and the population-weighted recipient sample (seed 11) |
| `hyb.py` | The calibrated model: a carrier-agnostic network beside the carriers' own networks, listing margins, offers, thresholds, equilibria, the owner's fee, welfare |
| `siting.py` | Sites of the shared network under the three siting rules (seeds 1000, 1001, 1002) |
| `run_rev.py` | Runs all stages and writes `results_rev.json` |
| `check_volume.py` | Finite-difference checks of the volume derivatives (Corollary 1); writes `check_volume.json` |
| `check_tours.py` | Routed tours (LKH, package `elkai`) against the continuous approximation; writes `check_tours.json` |
| `inpost_extract.py` | Turns saved pages of InPost's published list of points into one table (code, coordinates, type, status); see "Census validation" below |
| `check_census.py` | Matches the census of InPost lockers to the operator's list and reruns the model with the operator's list; writes `check_census.json` (included) |
| `fig_access.py` | Draws the figure of the case study from the result files |
| `make_supp.py` | Writes `supp.tex` from the result files (`supp_preamble.tex`, `supp_calibration.tex` are its fixed text) |
| `audit_numbers.py` | Recomputes every cell of the result tables of the paper from the result files and compares it with `main.tex` (usage: `python audit_numbers.py main.tex`) |
| `proof_checks/refute_props.py` | Tests Propositions 1, 2, and 7 by brute force on random sets of plans, with the threshold in exact rational arithmetic |
| `proof_checks/refute_closed_forms.py` | Tests Propositions 3 to 6, Lemma 1, and Corollary 1 on random, boundary, and degenerate parameter values of the uniform model, against brute-force computation from the definitions; writes `proof_checks/refute_closed_forms.json` (included), which `make_supp.py` reads |
| `results_rev.json`, `check_volume.json`, `check_tours.json`, `check_census.json`, `tau_fit_hyb.json` | Result files as used in the paper |

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `scikit-learn`, `shapely`, `pyproj`, `matplotlib`, and `elkai` (only for `check_tours.py`).

## Rebuild

```
bash rebuild.sh
```

The script builds the recipient sample, fits the inconvenience of home delivery to the observed locker share of the largest carrier, runs all stages, the two checks, the figure, and the supplement. The stages take about one and a half hours on two cores and need about 3 GB of memory. Each stage can be run alone, for example `python run_rev.py base owner`. The two scripts in `proof_checks` are independent of the data and of the model code, need only `numpy` and `scipy`, and run in about one minute; they print the number of cases and of failures for each statement tested.

## Stages of `run_rev.py`

`base` thresholds and their decomposition over route separation; `owner` surplus-maximizing and welfare-maximizing fees; `scan` fee scan and the cost-recovery problem; `twopart` two-part tariff; `disc` carrier-specific fees; `regimes` selective listing, full listing, exclusive use; `size` size and siting of the shared network; `sep` structural separation; `rhohet` route separation by carrier; `robust` sensitivity to costs, preferences, externality, volumes, and the tour constant; `ownsize` the largest carrier with part of its own network; `volume` thresholds by volume; `colo` co-located machines; `missing` lockers missing from the census.

## Census validation

The operator's list of points is not redistributed here. To repeat the check of the supplementary material:

1. Open `https://api-pl-points.easypack24.net/v1/points?province=mazowieckie&per_page=500&page=1` in a browser and save the page as `inpost_p1.json`; repeat for `page=2`, `page=3`, and so on, up to the value of `total_pages` shown at the start of the page.
2. Run `python -I inpost_extract.py inpost_points.csv inpost_p1.json inpost_p2.json ...`.
3. Run `python check_census.py inpost_points.csv`.

The list changes over time, so a later download gives slightly different counts from those in the paper, which uses the list of 13 November 2026. `check_census.json` holds the results of that date and is read by `make_supp.py`.

## Conventions

Distances are straight-line distances in kilometers; money is in euros; a period is one day. Carrier labels follow the operator tags of the census (`Poczta` is Poczta Polska, `ORLEN` is ORLEN Paczka).
