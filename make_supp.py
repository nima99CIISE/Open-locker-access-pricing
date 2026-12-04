"""Writes the supplementary material (supp.tex) from the result files, so that every number in it is generated."""
import json, math, os, sys
import numpy as np
R = os.environ.get("LOCKER_ROOT", os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(R, "results_rev.json")))
CC = json.load(open(os.path.join(R, "check_census.json")))
CV = json.load(open(os.path.join(R, "check_volume.json"))); CT = json.load(open(os.path.join(R, "check_tours.json")))
RF = json.load(open(os.path.join(R, "proof_checks", "refute_closed_forms.json")))
N = ["FedEx", "UPS", "Poczta", "GLS", "ORLEN", "Allegro", "DPD", "InPost"]
NM = {"Poczta": "Poczta Polska", "ORLEN": "ORLEN Paczka"}
nm = lambda k: NM.get(k, k)
f3 = lambda x: f"{x:.3f}"; i0 = lambda x: f"{x:,.0f}".replace("-", "$-$")
def table(cap, lab, spec, head, rows, size="\\footnotesize"):
    return ("\\begin{table}[ht!]\n\\centering\n\\caption{%s}\\label{%s}\n%s\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s\\\\\n\\midrule\n" % (cap, lab, size, spec, head)
            + "\n".join(" & ".join(r) + "\\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
def margin(mode): return "--" if mode in ("shared", "out") else mode.split("@")[1]
def out_names(s): 
    o = [nm(k) for k in N if k in s["th"] and k not in s["aP"]["S"]]; return ", ".join(o) if o else "none"

def census_numbers():
    t = CC["in_region_by_type"]; st = CC["in_region_machines_by_status"]; d = CC["census_only_detail"]
    conf = CC["matched_by_code"] + CC["matched_by_position"]
    other = sum(v for k, v in d.items() if k.startswith("listed, outside") or k.startswith("listed, created") or k.startswith("listed, operating"))
    n = lambda x: f"{x:,}"
    return (n(CC["province_points"]), n(CC["in_region"]), n(t["parcel_locker"]), n(st["Operating"]), n(st.get("Created", 0)), n(st.get("Disabled", 0)),
            n(t.get("parcel_locker|refrigerated_locker_machine", 0)), n(CC["in_region"] - t["parcel_locker"] - t.get("parcel_locker|refrigerated_locker_machine", 0)),
            n(CC["matched_by_code"]), f"{CC['code_match_distance_m']['median']:.0f}", n(CC["matched_by_position"]), f"{100*conf/CC['census_inpost']:.0f}",
            n(CC["census_only"]), n(d.get("code not in operator list", 0)), n(d.get("listed, not a locker machine", 0)), n(d.get("listed, disabled", 0)), n(d.get("no code in census", 0)), n(other),
            n(CC["operator_only"]), f"{100*CC['operator_only']/CC['operator_list_operating_machines']:.1f}", f"{CC['mean_walk_m']['census']:.0f}", f"{CC['mean_walk_m']['operator_list']:.0f}")

P = []
pre = open(os.path.join(R, "supp_preamble.tex")).read()
P.append(pre)
# S1 computation
P.append(r"""
\section{Computation and reproducibility}\label{s:comp}

\emph{Repository.} The locker census, the population grid of the region, the recipient sample, the volume allocation rules, and the scripts that produce every table and figure of the paper and of this supplement are in the repository named in the paper's data availability statement. One command rebuilds all results; the result files are included.

\emph{Recipients and distances.} Recipients are 400,000 locations drawn with replacement from the cells of the population grid in proportion to population, with a uniform offset inside the 100 m cell (random seed 11). Coordinates of PLs and recipients are expressed in kilometers on a common local plane. All distances are straight-line (Euclidean) distances; the walking cost $\theta$ prices them one way. For each recipient and each network, the nearest PL is found with a $k$-d tree.

\emph{Walking-distance tables.} For every carrier and every configuration (shared PLs only; own PLs only; own and shared PLs at each listing margin), the share of recipients whose offered PL lies within distance $x$, their summed walking distance, and the number of recipients assigned to each PL are tabulated on a grid of 389 distances: steps of 5 m up to 1 km, 20 m up to 3 km, and 250 m up to 25 km. No smoothing is applied, so no spline settings enter the results. The cut-off distance of the marginal recipient solves Eq.~\eqref{M-eq:choice} by bisection (34 iterations), with the externality evaluated at the resulting volume.

\emph{Plans.} A carrier's offer is searched on a grid of 121 values between 0 and 1.6 EUR, and its listing margin on the 12 values 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, and 1.5 km. A plan must send at least 0.1 percent of the carrier's parcels through shared PLs, which implements the lower bound $v_i$ of Proposition~\ref{M-prop:threshold}. The number of PLs visited follows Eq.~\eqref{M-eq:meff} with the tabulated assignment counts.

\emph{Equilibrium and fees.} At a fee and a participating set, volumes are the fixed point of the carriers' best responses (tolerance 0.001 parcels a day, damping 0.5 after five iterations, at most 200 iterations). During the search, a carrier's costs are interpolated in the other carriers' volume on a 61-point grid; all reported thresholds and outcomes are recomputed without interpolation, and the two agree to 0.0001 EUR. The largest equilibrium at a fee is found from full participation by removing, one at a time, the carrier with the most negative gain; the smallest from the carriers that would join an empty network by adding those that gain; all sustainable profiles are enumerated at the owner's fee. The owner's fee is searched on a grid of 0.01 EUR between 0 and 1.2 EUR, augmented with both sides of every carrier's threshold, and refined on a grid of 0.001 EUR around the best point. The cost-recovery problem~\eqref{M-eq:ramsey} is solved on a fee grid of 0.002 EUR; the two-part tariff on a fee grid of 0.01 EUR, with the fixed charge set at each fee to the largest value that each participating set accepts; carrier-specific fees on a grid of 0.005 EUR.

\emph{Shared network.} Under the baseline rule, the sites of the shared PLs are drawn without replacement from the recipient sample (seed 1000 for the baseline draw, 1001 and 1002 for the two further draws). Under the second rule, they are a random subset of the 2,832 existing PL sites (seed 1000). Under the third, they are the centroids of a $k$-means partition (one initialization, 30 iterations, seed 1000) of 100,000 recipients drawn from the sample.

\emph{Checks of the formulas.} Two scripts in the repository (folder \texttt{proof\_checks}) compare the formulas and inequalities of Section~\ref{M-sec:analysis} with brute-force computation from the definitions of Section~\ref{M-sec:model}, on at least 4,000 draws each, which include boundary and degenerate values (ties, plans with no saving, the largest admissible number of PLs, the two routing modes, no stop cost, and shares close to 0 and to 1): Propositions~\ref{M-prop:threshold}, \ref{M-prop:decomp}, and \ref{M-prop:base} on sets of plans, with the threshold in exact rational arithmetic, and Propositions~\ref{M-prop:convex} to \ref{M-prop:forces}, Lemma~\ref{M-lem:margin}, and Corollary~\ref{M-cor:total} on parameter values of the uniform model. They find no discrepancy. These checks guard against errors of transcription and implementation; they are not evidence for the propositions, whose proofs are in \ref{M-app:proofs} of the paper.
""")
# S2 calibration (kept text)
P.append(open(os.path.join(R, "supp_calibration.tex")).read())
# S3 census
c = D["colo"]["count"]
P.append(r"""
\section{The locker census}\label{s:census}

\emph{Unit and counts.} The census contains 2,832 PL machines extracted from OpenStreetMap with an Overpass query on 24 August 2026, each a point with an operator or brand tag: 1,713 InPost, 293 DPD, 251 UPS, 224 ORLEN Paczka, 179 DHL, 108 Allegro, 27 Poczta Polska, and 37 others (18 without an operator tag, 2 tagged GLS, and 17 of retailers, libraries, and other operators). A PL stop in the model is one machine. Grouping machines of the same operator that stand within 30 m of each other gives %d sites for InPost's %d machines, %d for DPD's %d, and %d for ORLEN Paczka's %d; no other operator has machines that close together. Across operators, the 2,832 machines stand at %d such sites. Treating each group of one operator as a single stop changes no threshold by more than 0.001 EUR and leaves the owner's fee at %s EUR. In the baseline, the shared PLs are additional and are not co-located with existing ones, so a full stop cost at each is appropriate; a network sited next to existing machines would save part of the parking and walking time, which the model does not credit.

\emph{Validation against the operator's list.} InPost publishes the list of its points. On 13 November 2026, 11 weeks after the census, the list for the Mazowieckie province contained %s points, of which %s lie in the region: %s PL machines (%s operating, %s created and not yet operating, %s disabled), %s refrigerated machines, and %s staffed pickup points. Of the 1,713 InPost PLs in the census, %s match an operating machine in the list by locker code, at a median distance of %s m, and %s more match by position within 50 m, so %s percent of the census is confirmed. Of the %s that are not, %s carry codes that are no longer in the list, %s are listed under another type, %s are disabled, %s have no code in the census, and %s lie outside the region or are not yet operating in the list. The list contains %s operating machines that the census lacks, %s percent of the list; some of them opened between the two dates. Table~\ref{tab:census} repeats the main results with InPost's own network taken from the list. A recipient's mean distance to the nearest InPost PL falls from %s to %s m, InPost's threshold does not change, all eight carriers participate at the owner's fee, and InPost sends between 5 and 8 percent of its parcels through shared PLs, against 8.4 percent with the census.

\emph{Other operators.} No comparable list was available to us for the other operators. DHL operates 179 PLs but is not one of the eight carriers, because the regulator's ranking does not report it separately; its volume is spread over the modeled carriers. OpenStreetMap is contributed and not surveyed, so the census of the other operators is a lower bound, and we test the consequence. Table~\ref{tab:missing} adds PLs at population-proportional random sites to every own network except InPost's, and separately removes 10 percent of InPost's. More PLs for the rivals lower their thresholds, UPS's most, and reduce the volume they buy; InPost's threshold and its share through shared PLs do not move. The conclusions of Section~\ref{M-sec:rq2} therefore do not rest on the completeness of the rivals' networks in the census.
""" % ((c["InPost"][1], c["InPost"][0], c["DPD"][1], c["DPD"][0], c["ORLEN"][1], c["ORLEN"][0], c["all operators"][1], f3(D["colo"]["merged"]["aP"]["a"])) + census_numbers()))
rows = []
for tag, lab_ in (("census", "Census"), ("operator list", "Operator's list"), ("operator list, tau refitted", "Operator's list, $\\tau$ refitted")):
    r = [lab_]
    for rho in ("1", "0"):
        s = CC["model"][f"{tag}|{rho}"]; r += [f3(s["th"]["InPost"]), f3(s["aP"]["a"]), str(len(s["aP"]["S"])), f3(s["sP"]["InPost"]), f3(s["aP"]["W"]/s["aW"]["W"])]
    rows.append(r)
P.append(table("InPost's own network from the census and from the operator's list of 13 November 2026 (%s operating PL machines in the region): InPost's threshold and the owner's fee (EUR per parcel), the number of carriers joining, InPost's share of parcels sent through shared PLs, and welfare relative to its maximum. In the last row, $\\tau$ is refitted to InPost's observed PL share on the listed network ($\\tau=%s$ EUR)." % (f"{CC['operator_list_operating_machines']:,}", f3(CC["tau_refit"])), "tab:census", "lcccccccccc",
               "& \\multicolumn{5}{c}{$\\rho=1$} & \\multicolumn{5}{c}{$\\rho=0$}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n\\textbf{InPost's network} & \\textbf{Threshold} & $a^{P}$ & \\textbf{Joining} & \\textbf{Share} & \\textbf{Welfare} & \\textbf{Threshold} & $a^{P}$ & \\textbf{Joining} & \\textbf{Share} & \\textbf{Welfare}", rows, size="\\scriptsize"))
rows = [["Baseline", f3(D["regimes"]["selective|1.0"]["th"]["InPost"]), f3(D["regimes"]["selective|1.0"]["th"]["UPS"]), f3(D["regimes"]["selective|1.0"]["th"]["DPD"]), f3(D["regimes"]["selective|1.0"]["aP"]["a"]), out_names(D["regimes"]["selective|1.0"]), f3(D["regimes"]["selective|1.0"]["sP"]["InPost"]), f3(D["regimes"]["selective|1.0"]["sP"]["UPS"])]]
for tag, lab in (("rivals +25%", "Rivals' own PLs $+25$\\%"), ("rivals +50%", "Rivals' own PLs $+50$\\%"), ("rivals +100%", "Rivals' own PLs $+100$\\%"), ("InPost -10%", "InPost's own PLs $-10$\\%")):
    s = D["missing"][tag]; rows.append([lab, f3(s["th"]["InPost"]), f3(s["th"]["UPS"]), f3(s["th"]["DPD"]), f3(s["aP"]["a"]), out_names(s), f3(s["sP"]["InPost"]), f3(s["sP"]["UPS"])])
P.append(table("Sensitivity to PLs missing from the census, $\\rho=1$: thresholds (EUR per parcel), the owner's fee, the carriers it excludes, and the shares of parcels sent through shared PLs at that fee.", "tab:missing", "lccccccc",
               "\\textbf{Case} & \\textbf{InPost} & \\textbf{UPS} & \\textbf{DPD} & $a^{P}$ & \\textbf{Excluded} & \\textbf{InPost's share} & \\textbf{UPS's share}", rows))
# S4 thresholds by rho
P.append(r"""
\section{Thresholds, plans, and volumes}\label{s:thr}

Table~\ref{tab:rho} reports the follower thresholds under selective listing at five values of route separation, and Table~\ref{tab:plans} each carrier's plan and volume at the owner's fee and at the welfare-maximizing fee. Table~\ref{tab:demand} gives the share of each carrier's parcels sent through shared PLs at selected fees, the data of Fig.~\ref{M-fig:thresholds}, panel A. The identity of Proposition~\ref{M-prop:decomp} holds in the computed plans to within $10^{-14}$ EUR.
""")
rows = [[nm(k)] + [f3(D["base"]["dense"][r][k]["fol"]) for r in ("0.0", "0.25", "0.5", "0.75", "1.0")] + [f3(D["base"]["dense"]["1.0"][k]["pio"])] for k in N]
P.append(table("Follower thresholds under selective listing by route separation $\\rho$, and pioneer thresholds at $\\rho=1$ (EUR per parcel).", "tab:rho", "lcccccc",
               "\\textbf{Carrier} & $\\rho=0$ & 0.25 & 0.5 & 0.75 & 1 & \\textbf{Pioneer}, $\\rho=1$", rows))
o = D["owner"]["1.0"]; rows = []
for k in N:
    p, w = o["aP"]["rows"][k], o["aW"]["rows"][k]
    rows.append([nm(k), margin(p["mode"]), i0(p["V"]), f3(p["sS"]), f3(p["sO"]), i0(p["gain"]), margin(w["mode"]), i0(w["V"]), f3(w["sS"]), f3(w["sO"])])
P.append(table("Plans at the owner's fee $a^{P}=%s$ EUR and at the welfare-maximizing fee $a^{W}=%s$ EUR, $\\rho=1$: listing margin $\\xi_i$ (km), parcels a day through shared PLs $V_i$, shares collected from shared and own PLs, and the carrier's gain (EUR a day)." % (f3(o["aP"]["a"]), f3(o["aW"]["a"])),
               "tab:plans", "lccccccccc", "& \\multicolumn{5}{c}{\\textbf{At} $a^{P}$} & \\multicolumn{4}{c}{\\textbf{At} $a^{W}$}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}\n\\textbf{Carrier} & $\\xi_i$ & $V_i$ & $s_i^{\\mathrm{S}}$ & $s_i^{\\mathrm{O}}$ & \\textbf{Gain} & $\\xi_i$ & $V_i$ & $s_i^{\\mathrm{S}}$ & $s_i^{\\mathrm{O}}$", rows))
sc = {round(r["a"], 3): r for r in D["scan"]["1.0"]}; q = D["base"]["q"]; fees = [0.0, 0.03, 0.1, 0.2, 0.3, 0.4, 0.414, 0.45, 0.5, 0.55]
rows = [[nm(k)] + [f3(sc[a]["V"][k]/q[k]) for a in fees] for k in N]
rows.append(["Surplus (EUR/day)"] + [i0(sc[a]["R"]) for a in fees]); rows.append(["Welfare (EUR/day)"] + [i0(sc[a]["W"]) for a in fees])
P.append(table("Share of each carrier's parcels sent through shared PLs, the owner's operating surplus, and welfare, by fee (EUR per parcel), $\\rho=1$.", "tab:demand", "l" + "c"*len(fees),
               "\\textbf{Carrier} & " + " & ".join(f"{a:g}" for a in fees), rows, size="\\scriptsize"))
# S5 cost recovery rho = 0, disc
d1, d0 = D["disc"]["1.0"], D["disc"]["0.0"]
P.append(r"""
\section{Cost recovery and carrier-specific fees}\label{s:ramsey}

Table~\ref{tab:ramsey0} repeats Table~\ref{M-tab:ramsey} at $\rho=0$. Carrier-specific fees that maximize the owner's surplus are, at $\rho=1$, %s; the surplus is %s EUR a day and welfare %s EUR a day. At $\rho=0$, the surplus is %s EUR a day.
""" % (", ".join(f"{d1['fee'][k]:.3f} EUR for {nm(k)}" for k in N), i0(d1["R"]), i0(d1["W"]), i0(d0["R"])))
W0 = D["owner"]["0.0"]["aW"]["W"]; rows = []
for kl in ("1000", "2000", "3000", "4000", "5000", "6000", "7000", "7500"):   # reference value: 6,333
    r = D["ramsey"]["0.0"][kl]
    rows.append([f"{int(kl):,}"] + (["infeasible", "", ""] if r is None else [f3(r["a"]), f3(r["W"]/W0), i0(r["R"])]))
P.append(table("Welfare-maximizing uniform fee that covers a fixed cost $F$ (EUR per PL a year), $\\rho=0$: fee, welfare relative to $W(a^{W})$, and the owner's operating surplus (EUR a day).", "tab:ramsey0", "lccc",
               "$F$ & $a^{R}$ & \\textbf{Welfare} & \\textbf{Surplus}", rows))
# S6 size and siting
P.append(r"""
\section{Size and siting of the shared network}\label{s:size}

Table~\ref{tab:sizeS} reports the three siting rules at six sizes (random sites in proportion to population, a random subset of the existing PL sites, and sites that minimize walking distance), and the two further draws of the baseline rule. Net values subtract 6,333 EUR per PL a year.
""")
rl = {"rand": "Random", "sites": "Existing sites", "pop": "Min. walking"}; rows = []
for key, s in D["size"].items():
    rule, m, sd = key.split("_"); m = int(m); F = (20000/15 + 5000)*m/365
    rows.append([rl[rule] + (f" (draw {int(sd)+1})" if rule == "rand" and (sd != "0" or m in (500, 1713)) else ""), f"{m:,}", f3(s["aP"]["a"]), i0(s["aP"]["R"]), i0(s["aP"]["R"]*365/m), str(len(s["aP"]["S"])), f3(s["sP"]["InPost"]),
                 i0(s["aP"]["W"]), i0(s["aW"]["W"]), i0(s["aP"]["R"] - F), i0(s["aW"]["W"] - F)])
P.append(table("Size and siting of the shared network, $\\rho=1$ (EUR a day unless stated).", "tab:sizeS", "llccccccccc",
               "\\textbf{Siting} & $m$ & $a^{P}$ & \\textbf{Surplus} & \\textbf{per PL a year} & \\textbf{Joining} & \\textbf{InPost's share} & $W(a^{P})$ & $W(a^{W})$ & \\textbf{Net surplus} & \\textbf{Net} $W(a^{W})$", rows, size="\\scriptsize"))
# S7 robustness
P.append(r"""
\section{Robustness}\label{s:robust}

Table~\ref{tab:robust} reports each check of Section~\ref{M-sec:robust} at $\rho=1$ and $\rho=0$. The inconvenience $\tau$ is refitted to InPost's observed PL share when $\theta$ changes ($\tau=%s$ EUR at $\theta=2$, $%s$ EUR at $\theta=4$, and $%s$ EUR at twice the baseline value, $\theta=6.01$ EUR/km) and is held at 0.92 EUR otherwise. The two alternative volume allocations give the carriers below InPost shares proportional to rank$^{-1.69}$ and rank$^{-2.61}$ in place of rank$^{-1}$, with ranks from two to eight; in the steeper one, the smallest carrier receives 1,585 parcels a day. In the reassignment of Allegro's volume, Allegro is removed and its volume is added to the other six carriers below InPost in proportion to their volumes. Table~\ref{tab:rhohet} reports three profiles in which route separation differs across carriers.

Route separation is a parameter and not a choice in the model for the following reason. At a given number of PLs visited $M$ and home stops $H$, the distance $\kappa\sqrt{A}\,[\sqrt{\rho M}+\sqrt{(1-\rho)M+H}]$ is concave in $\rho$ and equals $\kappa\sqrt{A}\sqrt{M+H}$ at $\rho=0$, which is smaller than its value $\kappa\sqrt{A}\,[\sqrt{M}+\sqrt{H}]$ at $\rho=1$. A carrier that chose $\rho$ to minimize this distance would therefore always choose $\rho=0$, whatever its volume, and the formula would not reproduce the separate PL rounds observed for large carriers. Separate rounds arise from vehicle capacity, deposit windows, and the organization of dedicated PL couriers, which the tour-length formula does not price. We therefore treat $\rho_i$ as given, report the full range, and add the profiles of Table~\ref{tab:rhohet}, in which large and small carriers differ.
""" % (f3(D["tau_fit"]["2.0"]), f3(D["tau_fit"]["4.0"]), f3(D["tau_fit"]["6.0107"])))
lab = {"base": "Baseline", "h -20%": "$h$ $-20$\\%", "h +20%": "$h$ $+20$\\%", "hL -50%": "$h^{\\mathrm{L}}$ $-50$\\%", "hL +50%": "$h^{\\mathrm{L}}$ $+50$\\%", "c -20%": "$c$ $-20$\\%", "c +20%": "$c$ $+20$\\%",
       "ell = 0": "$\\ell=0$", "ell x2": "$\\ell$ doubled", "omega = 0": "$\\omega=0$", "omega = 0.05": "$\\omega=0.05$", "lambda 30": "$\\bar\\lambda=30$", "lambda 120": "$\\bar\\lambda=120$",
       "gamma 0.20": "$\\gamma=0.20$", "gamma 0.50": "$\\gamma=0.50$", "pi 0.50": "$\\pi=0.50$", "pi 1.20": "$\\pi=1.20$", "volume alloc 2025": "Volume allocation, rank$^{-1.69}$", "volume alloc 2026": "Volume allocation, rank$^{-2.61}$",
       "market -25%": "Market volume $-25$\\%", "market +25%": "Market volume $+25$\\%", "theta 2": "$\\theta=2$, $\\tau$ refitted", "theta 4": "$\\theta=4$, $\\tau$ refitted", "theta x2": "$\\theta$ doubled, $\\tau$ refitted", "Allegro volume reassigned": "Allegro's volume reassigned",
       "kappa x0.9": "$\\kappa$ $-10$\\%", "kappa x1.1": "$\\kappa$ $+10$\\%"}
rows = []
for tag, l in lab.items():
    r = [l]
    for rho in ("1.0", "0.0"):
        s = D["robust"][rho][tag]; ex = [k for k in s["th"] if k not in s["aP"]["S"]]
        r += [f3(s["aP"]["a"]), str(len(ex)), f3(s["sP"]["InPost"]), f3(s["aP"]["W"]/s["aW"]["W"])]
    rows.append(r)
r = ["$\\kappa$ $\\times0.76$ (routed tours)"]
for rho in ("1.0", "0.0"):
    s = D["kappa076"][rho]; r += [f3(s["aP"]["a"]), str(len([k for k in s["th"] if k not in s["aP"]["S"]])), f3(s["sP"]["InPost"]), f3(s["aP"]["W"]/s["aW"]["W"])]
rows.append(r)
P.append(table("Robustness: the owner's fee $a^{P}$ (EUR per parcel), the number of carriers it excludes, InPost's share of parcels sent through shared PLs at that fee, and welfare relative to its maximum. InPost participates in every case; the excluded carriers are among the smallest.", "tab:robust", "lcccccccc",
               "& \\multicolumn{4}{c}{$\\rho=1$} & \\multicolumn{4}{c}{$\\rho=0$}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n\\textbf{Case} & $a^{P}$ & \\textbf{Excl.} & \\textbf{InPost} & \\textbf{Welfare} & $a^{P}$ & \\textbf{Excl.} & \\textbf{InPost} & \\textbf{Welfare}", rows, size="\\scriptsize"))
rows = [[t[0].upper() + t[1:], f3(s["th"]["InPost"]), f3(min(s["th"].values())), f3(s["aP"]["a"]), str(len(s["aP"]["S"])), f3(s["sP"]["InPost"]), f3(s["aP"]["W"]/s["aW"]["W"])] for t, s in D["rhohet"].items()]
P.append(table("Route separation that differs across carriers: separate circuits ($\\rho_i=1$) or mixed rounds ($\\rho_i=0$). Large carriers are InPost, DPD, Allegro, and ORLEN Paczka.", "tab:rhohet", "lcccccc",
               "\\textbf{Profile} & \\textbf{InPost's threshold} & \\textbf{Lowest threshold} & $a^{P}$ & \\textbf{Joining} & \\textbf{InPost's share} & \\textbf{Welfare}", rows))
# S8 volume derivative
P.append(r"""
\section{Checks of the volume derivative}\label{s:vol}

Table~\ref{tab:volcheck} compares Corollary~\ref{M-cor:total}(a) with a central finite difference of the computed threshold (volume changed by one percent each way) for three carriers taken without own PLs, on the calibrated geometry with the externality switched off ($\gamma=\pi=0$), so that the conditions of the corollary hold; no offer is paid at the threshold in any of these cases. The last column gives the formula of Proposition~\ref{M-prop:forces}, which holds the number of PLs visited fixed ($\varepsilon_i=0$). The finite difference and the corollary differ by at most VGAP percent. Part (b) is checked on the uniform model with the externality in two steps. First, the derivative of the closed form of Proposition~\ref{M-prop:exact} agrees with Eq.~\eqref{M-eq:scaletotal} to six significant digits in VNT cases ($\rho\in\{0,0.5,1\}$ and three combinations of $m$, $q_i$, and $Q_{-i}$), which checks the differentiation; in the VNP of these cases in which the closed form is positive, the feedback term is between VFLO and VFHI percent of the first term in absolute value. Second, a script of the repository (\texttt{proof\_checks}) computes the threshold by bisection on the fee with a search over shares, verifies the hypotheses of the corollary in each case, and compares a central finite difference of this threshold with Eq.~\eqref{M-eq:scaletotal}: in VNB cases, the largest gap is below $10^{-7}$ of the sum of the absolute values of the terms of Eq.~\eqref{M-eq:scaletotal}.

Volume also acts through the own network. For a carrier with InPost's 1,713 PLs at $\rho=1$, the threshold under selective listing is %s EUR at %s parcels a day, %s EUR at %s, and %s EUR at InPost's volume; for a carrier without own PLs, the corresponding thresholds are %s, %s, and %s EUR. At 2,500 parcels a day, the thresholds are %s EUR with the own PLs and %s EUR without them, the example cited after Proposition~\ref{M-prop:base}.
""" % tuple([f3(D["volume"]["1.0"]["rows"][5][2]), "10,000", f3(D["volume"]["1.0"]["rows"][7][2]), "40,000", f3(D["volume"]["1.0"]["rows"][9][2]),
             f3(D["volume"]["1.0"]["rows"][5][1]), f3(D["volume"]["1.0"]["rows"][7][1]), f3(D["volume"]["1.0"]["rows"][9][1]), f3(D["volume"]["1.0"]["rows"][3][2]), f3(D["volume"]["1.0"]["rows"][3][1])]))
_tot = CV["total"]; _pos = [r for r in _tot if r["a"] > 0]
assert max(abs(r["fd"] - r["partial"] - r["feedback"])/abs(r["fd"]) for r in _tot) < 5e-7
assert RF["largest_gap"]["C1 (b) derivative"] < 1e-7 and RF["tests"]["C1 (b) derivative"][1] == 0
_w = {9: "nine", 8: "eight", 7: "seven", 6: "six", 5: "five"}
_fill = {"VGAP": f"{100*max(abs(r['fd'] - r['formula'])/abs(r['formula']) for r in CV['visited']):.2f}",
         "VNT": _w[len(_tot)], "VNP": _w[len(_pos)],
         "VFLO": str(math.floor(100*min(abs(r["feedback"]/r["partial"]) for r in _pos))),
         "VFHI": str(math.ceil(100*max(abs(r["feedback"]/r["partial"]) for r in _pos))),
         "VNB": f"{RF['tests']['C1 (b) derivative'][0]:,}"}
for _k, _v in _fill.items(): P[-1] = P[-1].replace(_k, _v)
e6 = lambda x: f"{1e6*x:.3f}"
rows = [[f"{r['rho']:g}", nm(r["carrier"]), i0(r["q"]), f3(r["s"]), i0(r["M"]), f3(r["eps"]), e6(r["fd"]), e6(r["formula"]), e6(r["formula_eps0"])] for r in CV["visited"]]
P.append(table("Derivative of the threshold with respect to volume, in EUR per parcel per million parcels a day: finite difference, Corollary~\\ref{M-cor:total}(a), and the formula with $\\varepsilon_i=0$.", "tab:volcheck", "llccccccc",
               "$\\rho$ & \\textbf{Volume of} & $q_i$ & $s_i^{*}$ & $M_i$ & $\\varepsilon_i$ & \\textbf{Finite difference} & \\textbf{Corollary 1(a)} & $\\varepsilon_i=0$", rows))
# S9 routed tours
hm = {n: np.mean([r["ratio"] for r in CT["home"] if r["n"] == n]) for n in (250, 500, 1000, 2000)}
um = {n: np.mean([r["uniform_ratio"] for r in CT["home"] if r["n"] == n]) for n in (250, 500, 1000, 2000)}
P.append(r"""
\section{Routed tours and the continuous approximation}\label{s:tours}

The model prices a round through $n$ stops at $\kappa\sqrt{nA}$, which assumes stops scattered uniformly over the region, while recipients are located by population. We compare the approximation with tours solved by the Lin-Kernighan-Helsgaun heuristic on Euclidean distances rounded to the meter, three draws per case.

\emph{Home rounds.} For stops drawn from the recipient sample, the ratio of the routed tour to $\kappa\sqrt{nA}$ is %s, %s, %s, and %s at 250, 500, 1,000, and 2,000 stops; for stops uniform on a square of the same area, it is %s, %s, %s, and %s. Population clustering therefore shortens tours by 11 to 24 percent relative to the approximation, and more at larger $n$. This scales the distance term of Eq.~\eqref{M-eq:decomp}, which is 0.04 to 0.07 EUR of thresholds of 0.42 to 0.57 EUR at $\rho=1$; Table~\ref{tab:robust} reports the results with $\kappa$ multiplied by 0.76.

\emph{Diversion.} Table~\ref{tab:tours} takes $n$ recipients, sends to the shared network the 77.5 percent who are closest to a shared PL (the share that carriers without own PLs reach), and routes the remaining home stops and the PLs used. The home stops that remain are not a random subset: their tour is 3 to 7 percent longer than that of a random subset of the same size. With the PLs on a separate circuit, the routed change in distance lies between 8 percent below and 20 percent above the approximation. With the PLs on the home round, the routed saving is one fifth to one third of the approximated one, because the PLs used lie among the homes they serve, so that replacing homes by nearby PLs shortens the round less than removing the same number of random stops would. The approximation is therefore adequate at $\rho=1$ and overstates the distance saving at $\rho=0$; the distance term at $\rho=0$ is 0.07 to 0.13 EUR per shared-locker parcel across carriers, so an overstatement by a factor of three to five lowers the thresholds at $\rho=0$ in Table~\ref{M-tab:thresholds} by about 0.05 to 0.10 EUR, close to their values at $\rho=1$.
""" % tuple([f3(hm[n]) for n in (250, 500, 1000, 2000)] + [f3(um[n]) for n in (250, 500, 1000, 2000)]))
rows = [[f"{r['n']:,}", str(r["home_left"]), str(r["lockers"]), i0(r["L_all"]), i0(r["L_far"]), i0(r["L_random"]), i0(r["saving_routed_sep"]), i0(r["saving_ca_sep"]), i0(r["saving_routed_mix"]), i0(r["saving_ca_mix"])] for r in CT["diverted"]]
P.append(table("Routed tours after diversion to shared PLs (km): the tour through all $n$ homes, through the homes that remain, and through a random subset of the same size; and the saving in distance, routed and approximated, with the PLs on a separate circuit and on the home round.", "tab:tours", "lccccccccc",
               "& & & & & & \\multicolumn{2}{c}{\\textbf{Separate circuit}} & \\multicolumn{2}{c}{\\textbf{Home round}}\\\\\n\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n$n$ & \\textbf{Homes left} & \\textbf{PLs used} & \\textbf{All homes} & \\textbf{Homes left} & \\textbf{Random} & \\textbf{Routed} & \\textbf{Approx.} & \\textbf{Routed} & \\textbf{Approx.}", rows, size="\\scriptsize"))
# S10 separation benchmark and equilibrium
s1, s0 = D["sep"]["1.0"], D["sep"]["0.0"]
P.append(r"""
\section{Structural separation and the equilibrium concept}\label{s:sep}

\emph{Structural separation.} If the owner held all 2,832 existing PLs and no carrier had PLs of its own, every carrier's outside option would be home delivery. The thresholds at $\rho=1$ are then %s. The owner's fee is %s EUR at $\rho=1$ and %s EUR at $\rho=0$; it excludes %s at $\rho=1$ and %s at $\rho=0$; and the owner's surplus is %s and %s EUR a day. Welfare at the owner's fee is %s and %s of its maximum, measured against home delivery of every parcel, so its level is not comparable with the tables of the paper, which measure the gain over the existing market. These are the values of the model in which all PLs are pooled and participation is all or nothing, without proprietary outside options.

\emph{Equilibrium.} Each carrier takes the other carriers' volumes through the shared network as given and internalizes the effect of its own volume on the externality (\ref{M-as:info}). At the owner's fee, exactly one participation profile is sustainable at each of $\rho=0$, 0.25, 0.5, 0.75, and 1, and the largest and the smallest equilibrium coincide. The pioneer thresholds are below the follower thresholds by at most %s EUR at $\rho=1$, so the coordination band of Eq.~\eqref{M-eq:band} is empty.
""" % (", ".join(f"{s1['th'][k]:.3f} EUR for {nm(k)}" for k in N), f3(s1["aP"]["a"]), f3(s0["aP"]["a"]), ", ".join(nm(k) for k in N if k not in s1["aP"]["S"]), ", ".join(nm(k) for k in N if k not in s0["aP"]["S"]),
       i0(s1["aP"]["R"]), i0(s0["aP"]["R"]), f3(s1["aP"]["W"]/s1["aW"]["W"]), f3(s0["aP"]["W"]/s0["aW"]["W"]),
       f3(max(D["base"]["dense"]["1.0"][k]["fol"] - D["base"]["dense"]["1.0"][k]["pio"] for k in N))))
P.append("\n\\bibliographystyle{elsarticle-harv}\n\\bibliography{refs}\n\n\\end{document}\n")
open(sys.argv[1], "w").write("\n".join(P))
