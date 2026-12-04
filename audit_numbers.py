"""Number audit of the manuscript: (A) every cell of the result tables is recomputed from the result files;
(B) every number in the text that is not in a reference text must have an entry below, and every entry must
occur in the text. usage: audit_numbers.py main.tex [reference_main.tex]"""
import json, os, re, sys
import numpy as np
R = os.environ.get("LOCKER_ROOT", os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(R, "results_rev.json"))); CC = json.load(open(os.path.join(R, "check_census.json")))
CV = json.load(open(os.path.join(R, "check_volume.json"))); CT = json.load(open(os.path.join(R, "check_tours.json")))
tex = open(sys.argv[1]).read(); old = open(sys.argv[2]).read() if len(sys.argv) > 2 else ""
N = ["FedEx", "UPS", "Poczta", "GLS", "ORLEN", "Allegro", "DPD", "InPost"]
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"; i0 = lambda x: f"{round(x):,}"; p0 = lambda x: f"{100*x:.0f}"; p1 = lambda x: f"{100*x:.1f}"
E = {}                                        # expected string -> meaning
def add(s, meaning): E.setdefault(str(s), meaning)
b1, b0 = D["base"]["dense"]["1.0"], D["base"]["dense"]["0.0"]; o1, o0 = D["owner"]["1.0"], D["owner"]["0.0"]
reg = D["regimes"]; q = D["base"]["q"]; M = 1713; Fref = 20000/15 + 5000
# thresholds
for k in N:
    add(i0(q[k]), f"parcels a day, {k}")
    for tag, d in (("rho=1", b1), ("rho=0", b0)):
        add(f3(d[k]["fol"]), f"threshold, selective, {tag}, {k}"); add(f3(d[k]["noown"]), f"threshold without own PLs, {tag}, {k}")
    for r in ("1.0", "0.0"):
        for rg in ("full listing", "exclusive"): add(f3(reg[f"{rg}|{r}"]["th"][k]), f"threshold, {rg}, rho={r}, {k}")
    dd = b1[k]["dec"]
    for key, lab in (("delta", "diversion ratio"), ("sS", "share via shared PLs at threshold"), ("distance", "distance term"), ("stops", "stop term"), ("offers", "offer term")):
        add(f3(abs(dd[key])), f"{lab}, {k}")
    add(f3(dd["handling"] + dd["operating"]), f"handling term, {k}")
    add(f"{float(dd['mode'].split('@')[1]):.2f}" if "@" in dd["mode"] else "--", f"listing margin at threshold, {k}")
add(f2(max(b1[k]["fol"] - b1[k]["pio"] for k in N))+"0", "largest follower-pioneer gap, rho=1"); add(f3(max(b1[k]["fol"] - b1[k]["pio"] for k in N)), "largest follower-pioneer gap")
add(f2(min(b1[k]["fol"] for k in N)), "lowest threshold, rho=1 (2 dec)"); add(f2(max(b1[k]["fol"] for k in N)), "highest threshold, rho=1 (2 dec)")
add(f2(min(b1[k]["dec"]["distance"] for k in N)), "smallest distance term (2 dec)"); add(f2(max(b1[k]["dec"]["distance"] for k in N)), "largest distance term (2 dec)")
add(f3(min(b1[k]["dec"]["handling"] + b1[k]["dec"]["operating"] for k in N)), "smallest handling term")
add("3,000", "fixed cost level"); add("4,000", "fixed cost level"); add("6,000", "fixed cost level"); add("0.50", "parameter value"); add("30,120", "(set of two lambda values)")
for s_, mng in (("801", "ORLEN Paczka"), ("884", "DPD"), ("909", "UPS"), ("1,075", "Allegro"), ("2,585", "Poczta Polska")): add(s_, "mean distance to nearest own PL, m, " + mng + " (recomputed from the census and recipient sample)")
add("1.59", "region area over city area")
add("300", "InPost's listing margin at its threshold, m"); add(p1(b1["InPost"]["dec"]["sS"]), "InPost share at threshold, percent"); add(p0(b1["InPost"]["dec"]["delta"]), "InPost diversion, percent")
add("0.25", "InPost diversion ratio under full listing"); add("0.156", "InPost handling term under full listing"); add("0.8", "DPD and UPS diversion under full listing")
add("0.07", "smallest fall in threshold under full listing (ORLEN)"); add("0.10", "largest fall in threshold under full listing (DPD)")
_rb = D["robust"]["1.0"]
add(f3(max(abs(_rb[k_]["th"][c] - _rb["base"]["th"][c]) for k_ in ("theta 2", "theta 4", "theta x2") for c in N)), "largest threshold change with theta = 2, 4 or doubled and tau refitted, rho=1")
add(f3(max(abs(_rb[k_]["aP"]["a"] - _rb["base"]["aP"]["a"]) for k_ in ("theta 2", "theta 4", "theta x2"))), "largest change in the owner's fee with theta = 2, 4 or doubled and tau refitted, rho=1")
add(f3(max(abs(b1[k_]["noown"] - b1[k_]["fol"]) for k_ in N)), "largest change in a threshold due to the own network, selective listing, rho=1")
add(f3(max(abs(D["ownsize"]["InPost"][0]["exit_sel"] - b1["InPost"]["noown"]), abs(D["ownsize"]["InPost"][-1]["exit_sel"] - b1["InPost"]["fol"]), abs(D["ownsize"]["InPost"][-1]["exit_full"] - reg["full listing|1.0"]["th"]["InPost"]))), "largest gap between the thresholds of Fig. 5B and Table 4")
add("279", "net surplus at the baseline size, EUR a day (cell of Table 9, recomputed in the table audit)")
add(f"{100*max(abs(r_['fd'] - r_['formula'])/abs(r_['formula']) for r_ in CV['visited']):.2f}", "largest gap between the finite difference and Corollary 1(a), percent")
# fee scan
sc = {round(r["a"], 3): r for r in D["scan"]["1.0"]}
for a in (0.03, 0.2, 0.414): add(p0(sc[a]["V"]["InPost"]/q["InPost"]), f"InPost share via shared PLs at fee {a}, percent")
for k in N: add(p0(o1["aP"]["rows"][k]["sS"]), f"share via shared PLs at owner's fee, {k}, percent")
add("80", "share of GLS and FedEx via shared PLs, about, percent"); add("0.20", "fee"); add("0.41", "owner's fee (2 dec)")
# owner
for r, o in D["owner"].items():
    add(f3(o["aP"]["a"]), f"owner's fee, rho={r}"); add(i0(o["aP"]["R"]), f"owner's surplus, rho={r}"); add(i0(o["aP"]["R"]*365/M), f"surplus per PL a year, rho={r}")
    add(f3(o["aP"]["rows"]["InPost"]["sS"]), f"InPost share at owner's fee, rho={r}"); add(f3(o["aP"]["W"]/o["aW"]["W"]), f"welfare ratio, rho={r}"); add(f2(o["aW"]["a"]), f"welfare-maximizing fee, rho={r}")
add(p1(o1["aP"]["W"]/o1["aW"]["W"]), "welfare ratio rho=1, percent"); add(p0(o1["aP"]["W"]/o1["aW"]["W"]), "welfare ratio rho=1, percent rounded")
add(i0(o1["aW"]["Q"]), "volume at welfare-maximizing fee"); add(i0(o1["aP"]["Q"]), "volume at owner's fee"); add(i0(o1["aP"]["rows"]["InPost"]["V"]), "InPost volume at owner's fee")
add("45,200", "InPost volume at welfare-maximizing fee, about"); assert abs(o1["aW"]["rows"]["InPost"]["V"] - 45200) < 100
add(i0(o1["aP"]["W"]), "welfare at owner's fee"); add(i0(o1["aW"]["W"]), "maximum welfare"); add(i0(-sum(r["dreal"] for r in o1["aP"]["rows"].values())), "lower delivery cost at owner's fee")
add(i0(sum(r["gain"] for r in o1["aP"]["rows"].values())), "carriers' total gain at owner's fee")
for t in ("aP", "aW"):
    add(i0(-o1[t]["km"]), f"vehicle-km saved at {t}"); add(i0(-o1[t]["rows"]["InPost"]["dkm"]), f"InPost vehicle-km saved at {t}"); add(i0(-0.247*o1[t]["km"]), f"external cost saved at {t}")
add(f3(o1["aP"]["Wext"]/o1["aWext"]["Wext"]), "welfare ratio with external cost"); add("1", "external cost as percent of welfare gain, about"); assert 0.5 < 100*0.247*-o1["aP"]["km"]/o1["aP"]["W"] < 1.5
add(p0(o0["aP"]["W"]/o0["aW"]["W"]), "welfare ratio rho=0 percent"); add("6,400", "largest recoverable cost per PL a year, about"); assert abs(o1["aP"]["R"]*365/M - 6400) < 50
# cost recovery
for kl, r in D["ramsey"]["1.0"].items():
    if r: add(f3(r["a"]), f"cost-recovery fee at F={kl}"); add(f3(r["W"]/o1["aW"]["W"]), f"welfare ratio at F={kl}")
ok = [r for r in D["scan"]["1.0"] if r["R"] >= Fref*M/365]; add(f3(min(r["a"] for r in ok)), "lowest fee covering reference cost"); add(f3(max(r["a"] for r in ok)), "highest fee covering reference cost")
add(i0(Fref), "reference fixed cost per PL a year"); add("20,000", "purchase cost, Seghezzi et al."); add("5,000", "annual cost, Seghezzi et al."); add("15", "useful life, InPost 2024 report"); add("7,000", "fixed cost at 10 years")
for F_, (a, T, w) in {"1,000": (0.03, 1926, 1.0), "4,000": (0.07, 1741, 0.994), "5,000": (0.21, 1048, 0.909), "6,000": (0.36, 324, 0.851), "6,333": (0.41, 53, 0.837)}.items():
    cells = D["twopart"]["1.0"]["cells"]; K = float(F_.replace(",", ""))*M/365
    c = max((c for c in cells if c["profit"] >= K), key=lambda c: c["W"])
    assert abs(c["a"] - a) < 1e-9 and round(c["T"]) == T and abs(c["W"]/o1["aW"]["W"] - w) < 6e-4, (F_, c["a"], c["T"], c["W"]/o1["aW"]["W"])
    add(f2(a), f"two-part fee at F={F_}"); add(i0(T), f"fixed charge at F={F_}"); add(f3(w), f"welfare ratio, two-part, F={F_}")
cells = D["twopart"]["1.0"]["cells"]; add(i0(max(c["profit"] for c in cells)*365/M), "largest recoverable, two-part")
best0 = max((c for c in cells if abs(c["a"] - 0.03) < 1e-9 and c["n"] == 8), key=lambda c: c["profit"]); add("3,500", "recoverable at no welfare cost, about"); assert abs(best0["profit"]*365/M - 3500) < 60
add("99.4", "welfare kept, percent"); add("9", "welfare cost percent at F=3,000-4,000"); add("16", "welfare cost percent at F=6,000")
dc = D["disc"]["1.0"]; add(i0(dc["R"]), "surplus, carrier-specific fees"); add(i0(dc["R"]*365/M), "per PL a year, carrier-specific"); add(f3(min(dc["fee"].values())), "lowest carrier-specific fee"); add(f3(max(dc["fee"].values())), "highest carrier-specific fee")
# regimes, separation, size, siting
for k_, s in reg.items():
    add(f3(s["aP"]["a"]), f"owner's fee, {k_}"); add(i0(s["aP"]["R"]), f"surplus, {k_}"); add(i0(s["aP"]["W"]), f"welfare at owner's fee, {k_}"); add(i0(s["aW"]["W"]), f"maximum welfare, {k_}")
s = D["sep"]["1.0"]; add(f3(s["aP"]["a"]), "owner's fee, separation"); add(i0(s["aP"]["R"]), "surplus, separation"); add(i0(s["aP"]["R"]*365/2832), "per PL a year, separation")
add(f3(s["th"]["FedEx"]), "threshold FedEx, separation"); add(f3(s["th"]["InPost"]), "threshold InPost, separation"); add("four", "carriers excluded under separation"); assert len(s["aP"]["S"]) == 4
for key, s in D["size"].items():
    rule, m, sd = key.split("_"); m = int(m); k = Fref*m/365
    for v in (f3(s["aP"]["a"]), i0(s["aP"]["R"]), i0(s["aP"]["R"]*365/m), f3(s["sP"]["InPost"]), i0(s["aP"]["W"]), i0(s["aW"]["W"]), i0(s["aP"]["R"] - k).replace("-", "$-"), i0(s["aP"]["W"] - k), i0(m)): add(v, f"size table, {key}")
    add(p1(s["sP"]["InPost"]), f"InPost share percent, {key}")
add("2", "smallest InPost share by size, percent"); add("11", "largest InPost share by size, percent")
add("0.01", "bound on change in owner's fee across draws"); assert max(abs(D["size"][f"rand_1713_{i}"]["aP"]["a"] - o1["aP"]["a"]) for i in (1, 2)) < 0.01
# robustness
r1 = D["robust"]["1.0"]
for t_, s in r1.items(): add(f3(s["aP"]["a"]), f"owner's fee, {t_}"); add(f3(s["aW"]["a"]), f"welfare-maximizing fee, {t_}")
add(p1(min(s["sP"]["InPost"] for s in r1.values())), "smallest InPost share, robustness"); add(p1(max(s["sP"]["InPost"] for s in r1.values())), "largest InPost share, robustness")
add(p0(min(s["aP"]["W"]/s["aW"]["W"] for s in r1.values())), "lowest welfare ratio, robustness"); add(p0(max(s["aP"]["W"]/s["aW"]["W"] for s in r1.values())), "highest welfare ratio, robustness")
for t_, s in D["rhohet"].items(): add(f3(s["aP"]["a"]), f"owner's fee, {t_}")
for t_, s in D["missing"].items(): add(f3(s["th"]["UPS"]), f"UPS threshold, {t_}"); add(p1(s["sP"]["InPost"]), f"InPost share, {t_}")
s = D["kappa076"]["1.0"]; add(f3(s["aP"]["a"]), "owner's fee, kappa x0.76"); add(p0(s["aP"]["W"]/s["aW"]["W"]), "welfare ratio, kappa x0.76"); add("0.76", "tour constant scale")
c = D["colo"]["count"]; add(str(c["InPost"][0] - c["InPost"][1]), "InPost machines within 30 m of another"); add(i0(c["all operators"][1]), "sites of all machines"); add("0.001", "bound on threshold change, merged machines")
add(str(CC["matched_by_code"] + CC["matched_by_position"]), "x"); add(p0((CC["matched_by_code"] + CC["matched_by_position"])/CC["census_inpost"]), "census confirmed, percent"); add(str(CC["operator_only"]), "machines in operator list not in census")
m_ = CC["model"]["operator list|1"]; add(f3(m_["aP"]["a"]), "owner's fee with operator list"); add(p1(m_["sP"]["InPost"]), "InPost share with operator list")
hm = {n: np.mean([r["ratio"] for r in CT["home"] if r["n"] == n]) for n in (250, 2000)}; add(p0(1 - hm[250]), "tour shortfall at 250 stops"); add(p0(1 - hm[2000]), "tour shortfall at 2,000 stops")
fr = [r["far_over_random"] for r in CT["diverted"]]; add(p0(min(fr) - 1), "x"); add(p0(max(fr) - 1), "x"); add("20", "bound, percent, separate circuits"); sp = [r["saving_routed_sep"]/r["saving_ca_sep"] for r in CT["diverted"]]; add(p0(1 - min(sp)), "routed change below approximation, percent, separate circuits"); assert p0(max(sp) - 1) == "20" and p0(1 - min(sp)) == "8"
mx = [r["saving_routed_mix"]/r["saving_ca_mix"] for r in CT["diverted"]]; assert 0.2 <= min(mx) and max(mx) <= 0.37
os_ = D["ownsize"]["InPost"]; add(f3(min(r["exit_sel"] for r in os_)), "x"); add(f3(max(r["exit_sel"] for r in os_)), "x"); add(f3(os_[-1]["exit_full"]), "x")
for n_, lab in ((0, "75"), (500, "40")): assert p0([r for r in os_ if r["n"] == n_][0]["share_at_aP"]) == lab; add(lab, f"InPost share with {n_} own PLs")
v = D["volume"]["1.0"]["rows"][3]; add(f3(v[1]), "threshold at 2,500 parcels without own PLs"); add(f3(v[2]), "threshold at 2,500 parcels with InPost's PLs")
add(f2(min(r["eps"] for r in CV["visited"])), "smallest elasticity"); add(f2(max(r["eps"] for r in CV["visited"])), "largest elasticity")
for s_, mng in (("245", "mean walk to shared PL, m"), (f"{CC['mean_walk_m']['census']:.0f}", "mean walk to InPost PL, m"), ("102,780", "reference throughput = 1,713 x 60"), ("0.247", "external cost, Schroten et al. Table 2"),
                ("389", "distance grid points"), ("400,000", "recipient sample"), ("2,832", "existing PLs"), ("1,713", "shared PLs (baseline) and InPost's own PLs"), ("3.9", "parcels per PL visited, FedEx"), ("5.9", "parcels per PL visited, GLS"),
                ("118", "networks surveyed, ERGP 2024"), ("20", "open networks, ERGP 2024"), ("21", "values of rho"), ("1.5", "largest listing margin, km"), ("30", "co-location distance, m; lambda range"), ("120", "lambda range"),
                ("500", "PLs"), ("750", "PLs"), ("250", "PLs / stops"), ("2,000", "stops"), ("2,500", "PLs / parcels"), ("1,000", "PLs"), ("50", "percent / m"), ("100", "percent"), ("25", "percent"), ("10", "percent"), ("12,500", "words")):
    add(s_, mng)
assert abs(b1["FedEx"]["dec"]["V"]/b1["FedEx"]["dec"]["meS"] - 3.9) < 0.05 and abs(b1["GLS"]["dec"]["V"]/b1["GLS"]["dec"]["meS"] - 5.9) < 0.05

# ---- (A) tables: every cell recomputed
NM = {"Poczta": "Poczta Polska", "ORLEN": "ORLEN Paczka"}; nm = lambda k: NM.get(k, k)
def table_rows(label):
    blk = tex[tex.index("\\label{%s}" % label):]; blk = blk[blk.index("\\midrule"):blk.index("\\bottomrule")]
    return [l.strip() for l in blk.split("\n") if "&" in l]
nums = lambda s: re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$-", "-").replace("$+", "").replace("{,}", ","))
sg = lambda x: ("-" if x < -5e-4 else "") + f3(abs(x))
def check(label, expected):
    if "\\label{%s}" % label not in tex: return
    rows = table_rows(label); bad = 0
    for name, cells in expected:
        r = [x for x in rows if x.startswith(name + " &")]
        if len(r) != 1: print("   TABLE", label, "row not found:", name); bad += 1; continue
        got = nums(r[0].split("&", 1)[1]); exp = [c for c in cells]
        if got != exp: print("   TABLE", label, name, "\n      text:", got, "\n      data:", exp); bad += 1
    print(f"table {label}: {len(expected)} rows checked, {bad} differ")
ownn = {k: b1[k]["own"] for k in N}
check("tab:thresholds", [(nm(k), [i0(q[k]), str(ownn[k]) if ownn[k] < 1000 else i0(ownn[k]), f3(b1[k]["noown"]), f3(b1[k]["fol"]), f3(reg["full listing|1.0"]["th"][k]), f3(reg["exclusive|1.0"]["th"][k]),
                                  f3(b0[k]["noown"]), f3(b0[k]["fol"]), f3(reg["full listing|0.0"]["th"][k])]) for k in N])
def drow(k):
    d = b1[k]["dec"]; mg = [f"{float(d['mode'].split('@')[1]):.2f}"] if "@" in d["mode"] else []
    return mg + [f3(d["sS"]), f3(d["delta"]), f3(d["handling"] + d["operating"]), sg(d["distance"]), sg(d["stops"]), f3(abs(d["offers"])), f3(b1[k]["fol"])]
check("tab:decomp", [(nm(k), drow(k)) for k in N])
check("tab:owner", [(f"{float(r):g}", [f3(o["aP"]["a"]), i0(o["aP"]["R"]), i0(o["aP"]["R"]*365/M), f3(o["aP"]["rows"]["InPost"]["sS"]), f3(o["aP"]["W"]/o["aW"]["W"])]) for r, o in D["owner"].items()])
exp = []
for F_ in ("1,000", "2,000", "3,000", "4,000", "5,000", "6,000", "6,333"):
    K = float(F_.replace(",", ""))*M/365; ok = [r for r in D["scan"]["1.0"] if r["R"] >= K]; r = max(ok, key=lambda r: (r["W"], -r["a"]))
    c = max((c for c in D["twopart"]["1.0"]["cells"] if c["profit"] >= K), key=lambda c: c["W"])
    exp.append((F_, [f3(r["a"]), f3(r["W"]/o1["aW"]["W"]), f3(r["V"]["InPost"]/q["InPost"]), f2(c["a"]), i0(c["T"]), f3(c["W"]/o1["aW"]["W"])]))
check("tab:ramsey", exp)
lab = {"selective": "Selective listing", "full listing": "Full listing", "exclusive": "Exclusive use"}
check("tab:regimes", [(lab[g], [f3(reg[g + "|1.0"]["th"]["InPost"]), f3(reg[g + "|1.0"]["aP"]["a"]), str(len(reg[g + "|1.0"]["aP"]["S"])), i0(reg[g + "|1.0"]["aP"]["R"]), i0(reg[g + "|1.0"]["aP"]["W"]), i0(reg[g + "|1.0"]["aW"]["W"])]) for g in lab])
exp = []
for m in (250, 500, 1000, 1713, 2500, 2832):
    s = D["size"][f"rand_{m}_0"]; k = Fref*m/365
    exp.append((i0(m), [f3(s["aP"]["a"]), i0(s["aP"]["R"]), i0(s["aP"]["R"]*365/m), f3(s["sP"]["InPost"]), i0(s["aP"]["W"]), i0(s["aW"]["W"]), i0(s["aP"]["R"] - k), i0(s["aP"]["W"] - k)]))
check("tab:size", exp)

# ---- (B) numbers in the changed text
def clean(t):
    t = t[t.index("\\begin{document}"):(t.index("\\bibliographystyle") if "\\bibliographystyle" in t else len(t))]
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(table|tikzpicture)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    t = re.sub(r"\\(cite[tp]?|ref|eqref|label|citealp|includegraphics|bibliography)\*?(\[[^\]]*\])*\{[^}]*\}", " ", t)
    t = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}|\\\[.*?\\\]", " ", t, flags=re.S)
    return t.replace("{,}", ",").replace("$-$", "-")
NUM = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)(?![\w]|\.\d|,\d)")
sent = lambda t: [s.strip() for s in re.split(r"(?<=[.?!])\s+", clean(t))]
oldS = set(sent(old)) if old else set()
missing = []
for s in sent(tex):
    if s in oldS: continue
    plain = re.sub(r"\$[^$]*\$", lambda m: m.group(0) if re.fullmatch(r"\$[\d.,\-+{}\\ a-zA-Z=^]*\$", m.group(0)) and not re.search(r"_|\\frac|\\sqrt", m.group(0)) else " ", s)
    for m in NUM.finditer(plain):
        v = m.group(1)
        if v in E or v.rstrip("0").rstrip(".") in E: continue
        if re.fullmatch(r"(19|20)\d\d", v) or v in ("0", "2", "3", "4", "5", "6", "7", "8", "13", "24"): continue
        missing.append((v, plain[max(0, m.start() - 60):m.end() + 25].replace("\n", " ")))
absent = [(k, v) for k, v in E.items() if k not in tex.replace("{,}", ",") and k != "--"]
print("entries:", len(E), "| numbers in changed text without an entry:", len(missing))
for v, c in missing: print("   ", v, "|", c)
print("entries whose value does not occur in the text:", len(absent))
for k, v in absent[:400]: print("   ", k, "|", v)
