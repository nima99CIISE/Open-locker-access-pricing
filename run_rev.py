"""Results of the paper. Each stage writes into results_rev.json.

usage: python run_rev.py <stage> [<stage> ...]
stages: base owner scan ramsey twopart disc regimes size sep rhohet robust ownsize volume colo missing
"""
import os, sys, json, time
import numpy as np
from scipy.spatial import cKDTree
import hyb as H, siting as ST

OUT = os.path.join(H.ROOT, os.environ.get("RESULTS", "results_rev.json"))
ANCH = [0.0, 0.25, 0.5, 0.75, 1.0]
DENSE = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]
BASE = ("rand", 1713, 0)                 # siting rule, number of shared lockers, draw
# listing margins (km): a recipient is offered a shared locker if it is closer than the
# nearest own locker by more than the margin chosen by the carrier
STEERS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)
E_EXT = 0.247                            # EUR per vehicle-km, external cost of a van (EU28 average)


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(D):
    json.dump(D, open(OUT, "w"), indent=0)


def market(rho=1.0, net=BASE, **kw):
    mk = {k: kw.pop(k) for k in ("vol", "own", "steer", "hybrid", "qtot", "merge", "steers") if k in kw}
    if "steer" not in mk and "steers" not in mk:
        mk["steers"] = STEERS
    p = H.Par(rho=rho, e=E_EXT, **kw)
    if net == "pooled":
        return H.Market(p, H.LOCK, skey="all", **mk)
    return H.Market(p, ST.sites(*net), skey=net, **mk)


def slim(ev, rows=True):
    d = dict(a=ev["a"], S=ev["S"], Q=ev["Q"], R=ev["R"], W=ev["W"], km=ev["km"], Wext=ev["Wext"])
    if rows: d["rows"] = ev["rows"]
    return d


def exit_fee(M, k):
    """Highest fee at which carrier k is in the largest equilibrium."""
    if k not in M.largest(0.0): return 0.0
    lo, hi = 0.0, 1.2
    for _ in range(26):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if k in M.largest(mid) else (lo, mid)
    return lo


def thresholds(M, detail=False):
    res = {}
    for k in M.names:
        a = exit_fee(M, k)
        S = M.largest(a) if a > 0 else M.viable()
        V, _ = M.volumes(S, a, exact=True); Qm = sum(V.values()) - V.get(k, 0.0)
        row = dict(q=M.q[k], fol=a, chk=M.threshold(k, Qm), pio=M.threshold(k, 0.0), noown=M.threshold_noown(k, Qm),
                   own=int(M.g_own[k].mO) if k in M.g_own else 0, Qm=Qm)
        if detail: row["dec"] = M.decompose(k, Qm)
        res[k] = row
    return res


def keep(M, who):
    """Highest fee at which the largest equilibrium still contains every carrier in `who`."""
    if not set(who) <= set(M.largest(0.0)): return None
    lo, hi = 0.0, 1.2
    for _ in range(26):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if set(who) <= set(M.largest(mid)) else (lo, mid)
    a = np.floor(lo*1e4)/1e4
    return slim(M.evaluate(M.largest(a), a, exact=True), rows=False)


def frontier(M, step=0.002, amax=0.66):
    rows = []
    for a in [round(x, 4) for x in np.arange(0.0, amax + 1e-9, step)]:
        S = M.largest(a); ev = M.evaluate(S, a)
        rows.append(dict(a=a, n=len(S), Q=ev["Q"], R=ev["R"], W=ev["W"], Wext=ev["Wext"], km=ev["km"],
                         V={k: ev["rows"][k]["V"] for k in M.names}))
    return rows


def ramsey(rows, K, key="W"):
    """Welfare-maximizing fee among those whose operating surplus covers K (EUR/day)."""
    ok = [r for r in rows if r["R"] >= K]
    return max(ok, key=lambda r: (r[key], -r["a"])) if ok else None


def summary(M, full=False):
    th = thresholds(M)
    aP = M.owner(); aW = M.owner(objective="W")
    return dict(th={k: v["fol"] for k, v in th.items()}, pio={k: v["pio"] for k, v in th.items()},
                noown={k: v["noown"] for k, v in th.items()}, aP=slim(aP, rows=full), aW=slim(aW, rows=full),
                VP={k: aP["rows"][k]["V"] for k in M.names}, sP={k: aP["rows"][k]["sS"] for k in M.names}, m=M.mS)


def line(tag, s):
    th = s["th"]; lo = sorted(th, key=th.get)[:2]; aP, aW = s["aP"], s["aW"]
    out = [k for k in th if k not in aP["S"]]
    print(f"{tag:28s} InP={th.get('InPost', np.nan):.3f} UPS={th.get('UPS', np.nan):.3f} low2={lo} | aP={aP['a']:.3f} "
          f"R={aP['R']:.0f} W={aP['W']:.0f} out={out} sInP={s['sP'].get('InPost', np.nan):.3f} | aW={aW['a']:.3f} "
          f"W={aW['W']:.0f} n={len(aW['S'])} ratio={aP['W']/aW['W']:.3f}", flush=True)


def discriminatory(M, grid):
    """Carrier-specific fees that maximize the owner's surplus (fixed point over carriers)."""
    p = M.p; V = {k: 0.0 for k in M.names}; fee = {}; st = {}
    for it in range(40):
        old = dict(V)
        for k in M.names:
            Qm = sum(V.values()) - V[k]; best = (0.0, None, None)
            for a in grid:
                b = M.best_in(k, a, Qm)
                if M.out(k)["B"] - b["cost"] >= 0 and (a - p.omega)*b["V"] > best[0]:
                    best = ((a - p.omega)*b["V"], a, b)
            fee[k], st[k] = best[1], best[2]; V[k] = best[2]["V"] if best[2] else 0.0
        if max(abs(V[k] - old[k]) for k in V) < 1e-2: break
    W = km = 0.0
    for k in M.names:
        if st[k] is None: continue
        o = M.out(k); i = st[k]
        W += (-i["real"] - p.omega*i["V"] + i["benefit"]) - (-o["real"] + o["benefit"]); km += i["D"] - o["D"]
    return dict(fee=fee, V=V, R=sum((fee[k] - p.omega)*V[k] for k in V if fee[k] is not None), W=W, km=km,
                Wext=W - p.e*km, Q=sum(V.values()))


def groups(P, tol=0.03):
    """Label lockers so that machines within tol km of each other share a label."""
    lab = np.arange(len(P))
    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]; i = lab[i]
        return i
    for i, j in cKDTree(P).query_pairs(tol):
        a, b = find(i), find(j)
        if a != b: lab[max(a, b)] = min(a, b)
    root = np.array([find(i) for i in range(len(P))])
    return np.unique(root, return_inverse=True)[1]


def alloc(alpha):
    z = np.array([1.0/(i + 2)**alpha for i in range(len(H.RANKED))]); z = z/z.sum()*(1 - H.INPOST)
    v = {"InPost": H.INPOST}; v.update({k: float(x) for k, x in zip(H.RANKED, z)}); return v


def main(stages):
    D = load(); do = lambda s: s in stages

    if do("base"):
        D["base"] = {"net": list(BASE), "steers": list(STEERS), "dense": {}}
        for rho in DENSE:
            M = market(rho)
            D["base"]["dense"][str(rho)] = thresholds(M, detail=rho in (0.0, 0.5, 1.0))
            print("rho", rho, {k: round(v["fol"], 3) for k, v in D["base"]["dense"][str(rho)].items()}, flush=True)
        M = market(1.0)
        D["base"]["out"] = {k: dict(mode=M.out(k)["mode"], s=M.out(k)["s"], r=M.out(k)["r"], me=M.out(k)["meO"],
                                    D=M.out(k)["D"], B=M.out(k)["B"]) for k in M.names}
        D["base"]["q"] = M.q
        save(D)

    if do("owner"):
        D["owner"] = {}
        for rho in ANCH:
            M = market(rho); t = time.time()
            aP = M.owner(); aW = M.owner(objective="W"); aWx = M.owner(objective="Wext")
            a0 = M.evaluate(M.largest(0.0), 0.0, exact=True)
            lo = M.evaluate(M.smallest(aP["a"]), aP["a"], exact=True)
            D["owner"][str(rho)] = dict(aP=slim(aP), aW=slim(aW), aWext=slim(aWx), a0=slim(a0), aP_smallest=slim(lo, rows=False),
                                        n_eq=len(M.sustainable(aP["a"])))
            print(f"rho={rho} aP={aP['a']:.4f} R={aP['R']:.0f} W={aP['W']:.0f} Wext={aP['Wext']:.0f} km={aP['km']:.0f} "
                  f"out={[k for k in M.names if k not in aP['S']]} sInP={aP['rows']['InPost']['sS']:.3f} | aW={aW['a']:.4f} "
                  f"W={aW['W']:.0f} R={aW['R']:.0f} n={len(aW['S'])} | aWext={aWx['a']:.3f} Wext={aWx['Wext']:.0f} | "
                  f"a0: W={a0['W']:.0f} km={a0['km']:.0f} | eq at aP {D['owner'][str(rho)]['n_eq']} smallest n={len(lo['S'])} "
                  f"[{time.time()-t:.0f}s]", flush=True)
            save(D)

    if do("scan") or do("ramsey"):
        D["scan"] = {}; D["ramsey"] = {}
        for rho in (1.0, 0.0):
            M = market(rho); rows = frontier(M); D["scan"][str(rho)] = rows; D["ramsey"][str(rho)] = {}
            for kloc in range(0, 7501, 500):
                K = kloc*M.mS/365.0; r = ramsey(rows, K)
                D["ramsey"][str(rho)][str(kloc)] = None if r is None else {x: r[x] for x in ("a", "n", "Q", "R", "W", "Wext")}
                print(rho, "cost per locker-year", kloc, "per day %.0f" % K,
                      "infeasible" if r is None else f"a={r['a']:.3f} n={r['n']} R={r['R']:.0f} W={r['W']:.0f} "
                      f"sInP={r['V']['InPost']/M.q['InPost']:.3f}", flush=True)
        save(D)

    if do("twopart"):
        D["twopart"] = {}
        for rho in (1.0, 0.0):
            M = market(rho); cells = []
            for a in [round(x, 3) for x in np.arange(0.0, 0.60, 0.01)]:
                S, g = M.largest_T(a, 0.0); seen = set()
                for T in sorted(set([0.0] + [max(v, 0.0) for v in g.values()])):
                    for Tt in (T, max(T - 1e-6, 0.0)):
                        S2, g2 = M.largest_T(a, Tt)
                        if not S2 or tuple(S2) in seen: continue
                        seen.add(tuple(S2)); Tmax = min(g2.values()); ev = M.evaluate(S2, a)
                        cells.append(dict(a=a, T=Tmax, n=len(S2), Q=ev["Q"], profit=len(S2)*Tmax + ev["R"], W=ev["W"],
                                          Wext=ev["Wext"], out=[k for k in M.names if k not in S2]))
            best = max(cells, key=lambda c: c["profit"])
            D["twopart"][str(rho)] = dict(best=best, cells=cells)
            print(rho, "profit-max two-part tariff:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best.items()})
            for kloc in (4000, 5000, 6000, 7000):
                ok = [c for c in cells if c["profit"] >= kloc*M.mS/365.0]
                b = max(ok, key=lambda c: c["W"]) if ok else None
                D["twopart"][str(rho)][f"ramsey_{kloc}"] = b
                print("   welfare-max two-part tariff covering", kloc, "per locker-year:",
                      None if b is None else (b["a"], round(b["T"]), b["n"], round(b["profit"]), round(b["W"])), flush=True)
        save(D)

    if do("disc"):
        D["disc"] = {}
        for rho in (1.0, 0.0):
            M = market(rho); d = discriminatory(M, [round(x, 3) for x in np.arange(0.02, 0.66, 0.005)])
            D["disc"][str(rho)] = d
            print(rho, "discriminatory: R=%.0f W=%.0f Q=%.0f" % (d["R"], d["W"], d["Q"]), {k: v for k, v in d["fee"].items()}, flush=True)
        save(D)

    if do("regimes"):
        D["regimes"] = {}
        for rho in (1.0, 0.0):
            for tag, kw in (("selective", {}), ("full listing", dict(steers=(0.0,))), ("exclusive", dict(hybrid=False))):
                s = summary(market(rho, **kw), full=True); D["regimes"][f"{tag}|{rho}"] = s; line(f"{tag} rho={rho:g}", s)
        save(D)

    if do("size"):
        D["size"] = {}
        for rule, seeds in (("rand", (0, 1, 2)), ("sites", (0,)), ("pop", (0,))):
            for m in (250, 500, 1000, 1713, 2500, 2832):
                for sd in seeds:
                    if rule == "rand" and sd > 0 and m not in (500, 1713): continue
                    s = summary(market(1.0, net=(rule, m, sd))); D["size"][f"{rule}_{m}_{sd}"] = s
                    line(f"{rule} m={m} seed={sd}", s)
            save(D)

    if do("sep"):
        D["sep"] = {}
        for rho in (1.0, 0.0):
            M = H.Market(H.Par(rho=rho, e=E_EXT), H.LOCK, skey="all", own={}, hybrid=False)
            s = summary(M, full=True); D["sep"][str(rho)] = s; line(f"separation rho={rho:g}", s)
        save(D)

    if do("rhohet"):
        D["rhohet"] = {}
        big = ("InPost", "DPD", "Allegro", "ORLEN")
        prof = {"large separate, small mixed": {k: (1.0 if k in big else 0.0) for k in H.CARRIERS},
                "large mixed, small separate": {k: (0.0 if k in big else 1.0) for k in H.CARRIERS},
                "InPost separate, others mixed": {k: (1.0 if k == "InPost" else 0.0) for k in H.CARRIERS}}
        for tag, rho in prof.items():
            s = summary(market(rho)); D["rhohet"][tag] = s; line(tag[:28], s)
        save(D)

    if do("robust"):
        D["robust"] = {}
        b = H.Par()
        var = {"base": {}, "h -20%": dict(h=0.8*b.h), "h +20%": dict(h=1.2*b.h),
               "hL -50%": dict(hL=0.5*b.hL), "hL +50%": dict(hL=1.5*b.hL),
               "c -20%": dict(c=0.8*b.c), "c +20%": dict(c=1.2*b.c),
               "ell = 0": dict(ell=0.0), "ell x2": dict(ell=2*b.ell),
               "omega = 0": dict(omega=0.0), "omega = 0.05": dict(omega=0.05),
               "lambda 30": dict(lam=30.0), "lambda 120": dict(lam=120.0),
               "gamma 0.20": dict(gam=0.20), "gamma 0.50": dict(gam=0.50),
               "pi 0.50": dict(pop=0.50), "pi 1.20": dict(pop=1.20),
               "volume alloc 2025": dict(vol=alloc(1.69)), "volume alloc 2026": dict(vol=alloc(2.61)),
               "market -25%": dict(qtot=0.75*H.Q_TOT), "market +25%": dict(qtot=1.25*H.Q_TOT)}
        for th in (2.0, 4.0, 2*H.THETA_CAL):            # the last value prices the round trip to the PL
            if round(th, 4) not in H.TAU_FIT: H.TAU_FIT[round(th, 4)] = H.fit_tau(th)
            var["theta x2" if th > 5 else f"theta {th:g}"] = dict(theta=th, tau=H.TAU_FIT[round(th, 4)])
        v = dict(H.VOL); a = v.pop("Allegro"); rest = sum(v[k] for k in H.RANKED if k in v)
        var["Allegro volume reassigned"] = dict(vol={k: (x if k == "InPost" else x*(1 + a/rest)) for k, x in v.items()})
        for rho in (1.0, 0.0):
            D["robust"][str(rho)] = {}
            for tag, kw in var.items():
                s = summary(market(rho, **dict(kw))); D["robust"][str(rho)][tag] = s; line(f"{rho:g} {tag}", s)
            for f in (0.76, 0.9, 1.1):                  # 0.76: tour constant matched to routed tours (check_tours.py)
                k0 = H.KAP; H.KAP = f*k0
                s = summary(market(rho)); H.KAP = k0
                if f == 0.76: D.setdefault("kappa076", {})[str(rho)] = s
                else: D["robust"][str(rho)][f"kappa x{f}"] = s
                line(f"{rho:g} kappa x{f}", s)
            save(D)
        D["tau_fit"] = {str(k): v for k, v in H.TAU_FIT.items()}; save(D)

    if do("ownsize"):
        D["ownsize"] = {}
        M0 = market(1.0); aP = M0.owner(); VP = {k: aP["rows"][k]["V"] for k in M0.names}; QP = aP["Q"]
        rng = np.random.default_rng(7)
        for k, ks in (("InPost", (0, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1713)), ("UPS", (0, 50, 100, 150, 200, 251))):
            pts = H.OWNPTS[k]; perm = rng.permutation(len(pts)); rows = []
            for n in ks:
                own = dict(H.OWNPTS); own[k] = pts[perm[:n]]
                if n == 0: own.pop(k)
                Qm = QP - VP[k]
                Ms = market(1.0, own=own); Mf = market(1.0, own=own, steers=(0.0,))
                bs = Ms.best_in(k, aP["a"], Qm); gs = Ms.out(k)["B"] - bs["cost"]
                rows.append(dict(n=n, exit_sel=Ms.threshold(k, Qm), exit_full=Mf.threshold(k, Qm),
                                 delta_full=Mf.decompose(k, Qm)["delta"], share_at_aP=(bs["sS"] if gs >= 0 else 0.0),
                                 s_out=Ms.out(k)["s"]))
                print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in rows[-1].items()}, flush=True)
            D["ownsize"][k] = rows
        D["ownsize"]["aP"] = aP["a"]; save(D)

    if do("volume"):
        D["volume"] = {}
        qs = [300, 600, 1200, 2500, 5000, 10000, 20000, 40000, 80000, 122500]
        for rho in (1.0, 0.5, 0.0):
            M = market(rho); aP = M.owner(); Qm = aP["Q"] - aP["rows"]["InPost"]["V"]; rows = []
            for q in qs:
                M2 = market(rho, vol={**H.VOL, "InPost": q/H.Q_TOT})
                rows.append((q, M2.threshold_noown("InPost", Qm), M2.threshold("InPost", Qm)))
            D["volume"][str(rho)] = dict(Qm=Qm, rows=rows)
            print(rho, [(r[0], round(r[1], 3), round(r[2], 3)) for r in rows], flush=True)
        save(D)

    if do("colo"):
        D["colo"] = {"count": {}}
        mg = {k: groups(P) for k, P in H.OWNPTS.items()}
        for k, g in mg.items(): D["colo"]["count"][k] = (int(len(g)), int(g.max()) + 1)
        gall = groups(H.LOCK); D["colo"]["count"]["all operators"] = (int(len(gall)), int(gall.max()) + 1)
        print(D["colo"]["count"])
        s = summary(market(1.0, merge=mg)); D["colo"]["merged"] = s; line("co-located merged", s)
        save(D)

    if do("missing"):
        D["missing"] = {}
        rng = np.random.default_rng(11)
        for x in (0.25, 0.5, 1.0):
            own = {}
            for k, P in H.OWNPTS.items():
                add = H.SAMPLE[rng.choice(len(H.SAMPLE), size=int(round(x*len(P))), replace=False)]
                own[k] = P if k == "InPost" else np.vstack([P, add])
            s = summary(market(1.0, own=own)); D["missing"][f"rivals +{int(100*x)}%"] = s; line(f"rivals own +{int(100*x)}%", s)
        own = dict(H.OWNPTS); P = own["InPost"]; own["InPost"] = P[rng.permutation(len(P))[:int(0.9*len(P))]]
        s = summary(market(1.0, own=own)); D["missing"]["InPost -10%"] = s; line("InPost own -10%", s)
        save(D)


if __name__ == "__main__":
    main(sys.argv[1:])
    print("fixed points that did not converge:", len(H.UNCONVERGED))
