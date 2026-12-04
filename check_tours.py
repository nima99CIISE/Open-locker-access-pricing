"""Routed tours against the continuous approximation kappa*sqrt(n*A) used in the model.
Stops are drawn from the population-weighted recipient sample; tours are solved with LKH (elkai),
Euclidean distances rounded to the meter. Writes check_tours.json."""
import json, os, time
import numpy as np, elkai
from scipy.spatial import cKDTree
import hyb as H, siting as ST

rng = np.random.default_rng(3)
A, KAP = H.AREA, H.KAP
SH = ST.sites("rand", 1713, 0); TREE = cKDTree(SH)


def tour(P):
    n = len(P)
    if n < 2: return 0.0
    if n < 4: return float(2*np.hypot(*(P[0] - P[-1])))
    D = np.rint(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])*1000).astype(int)
    t = elkai.DistanceMatrix(D.tolist()).solve_tsp(runs=1)
    return float(sum(D[t[i], t[i + 1]] for i in range(len(t) - 1)))/1000.0


res = {"home": [], "diverted": []}
for n in (250, 500, 1000, 2000):
    for d in range(3):
        P = H.SAMPLE[rng.choice(len(H.SAMPLE), n, replace=False)]; L = tour(P)
        U = np.column_stack([rng.uniform(0, np.sqrt(A), n), rng.uniform(0, np.sqrt(A), n)]); Lu = tour(U)
        res["home"].append(dict(n=n, L=L, ca=KAP*np.sqrt(n*A), ratio=L/(KAP*np.sqrt(n*A)), uniform_ratio=Lu/(KAP*np.sqrt(n*A))))
        print("home", n, d, "routed/CA population %.3f uniform square %.3f" % (res["home"][-1]["ratio"], res["home"][-1]["uniform_ratio"]), flush=True)

share = 0.775
for n in (1000, 2000):
    for d in range(3):
        P = H.SAMPLE[rng.choice(len(H.SAMPLE), n, replace=False)]
        dist, j = TREE.query(P); cut = np.quantile(dist, share); far = dist > cut
        Lall = tour(P); Lfar = tour(P[far]); Lrand = tour(P[rng.choice(n, int(far.sum()), replace=False)])
        lock = SH[np.unique(j[~far])]; Lloc = tour(lock); Lmix = tour(np.vstack([lock, P[far]]))
        M = len(lock); nf = int(far.sum())
        row = dict(n=n, home_left=nf, lockers=M, L_all=Lall, L_far=Lfar, L_random=Lrand, L_lockers=Lloc, L_mixed=Lmix,
                   far_over_random=Lfar/Lrand,
                   saving_routed_sep=Lall - Lloc - Lfar, saving_ca_sep=KAP*np.sqrt(A)*(np.sqrt(n) - np.sqrt(M) - np.sqrt(nf)),
                   saving_routed_mix=Lall - Lmix, saving_ca_mix=KAP*np.sqrt(A)*(np.sqrt(n) - np.sqrt(M + nf)))
        res["diverted"].append(row)
        print("diverted", n, d, {k: round(v, 2) for k, v in row.items()}, flush=True)
json.dump(res, open(os.path.join(H.ROOT, "check_tours.json"), "w"), indent=0)
