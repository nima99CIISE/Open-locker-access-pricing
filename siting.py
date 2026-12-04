"""Sites for the carrier-agnostic network.

pop    population-based: k-means centroids of the population-weighted recipient sample
sites  a random subset of the existing locker sites in the census (all operators)
rand   sites drawn at random in proportion to population
"""
import os, numpy as np
from sklearn.cluster import KMeans
import hyb as H

CACHE = os.path.join(H.ROOT, "sites_cache.npz")
_C = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}


def sites(rule, m, seed=0):
    key = f"{rule}_{m}_{seed}"
    if key in _C:
        return _C[key]
    rng = np.random.default_rng(1000 + seed)
    if rule == "pop":
        sub = H.SAMPLE[rng.choice(len(H.SAMPLE), size=100_000, replace=False)]
        pts = KMeans(n_clusters=m, n_init=1, max_iter=30, random_state=1000 + seed).fit(sub).cluster_centers_
    elif rule == "sites":
        pts = H.LOCK[rng.choice(len(H.LOCK), size=m, replace=False)]
    elif rule == "rand":
        pts = H.SAMPLE[rng.choice(len(H.SAMPLE), size=m, replace=False)]
    else:
        raise ValueError(rule)
    _C[key] = pts
    np.savez_compressed(CACHE, **_C)
    return pts
