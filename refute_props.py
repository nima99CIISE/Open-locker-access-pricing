"""Refutation tests for Propositions 1, 2 and 7. Each test tries to break one sentence of the paper; a failure
would refute it, and a pass confirms nothing. Brute force on random and degenerate plan sets; no shared code
with the model. usage: python refute_props.py"""
import itertools, random
from fractions import Fraction
random.seed(20261113)

def gstar(C0, plans, a):                      # plans: list of (B, V)
    return max(C0 - B - a*V for B, V in plans)

def best(C0, plans, a, tol=1e-12):
    g = gstar(C0, plans, a); return [(B, V) for B, V in plans if C0 - B - a*V >= g - tol]

def plan_sets():
    yield 10.0, [(9.0, 2.0)]                                   # one plan
    yield 10.0, [(10.0, 1.0), (9.0, 3.0)]                      # G*(0) attained by a plan with zero saving
    yield 10.0, [(11.0, 1.0), (12.0, 2.0)]                     # no plan gains at a zero fee
    yield 10.0, [(9.0, 1.0), (9.0, 1.0), (8.0, 2.0), (8.0, 2.0)]   # ties
    yield 10.0, [(9.0, 1.0), (8.0, 2.0), (7.0, 3.0)]           # equal ratios
    for _ in range(4000):
        n = random.choice([1, 2, 3, 5, 8, 20])
        C0 = random.uniform(0, 50)
        yield C0, [(random.uniform(0, 60), random.choice([0.001, 0.5, 1.0, random.uniform(0.001, 30)])) for _ in range(n)]

bad = {"1a convex": 0, "1a decreasing": 0, "1b volume": 0, "1b slope": 0, "1c threshold": 0, "7a nesting": 0}
grid = [i*0.05 for i in range(0, 801)]
for C0, P in plan_sets():
    G = [gstar(C0, P, a) for a in grid]
    if any(G[i+1] > G[i] - 1e-12 for i in range(len(G) - 1)): bad["1a decreasing"] += 1          # strictly decreasing
    if any(G[i] > 0.5*(G[i-1] + G[i+1]) + 1e-9 for i in range(1, len(G) - 1)): bad["1a convex"] += 1
    for a, a2 in ((0.0, 0.3), (0.2, 1.7), (1.0, 9.0), (3.0, 3.0 + 1e-6)):
        if min(V for _, V in best(C0, P, a2)) > max(V for _, V in best(C0, P, a)) + 1e-12:
            pass                                                # allowed only if the two optimal sets differ; the claim is for every pair
        if max(V for _, V in best(C0, P, a2)) > min(V for _, V in best(C0, P, a)) + 1e-9: bad["1b volume"] += 1
    for a in (0.37, 1.13, 4.41):                               # derivative where the optimal plan is unique
        b = best(C0, P, a)
        if len(b) == 1 and len(best(C0, P, a - 1e-6)) == 1 and best(C0, P, a - 1e-6) == b == best(C0, P, a + 1e-6):
            slope = (gstar(C0, P, a + 1e-6) - gstar(C0, P, a - 1e-6))/2e-6
            if abs(slope + b[0][1]) > 1e-5: bad["1b slope"] += 1
    # part (c) in exact rational arithmetic, so that the fee can be set exactly at, just below and just above the threshold
    Fr = [(Fraction(B).limit_denominator(10**6), Fraction(V).limit_denominator(10**6)) for B, V in P]; c0 = Fraction(C0).limit_denominator(10**6)
    astar = max((c0 - B)/V for B, V in Fr) if gstar(c0, Fr, 0) >= 0 else None
    for a in [Fraction(0), Fraction(1, 100), Fraction(1, 2), Fraction(2), Fraction(7)] + ([astar, astar - Fraction(1, 10**9), astar + Fraction(1, 10**9)] if astar is not None else []):
        if a < 0: continue
        joins = gstar(c0, Fr, a) >= 0
        if astar is None:
            if joins: bad["1c threshold"] += 1
        elif joins != (a <= astar): bad["1c threshold"] += 1
    # Proposition 7(a): thresholds over nested plan sets
    k1 = random.randint(1, len(P)); k2 = random.randint(1, k1)
    thr = lambda S: max(max((C0 - B)/V for B, V in S), 0.0) if gstar(C0, S, 0.0) >= 0 else 0.0
    if not (thr(P) >= thr(P[:k1]) - 1e-12 >= thr(P[:k2]) - 2e-12): bad["7a nesting"] += 1
    for a in (0.0, 0.4, 2.0):
        if min(B + a*V for B, V in P) > min(B + a*V for B, V in P[:k1]) + 1e-12: bad["7a nesting"] += 1
print("Propositions 1 and 7(a):", bad)

# Proposition 7(b), exact arithmetic: under exclusive use the own network enters only the outside option, which is
# the cheaper of home delivery and the best number of own PLs used, k <= m_own
bad7b = 0
for _ in range(4000):
    plans = [(Fraction(random.randint(0, 6000), 100), Fraction(random.randint(1, 3000), 100)) for _ in range(random.choice([1, 2, 5]))]
    door = Fraction(random.randint(0, 6000), 100)
    own = [Fraction(random.randint(0, 6000), 100) for _ in range(12)]          # cost when k = 1, ..., 12 own PLs are used
    out = lambda m_own: min([door] + own[:m_own])
    thr = lambda c0: max(max((c0 - B)/V for B, V in plans), Fraction(0)) if max(c0 - B for B, V in plans) >= 0 else Fraction(0)
    m1 = random.randint(0, 11); m2 = random.randint(m1 + 1, 12)
    t1, t2 = thr(out(m1)), thr(out(m2))
    if t2 > t1: bad7b += 1
    if t1 > 0 and ((t2 < t1) != (out(m2) < out(m1))): bad7b += 1
print("Proposition 7(b): failures in 4,000 draws:", bad7b)

# Proposition 2: the identity, on random plans and outside options, including diversion ratios outside [0, 1]
worst = 0.0
for _ in range(20000):
    c, h, ell, hL, om, q = (random.uniform(0.1, 3) for _ in range(5)) if False else (random.uniform(0.1, 3), random.uniform(0.2, 2), random.uniform(0, 0.2), random.uniform(0, 2), random.uniform(0, 0.1), random.uniform(10, 1e5))
    sS, sO = random.uniform(0.001, 0.9), random.choice([0.0, random.uniform(0, 0.09)])
    s = sS + sO; s0 = random.choice([0.0, random.uniform(0, 0.99)]); r, r0 = random.choice([0.0, random.uniform(0, 1)]), random.choice([0.0, random.uniform(0, 1)])
    D, D0, MS, MO, M0 = (random.uniform(0, 5000) for _ in range(5))
    C0 = c*D0 + h*(1 - s0)*q + hL*M0 + (ell + om + r0)*s0*q
    B = c*D + h*(1 - s)*q + hL*(MS + MO) + (ell + r)*s*q + om*sO*q
    delta = (s - s0)/sS
    rhs = delta*(h - ell) + (1 - delta)*om + (c*(D0 - D) - hL*(MS + MO - M0))/(q*sS) - (r*s - r0*s0)/sS
    lhs = (C0 - B)/(q*sS); worst = max(worst, abs(lhs - rhs)/max(1.0, abs(lhs)))
print("Proposition 2: largest relative gap between the two sides over 20,000 draws:", worst)
