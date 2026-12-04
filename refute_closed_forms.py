"""Refutation tests for the closed-form results of Sections 4.2 and 4.3.

Each test draws random parameter values, computes the object by brute force
from the definitions of Section 3 (cost, offer, share floor, threshold), and
compares it with the statement in the paper. A test that finds no failure does
not prove the statement; the proofs are in Appendix A. A test that finds a
failure refutes the statement or the implementation of the test. About half of the
draws carry boundary or degenerate values chosen on purpose (see draw()).

Objects tested: Proposition 3 (break-even share), Proposition 4 (shape of the
gain, uniqueness, monotonicity in the fee), Lemma 1 (no offer at the margin),
Proposition 5 (threshold bound and equality case), Proposition 6 (volume
derivative and the sign conditions), Corollary 1 (a) and (b).

For the three derivative formulas, the script also records the largest gap between the formula and a central
finite difference of the brute-force threshold, as a fraction of the sum of the absolute values of the terms of
the formula. The counts and these gaps are written to refute_closed_forms.json beside the script.

Usage: python3 refute_closed_forms.py [number of draws] [seed]
"""
import sys
import os
import json
import math
import numpy as np
from scipy.optimize import minimize_scalar, brentq

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261113)


class P:
    """One carrier that uses shared PLs only, in the uniform model."""

    def __init__(s, **k):
        s.__dict__.update(k)

    # externality and its derivative, Eqs. (4)-(5)
    def Phi(s, Q):
        z = Q / s.Qbar
        return s.gam * z - s.pi * z / (1 + z)

    def dPhi(s, Q):
        z = Q / s.Qbar
        return (s.gam - s.pi / (1 + z) ** 2) / s.Qbar

    def d2Phi(s, Q):
        z = Q / s.Qbar
        return 2 * s.pi / (s.Qbar ** 2 * (1 + z) ** 3)

    def stops(s):
        return s.m if s.M is None else s.M

    def u(s, x):
        return (1 - s.rho) * s.stops() + (1 - x) * s.q

    def D(s, x):
        return s.kap * np.sqrt(s.rho * s.stops() * s.A) + s.kap * np.sqrt(np.maximum(s.u(x), 0.0) * s.A)

    def offer(s, x):
        return s.thX * x - s.tau + s.Phi(s.Qm + s.q * x)

    def s0(s):
        f = lambda x: s.offer(x)
        if f(0.0) >= 0:
            return 0.0
        if f(1.0) <= 0:
            return 1.0
        return brentq(f, 0.0, 1.0, xtol=1e-15, rtol=1e-15)

    def Cdoor(s):
        return s.c * s.kap * math.sqrt(s.q * s.A) + s.h * s.q

    def G(s, x, a):
        """Gain at share x and fee a: outside option minus cost, Eq. (7), at the offer that implements x."""
        cost = (s.c * s.D(x) + s.h * (1 - x) * s.q + s.hL * s.stops()
                + (s.ell + a + s.offer(x)) * x * s.q)
        return s.Cdoor() - s.Delta - cost

    def Gstar(s, a, lo=None):
        lo = s.s0() if lo is None else lo
        xs = np.linspace(lo, 1.0, 4001)
        g = s.G(xs, a)
        j = int(np.argmax(g))
        best_x, best_g = xs[j], g[j]
        if 0 < j < len(xs) - 1:
            r = minimize_scalar(lambda x: -s.G(x, a), bounds=(xs[j - 1], xs[j + 1]), method="bounded",
                                options={"xatol": 1e-14})
            if -r.fun > best_g:
                best_x, best_g = r.x, -r.fun
        return best_g, best_x

    def threshold(s):
        """Highest fee with a nonnegative gain, by bisection on the fee; 0 if the gain is negative at a zero fee."""
        lo0 = s.s0()
        g0, _ = s.Gstar(0.0, lo0)
        if g0 < 0:
            return 0.0, None, g0
        hi = 1.0
        while s.Gstar(hi, lo0)[0] >= 0:
            hi *= 2
            if hi > 1e6:
                raise RuntimeError("no upper bound")
        a = brentq(lambda t: s.Gstar(t, lo0)[0], 0.0, hi, xtol=1e-14, rtol=1e-14)
        return a, s.Gstar(a, lo0)[1], g0


def draw(fixed_phi=False, rho=None):
    """Random values, with boundary and degenerate values drawn on purpose in about half of the cases:
    as many PLs as allowed (mu = 1/2), the kink of the break-even share (mu = 1/4, rho = 1/(4 mu)), very few PLs,
    the two routing modes, no stop cost, no congestion or no popularity, an empty network, and shares without an
    offer close to 0 and to 1."""
    edge = rng.random() < 0.5
    q = float(np.exp(rng.uniform(math.log(200), math.log(50000))))
    mu = float(np.exp(rng.uniform(math.log(0.002), math.log(0.5))))
    if edge and rng.random() < 0.5:
        mu = float(rng.choice([0.5, 0.25, 0.2500001, 0.002, 1.0 / q]))
    m = mu * q
    r = rng.random()
    rho_ = rho if rho is not None else (0.0 if r < 0.2 else 1.0 if r < 0.4 else float(rng.random()))
    if rho is None and edge and rng.random() < 0.3:
        rho_ = min(1.0, 1.0 / (4 * mu))
    gam, pi = (0.0, 0.0) if fixed_phi else (float(rng.uniform(0, 1.0)), float(rng.uniform(0, 1.0)))
    if edge and not fixed_phi:
        k = rng.integers(0, 4)
        gam, pi = (0.0, pi) if k == 0 else (gam, 0.0) if k == 1 else (gam, gam) if k == 2 else (gam, pi)
    p = _draw_rest(q, m, rho_, gam, pi)
    if edge:
        if rng.random() < 0.3:
            p.hL = 0.0
        if rng.random() < 0.3:
            p.Qm = 0.0
        if rng.random() < 0.4:   # a share without an offer close to 0 or to 1
            target = float(rng.choice([0.002, 0.02, 0.98, 0.998]))
            p.tau = p.thX * target + p.Phi(p.Qm + p.q * target)
    return p


def _draw_rest(q, m, rho_, gam, pi):
    return P(q=q, m=m, M=None, rho=rho_, A=float(rng.uniform(50, 2000)), kap=float(rng.uniform(0.5, 1.0)),
             c=float(rng.uniform(0.2, 2.0)), h=float(rng.uniform(0.5, 3.0)), ell=float(rng.uniform(0.05, 0.5)),
             hL=float(rng.uniform(0.0, 3.0)), thX=float(rng.uniform(0.2, 5.0)), tau=float(rng.uniform(-0.5, 2.5)),
             gam=gam, pi=pi, Qbar=q * float(rng.uniform(0.2, 5.0)), Qm=q * float(rng.uniform(0.0, 5.0)),
             Delta=0.0)


def reg_holds(p):
    Q = np.linspace(p.Qm, p.Qm + p.q, 2001)
    return float(np.min(p.thX + p.q * p.dPhi(Q))) > 1e-9


fails = {}
count = {}
worst = {}
TOL = 1e-4   # largest admissible gap of a derivative formula, as a fraction of the sum of its absolute terms


def gap(name, fd, formula, size):
    g = abs(fd - formula) / size
    worst[name] = max(worst.get(name, 0.0), g)
    rec(name, g <= TOL)


def rec(name, ok):
    count[name] = count.get(name, 0) + 1
    if not ok:
        fails[name] = fails.get(name, 0) + 1


# ---------------------------------------------------------------- Proposition 3
for _ in range(N):
    p = draw()
    mu = p.m / p.q
    S = lambda x: p.c * p.kap * math.sqrt(p.q * p.A) - p.c * p.D(x)
    sb = 2 * math.sqrt(p.rho * mu) + (1 - 2 * p.rho) * mu
    rec("P3 S(0)<0", S(0.0) < 0)
    rec("P3 0<sbar<=1", 0 < sb <= 1 + 1e-12)
    rec("P3 S(sbar)=0", abs(S(min(sb, 1.0))) < 1e-9 * p.c * p.kap * math.sqrt(p.q * p.A))
    xs = np.linspace(0, 0.999, 500)
    v = S(xs)
    rec("P3 increasing", bool(np.all(np.diff(v) > 0)))
    rec("P3 convex", bool(np.all(np.diff(v, 2) > -1e-9 * abs(v).max())))
    sbf = lambda mu_, rho_: 2 * math.sqrt(rho_ * mu_) + (1 - 2 * rho_) * mu_
    mu2 = min(0.5, mu * 1.01)
    if mu2 > mu:
        rec("P3 increasing in mu", sbf(mu2, p.rho) > sbf(mu, p.rho))
    r1, r2 = sorted(rng.random(2))
    if r2 - r1 > 1e-6:
        peak = 1 / (4 * mu)
        if r2 <= min(1.0, peak):
            rec("P3 rho increasing part", sbf(mu, r2) > sbf(mu, r1))
        elif r1 >= peak:
            rec("P3 rho decreasing part", sbf(mu, r2) < sbf(mu, r1))

for _ in range(N // 4):  # the decreasing branch in rho needs more than a quarter as many PLs as parcels
    mu = float(rng.uniform(0.2501, 0.5))
    sbf = lambda rho_: 2 * math.sqrt(rho_ * mu) + (1 - 2 * rho_) * mu
    peak = 1 / (4 * mu)
    r1, r2 = sorted(rng.uniform(peak, 1.0, 2))
    if r2 - r1 > 1e-6:
        rec("P3 rho decreasing part", sbf(r2) < sbf(r1))
    rec("P3 sbar<=1 above a quarter", max(sbf(x) for x in np.linspace(0, 1, 401)) <= 1 + 1e-12)

# --------------------------------------------- Proposition 4, Lemma 1, Proposition 5
for _ in range(N):
    p = draw()
    if rng.random() < 0.3:
        p.Delta = float(rng.uniform(0, 0.2)) * p.Cdoor()  # an outside option cheaper than home delivery
    if not reg_holds(p):
        continue
    s0 = p.s0()
    if s0 >= 1 - 1e-6:
        continue
    a = float(rng.uniform(0, 1.5))
    xs = np.linspace(s0, 1.0, 20001)[:-1] if p.rho == 1.0 else np.linspace(s0, 1.0, 20001)
    Q = p.Qm + p.q * xs
    uu = p.u(xs)
    cka = p.c * p.kap * math.sqrt(p.A)
    S1 = cka * p.q / (2 * np.sqrt(uu))
    S2 = cka * p.q ** 2 / (4 * uu ** 1.5)
    psi = p.h - p.ell + p.tau - p.Phi(Q)
    G1 = S1 + p.q * (psi - a) - 2 * p.q * p.thX * xs - p.q ** 2 * xs * p.dPhi(Q)
    G2 = S2 - 2 * p.q * (p.thX + p.q * p.dPhi(Q)) - p.q ** 3 * xs * p.d2Phi(Q)
    # the derivative formulas of Eq. (A.1) against finite differences of the gain itself
    k = len(xs) // 3
    # the step is scaled to the distance from both ends of the interval: at rho = 1 the derivative diverges at
    # s = 1, and a fixed step gives a truncation error of the order (step / (1 - s))^2
    e = 1e-3 * min(1e-3, 1 - xs[k], xs[k] - s0)
    fd1 = (p.G(xs[k] + e, a) - p.G(xs[k] - e, a)) / (2 * e)
    size = S1[k] + p.q * abs(psi[k] - a) + 2 * p.q * p.thX * xs[k] + p.q ** 2 * xs[k] * abs(p.dPhi(Q[k]))
    rec("P4 G' formula", abs(fd1 - G1[k]) <= 1e-5 * size + 1e-14 * abs(p.Cdoor()) / e)
    if G2[0] >= 0:
        continue
    # strict convexity of G'' and the sign pattern
    d2 = np.diff(G2, 2)
    rec("P4 G'' convex", bool(np.all(d2 > -1e-9 * np.abs(G2).max())))
    sign = np.sign(G2)
    changes = int(np.sum(sign[1:] != sign[:-1]))
    rec("P4 at most one sign change", changes <= 1 and sign[0] < 0)
    if p.rho == 1.0:
        rec("P4 case (b) at rho=1", changes == 1)
    # uniqueness below 1 under condition (27)
    Phi1, Phi0 = p.Phi(p.Qm + p.q), p.Phi(p.Qm + p.q * s0)
    Xi = cka / (p.q * (1 - s0)) * (math.sqrt(p.u(s0)) - math.sqrt((1 - p.rho) * p.m))
    psi0 = p.h - p.ell + p.tau - Phi0
    lhs, rhs = Xi + psi0 - a, p.thX * (1 + s0) + (Phi1 - Phi0) / (1 - s0)
    g = p.G(np.linspace(s0, 1.0, 20001), a)
    if changes == 1 and lhs < rhs - 1e-6:
        j = int(np.argmax(g))
        rec("P4 maximizer below 1", j < len(g) - 1)
        loc = [i for i in range(1, len(g) - 1) if g[i] >= g[i - 1] and g[i] >= g[i + 1]]
        rec("P4 one interior local maximum at most", len(loc) <= 1)
    # the identity for G(1)-G(s0)
    rec("P4 G(1)-G(s0) identity",
        abs((g[-1] - g[0]) - p.q * (1 - s0) * (lhs - rhs)) <= 1e-8 * (abs(g).max() + 1))
    # interior maximizer falls with the fee
    _, x1 = p.Gstar(a, s0)
    _, x2 = p.Gstar(a + 0.01, s0)
    if s0 + 1e-4 < x1 < 1 - 1e-4 and s0 + 1e-4 < x2 < 1 - 1e-4 and abs(x1 - x2) < 0.2:
        rec("P4 interior share falls with fee", x2 < x1)

    # threshold, Lemma 1, Proposition 5
    if s0 <= 1e-6:
        continue
    astar, xstar, g0 = p.threshold()
    mu = p.m / p.q
    sb = 2 * math.sqrt(p.rho * mu) + (1 - 2 * p.rho) * mu
    bound = (p.h - p.ell) + cka / (p.q * s0) * (math.sqrt(p.u(sb)) - math.sqrt(p.u(s0))) \
        - p.hL * p.m / (p.q * s0) - p.Delta / (p.q * s0)
    rec("P5 bound", astar >= bound - 1e-9 * (1 + abs(bound)))
    if g0 > 1e-6 and xstar is not None:
        at_floor = xstar - s0 < 1e-7
        equal = abs(astar - bound) < 1e-8 * (1 + abs(bound))
        clear = abs(astar - bound) > 1e-5 or at_floor
        if clear:
            rec("P5 equality iff s0 optimal", at_floor == equal)
        if equal:
            signlhs = cka * (math.sqrt(p.u(sb)) - math.sqrt(p.u(s0)))
            if abs(astar - (p.h - p.ell)) > 1e-7:
                rec("P5 sign condition", (astar > p.h - p.ell) == (signlhs > p.hL * p.m + p.Delta))
            if p.Delta == 0 and astar > p.h - p.ell + 1e-7:
                rec("P5 requires s0>sbar", s0 > sb)
        # Lemma 1 at the threshold fee, where its hypotheses hold
        G2s0 = S2[0] - 2 * p.q * (p.thX + p.q * p.dPhi(Q[0])) - p.q ** 3 * s0 * p.d2Phi(Q[0])
        if G2s0 < 0 and xstar < 1 - 1e-6:
            cond_rhs = psi0 - 2 * p.thX * s0 - p.q * p.dPhi(p.Qm + p.q * s0) * s0 + cka / (2 * math.sqrt(p.u(s0)))
            if abs(astar - cond_rhs) > 1e-5:
                rec("L1 zero offer iff (29)", at_floor == (astar >= cond_rhs))


# -------------------------------------------------- Proposition 6 and Corollary 1
def conditions_ok(p, astar, xstar):
    """Hypotheses of Proposition 4 at the threshold fee, maximizer below 1 and unique, positive threshold."""
    if astar <= 1e-6 or xstar is None or xstar >= 1 - 1e-4:
        return False
    s0 = p.s0()
    if s0 >= 1 - 1e-6 or not reg_holds(p):
        return False
    cka = p.c * p.kap * math.sqrt(p.A)
    Q0 = p.Qm + p.q * s0
    G2s0 = cka * p.q ** 2 / (4 * p.u(s0) ** 1.5) - 2 * p.q * (p.thX + p.q * p.dPhi(Q0)) - p.q ** 3 * s0 * p.d2Phi(Q0)
    if G2s0 >= 0:
        return False
    g = p.G(np.linspace(s0, 1.0, 8001), astar)
    return g[-1] < g.max() - 1e-7 * (abs(g).max() + 1)


def fd_threshold(p, set_q, rel=2e-5):
    q0 = p.q
    out = []
    for qq in (q0 * (1 - rel), q0 * (1 + rel)):
        set_q(p, qq)
        out.append(p.threshold()[0])
    set_q(p, q0)
    return (out[1] - out[0]) / (2 * rel * q0)


def set_q_plain(p, qq):
    p.q = qq


for _ in range(N):
    p = draw(fixed_phi=True)
    astar, xstar, g0 = p.threshold()
    if not conditions_ok(p, astar, xstar):
        continue
    cka = p.c * p.kap * math.sqrt(p.A)
    uu = p.u(xstar)
    eta = p.hL * p.m / (cka * math.sqrt(p.q))
    Lam = 2 * math.sqrt(p.rho * p.m) + math.sqrt(uu) + (1 - p.rho) * p.m / math.sqrt(uu) - math.sqrt(p.q)
    formula = cka / (2 * p.q ** 2 * xstar) * (Lam + 2 * eta * math.sqrt(p.q))
    fd = fd_threshold(p, set_q_plain)
    size = cka / (2 * p.q ** 2 * xstar) * (2 * math.sqrt(p.rho * p.m) + math.sqrt(uu) + (1 - p.rho) * p.m / math.sqrt(uu)
                                           + math.sqrt(p.q) + 2 * eta * math.sqrt(p.q))
    scale = size
    gap("P6 derivative", fd, formula, size)
    mu = p.m / p.q
    if p.rho == 1.0 and abs(formula) > 1e-3 * scale:
        rec("P6 (a) sign", (formula > 0) == (1 - math.sqrt(1 - xstar) < 2 * math.sqrt(mu) + 2 * eta))
        if xstar < 2 * math.sqrt(mu) - mu:
            rec("P6 (a) sufficient", formula > 0)
    if p.rho == 0.0 and abs(formula) > 1e-3 * scale:
        rec("P6 (b) sign", (formula < 0) == ((1 - xstar + 2 * mu) / math.sqrt(1 - xstar + mu) + 2 * eta < 1))

# Corollary 1(a): the number of PLs visited rises with volume at a constant elasticity
for _ in range(N):
    p = draw(fixed_phi=True)
    eps = float(rng.random())
    M0, q0 = p.m * float(rng.uniform(0.3, 1.0)), p.q
    p.M = M0

    def set_q_M(p_, qq, M0=M0, q0=q0, eps=eps):
        p_.q = qq
        p_.M = M0 * (qq / q0) ** eps

    astar, xstar, g0 = p.threshold()
    if not conditions_ok(p, astar, xstar):
        continue
    cka = p.c * p.kap * math.sqrt(p.A)
    uu = p.u(xstar)
    eta = p.hL * p.M / (cka * math.sqrt(p.q))
    br = ((2 - eps) * math.sqrt(p.rho * p.M) + math.sqrt(uu) + (1 - eps) * (1 - p.rho) * p.M / math.sqrt(uu)
          - math.sqrt(p.q) + 2 * (1 - eps) * eta * math.sqrt(p.q))
    formula = cka / (2 * p.q ** 2 * xstar) * br
    fd = fd_threshold(p, set_q_M)
    size = cka / (2 * p.q ** 2 * xstar) * ((2 - eps) * math.sqrt(p.rho * p.M) + math.sqrt(uu)
                                           + (1 - eps) * (1 - p.rho) * p.M / math.sqrt(uu) + math.sqrt(p.q)
                                           + 2 * (1 - eps) * eta * math.sqrt(p.q))
    gap("C1 (a) derivative", fd, formula, size)

# Corollary 1(b): the externality responds to the carrier's volume
for _ in range(3 * N):
    p = draw()
    if not reg_holds(p):
        continue
    s0 = p.s0()
    if not (1e-3 < s0 < 1 - 1e-3):
        continue
    astar, xstar, g0 = p.threshold()
    if not conditions_ok(p, astar, xstar):
        continue
    cka = p.c * p.kap * math.sqrt(p.A)
    Q = p.Qm + p.q * s0
    uu = p.u(s0)
    psi0 = p.h - p.ell + p.tau - p.Phi(Q)
    cond_rhs = psi0 - 2 * p.thX * s0 - p.q * p.dPhi(Q) * s0 + cka / (2 * math.sqrt(uu))
    if astar < cond_rhs + 1e-3:  # condition (29) must hold strictly
        continue
    eta = p.hL * p.m / (cka * math.sqrt(p.q))
    Lam = 2 * math.sqrt(p.rho * p.m) + math.sqrt(uu) + (1 - p.rho) * p.m / math.sqrt(uu) - math.sqrt(p.q)
    first = cka / (2 * p.q ** 2 * s0) * (Lam + 2 * eta * math.sqrt(p.q))
    second = -p.dPhi(Q) / (p.thX + p.q * p.dPhi(Q)) * (cka / (2 * math.sqrt(uu)) + p.h - p.ell - astar)
    fd = fd_threshold(p, set_q_plain)
    size = cka / (2 * p.q ** 2 * s0) * (2 * math.sqrt(p.rho * p.m) + math.sqrt(uu) + (1 - p.rho) * p.m / math.sqrt(uu)
                                        + math.sqrt(p.q) + 2 * eta * math.sqrt(p.q)) + abs(second)
    gap("C1 (b) derivative", fd, first + second, size)

print("%-40s %8s %8s" % ("test", "cases", "failures"))
for k in sorted(count):
    print("%-40s %8d %8d" % (k, count[k], fails.get(k, 0)))
print("total failures:", sum(fails.values()))
print("largest gap of each derivative formula, as a fraction of the sum of its absolute terms:")
for k in sorted(worst):
    print("   %-22s %.2e" % (k, worst[k]))
json.dump({"draws": N, "tests": {k: [count[k], fails.get(k, 0)] for k in sorted(count)}, "largest_gap": worst,
           "tolerance": TOL},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "refute_closed_forms.json"), "w"), indent=1)
