"""Calibrated model with a carrier-agnostic (shared) locker network that operates
alongside the carriers' proprietary networks.

A carrier that joins the shared network keeps its own lockers. Each of its
recipients is offered the nearest locker among the carrier's own lockers and the
shared lockers, and the access fee is paid only on parcels collected from shared
lockers. A carrier that stays out uses home delivery or its own lockers.

Geometry (who is nearest to which locker) is tabulated once per carrier and
network configuration on a grid of walking-distance cut-offs; costs are then
evaluated for a whole grid of offers at once.
"""
import os, json
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.environ.get("LOCKER_ROOT", os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
LAT0 = 52.23
KLAT, KLON = 111.32, 111.32*np.cos(np.radians(LAT0))
CANON = [("InPost", ("inpost", "appkomat", "paczkomat")),
         ("Allegro", ("allegro",)), ("DPD", ("dpd",)),
         ("ORLEN", ("orlen",)), ("DHL", ("dhl",)),
         ("UPS", ("ups",)), ("Poczta", ("poczta", "pocztex"))]


def canon(name):
    s = (name or "").lower()
    for lab, keys in CANON:
        if any(k in s for k in keys):
            return lab
    return "other"


def load_lockers():
    """Locker coordinates in a local km frame and the operator of each."""
    feats = json.load(open(os.path.join(ROOT, "warsaw_lockers.geojson")))["features"]
    rows = [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0],
             canon((f.get("properties") or {}).get("operator")
                   or (f.get("properties") or {}).get("brand")))
            for f in feats if (f.get("geometry") or {}).get("type") == "Point"]
    lat = np.array([r[0] for r in rows]); lon = np.array([r[1] for r in rows])
    P = np.column_stack([(lon - lon.mean())*KLON, (lat - lat.mean())*KLAT])
    return P, np.array([r[2] for r in rows])


LOCK, OPER = load_lockers()
N_SAMPLE = 400_000
SAMPLE = np.load(os.path.join(ROOT, "popgrid.npz"), allow_pickle=False)["sample"][:N_SAMPLE]

AREA = 820.0                      # km2, convex hull of the lockers
KAP = 0.7124                      # tour-length constant (Johnson et al. 1996)
POP_SHARE = 2_187_464/37_332_000
Q_TOT = 1397.7e6/365*POP_SHARE    # parcels a day in the region
LAMBDA_BAR = 60.0                 # reference throughput, parcels per locker per day
INPOST = 763.1/1397.7
RANKED = ["DPD", "Allegro", "ORLEN", "GLS", "Poczta", "UPS", "FedEx"]
_z = np.array([1.0/(i + 2) for i in range(len(RANKED))]); _z = _z/_z.sum()*(1 - INPOST)
VOL = {"InPost": INPOST}; VOL.update({k: float(v) for k, v in zip(RANKED, _z)})
CARRIERS = list(VOL)
MIN_OWN = 20                      # networks below this size are not modeled as own networks
OWNPTS = {k: LOCK[OPER == k] for k in CARRIERS if (OPER == k).sum() >= MIN_OWN}

LAB = 17.9                                    # EUR/h, Eurostat lc_lci_lev, Poland, NACE H, 2025
SPEED = 10.0/(24.0/60 + 23.0/3600)            # km/h, TomTom, Warsaw 2025
THETA_CAL = 3.84*1.45*(24710/9490)/(1.34*3.6)  # EUR/km, Wardman et al. (2016), uprated

# distance cut-off grid, km: 5 m steps to 1 km, 20 m to 3 km, 250 m beyond
XG = np.concatenate([np.arange(0.0, 1.0, 0.005), np.arange(1.0, 3.0, 0.02),
                     np.arange(3.0, 25.01, 0.25)])
RG = np.concatenate([[0.0], np.linspace(0.004, 0.2, 50), np.linspace(0.22, 1.6, 70)])  # offers, EUR


class Par:
    """Parameters. Units: EUR, km, parcels, days."""
    def __init__(self, **kw):
        self.A = AREA
        self.c = 0.4443 + LAB/SPEED     # EUR/km, vehicle plus driver while driving
        self.h = 145*LAB/3600           # EUR per home stop
        self.ell = 30*LAB/3600          # EUR per parcel deposited in a locker
        self.hL = 148*LAB/3600          # EUR per locker stop
        self.tau = None                 # EUR, inconvenience of home delivery (fitted; see fit_tau)
        self.theta = THETA_CAL          # EUR/km walked
        self.lam = LAMBDA_BAR
        self.gam, self.pop = 0.35, 0.90
        self.omega = 0.02               # EUR per parcel, operating cost of a locker parcel
        self.rho = 1.0                  # route separation on shared lockers (scalar or dict by carrier)
        self.rho_own = 1.0              # route separation on own lockers (None: same as rho)
        self.e = 0.0                    # EUR per vehicle-km, external cost of driving
        self.__dict__.update(kw)
        if self.tau is None:
            self.tau = TAU_FIT.get(round(self.theta, 4), TAU_FIT[round(THETA_CAL, 4)])

    def rho_of(self, name):
        return self.rho[name] if isinstance(self.rho, dict) else self.rho

    def rho_own_of(self, name):
        if self.rho_own is None:
            return self.rho_of(name)
        return self.rho_own[name] if isinstance(self.rho_own, dict) else self.rho_own

    def phi(self, Q, m):
        """Externality on a network of m lockers carrying Q parcels a day."""
        z = np.maximum(Q, 0.0)/(self.lam*max(m, 1))
        return self.gam*z - self.pop*z/(1.0 + z)


TAU_FIT = {}
UNCONVERGED = []


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
_TREE = {}


def nearest(points, key=None):
    """Distance from every sampled recipient to the nearest of `points`, and its index."""
    if points is None or len(points) == 0:
        return None, None
    if key is not None and key in _TREE:
        return _TREE[key]
    d, j = cKDTree(points).query(SAMPLE, k=1)
    out = (d, j.astype(np.int32))
    if key is not None:
        _TREE[key] = out
    return out


class Geo:
    """Which recipients are nearest to a shared locker and which to an own locker,
    tabulated on the cut-off grid XG.

    FS[b], FO[b]   share of all recipients whose nearest locker is shared (own)
                   and lies within XG[b]
    WS[b], WO[b]   the same recipients' summed walking distance, per recipient
    CS, CO         per-locker cumulative recipient counts, for lockers visited
    steer          a recipient uses a shared locker only if it is closer than
                   the nearest own locker by more than `steer` km
    """
    def __init__(self, shared=None, own=None, steer=0.0, skey=None, okey=None, merge=None):
        dS, jS = nearest(shared, skey); dO, jO = nearest(own, okey)
        self.mS = 0 if shared is None else len(shared)
        self.mO = 0 if own is None else len(own)
        n = len(SAMPLE)
        if dS is None and dO is None:
            raise ValueError("empty configuration")
        if dS is None:
            tS = np.zeros(n, bool)
        elif dO is None:
            tS = np.ones(n, bool)
        else:
            tS = dS < dO - steer
        self.FS, self.WS, self.CS = self._tab(dS, jS, tS, self.mS, merge and merge.get("S"))
        self.FO, self.WO, self.CO = self._tab(dO, jO, ~tS, self.mO, merge and merge.get("O"))
        self._me = {}

    @staticmethod
    def _tab(d, j, mask, m, groups=None):
        B = len(XG)
        if d is None or m == 0 or not mask.any():
            return np.zeros(B), np.zeros(B), None
        dd, jj = d[mask], j[mask]
        if groups is not None:          # co-located lockers count as one stop
            jj = groups[jj]; m = int(groups.max()) + 1
        b = np.minimum(np.searchsorted(XG, dd, side="left"), B - 1)
        n = len(SAMPLE)
        F = np.cumsum(np.bincount(b, minlength=B))/n
        W = np.cumsum(np.bincount(b, weights=dd, minlength=B))/n
        used = np.unique(jj); remap = np.full(m, -1, np.int64); remap[used] = np.arange(len(used))
        C = np.zeros((len(used), B), np.float32)
        np.add.at(C, (remap[jj], b), 1.0)
        return F, W, np.cumsum(C, axis=1)

    def me(self, q):
        """Expected lockers visited by a carrier with q parcels, by cut-off."""
        key = round(float(q), 3)
        if key not in self._me:
            n = len(SAMPLE)
            f = lambda C: (np.zeros(len(XG)) if C is None
                           else (1.0 - np.exp(-(q/n)*C.astype(np.float64))).sum(axis=0))
            self._me[key] = (f(self.CS), f(self.CO))
        return self._me[key]


# ----------------------------------------------------------------------------
# a carrier's operation in one mode (a Geo), for a grid of offers
# ----------------------------------------------------------------------------
def _cut(p, r, F, q, Qm, m):
    """Cut-off distance x solving x = (r + tau - Phi(Qm + q F(x)))/theta, by bisection."""
    shape = np.broadcast(r, Qm).shape
    lo = np.zeros(shape); hi = np.full(shape, XG[-1])
    for _ in range(34):
        x = 0.5*(lo + hi)
        t = (r + p.tau - p.phi(Qm + q*np.interp(x, XG, F), m))/p.theta
        up = t > x
        lo = np.where(up, x, lo); hi = np.where(up, hi, x)
    return 0.5*(lo + hi)


def operate(p, g, q, Qm=0.0, rho=1.0, rho_o=1.0, r=RG):
    """Cost and volumes for each offer in r. Qm: shared-network volume of the other carriers.

    Returns a dict of arrays: B private cost excluding the access fee, V parcels
    through shared lockers, and the components needed for welfare."""
    r = np.atleast_1d(np.asarray(r, float)); Qm = np.asarray(Qm, float)
    meS_t, meO_t = g.me(q)
    zero = np.zeros(np.broadcast(r, Qm).shape)
    xS = _cut(p, r, g.FS, q, Qm, g.mS) if g.mS else zero
    xO = _cut(p, r, g.FO, q, 0.0, g.mO) + zero if g.mO else zero
    sS = np.interp(xS, XG, g.FS); sO = np.interp(xO, XG, g.FO)
    wS = np.interp(xS, XG, g.WS); wO = np.interp(xO, XG, g.WO)
    meS = np.interp(xS, XG, meS_t); meO = np.interp(xO, XG, meO_t)
    s = sS + sO; home = np.maximum(1.0 - s, 0.0)*q
    D = KAP*np.sqrt(p.A)*(np.sqrt(rho*meS + rho_o*meO)
                          + np.sqrt((1.0 - rho)*meS + (1.0 - rho_o)*meO + home))
    real = p.c*D + p.h*home + p.hL*(meS + meO) + p.ell*s*q + p.omega*sO*q   # carrier's real cost
    phiS = p.phi(Qm + q*sS, g.mS) if g.mS else zero
    phiO = p.phi(q*sO, g.mO) if g.mO else zero
    benefit = q*(p.tau*s - p.theta*(wS + wO) - phiS*sS - phiO*sO)             # recipients, net of walking and externality
    return dict(r=r + zero, B=real + r*s*q, V=q*sS, s=s, sS=sS, sO=sO, D=D, real=real,
                benefit=benefit, meS=meS, meO=meO, xS=xS, xO=xO, phiS=phiS, phiO=phiO,
                walk=q*(wS + wO))


def door(p, q):
    D = KAP*np.sqrt(q*p.A)
    return dict(B=p.c*D + p.h*q, D=D, real=p.c*D + p.h*q, benefit=0.0, s=0.0, sS=0.0, sO=0.0, V=0.0,
                meS=0.0, meO=0.0, r=0.0, walk=0.0)


def _pick(o, k):
    return {key: (float(v[k]) if isinstance(v, np.ndarray) else v) for key, v in o.items()}


# volume grid for tabulation (denser at low volume, where the externality curves most)
QG = Q_TOT*np.linspace(0.0, 1.0, 61)**2


# ----------------------------------------------------------------------------
# a market: carriers, their own networks, and one shared network
# ----------------------------------------------------------------------------
_GEO = {}
VMIN = 1e-3     # a plan must send at least this share of the carrier's parcels through shared lockers


class Market:
    def __init__(self, p, shared, vol=None, own=None, skey=None, steer=0.0, hybrid=True,
                 qtot=Q_TOT, merge=None, steers=None):
        """shared: coordinates of the shared lockers. own: dict carrier -> coordinates
        (default: the measured proprietary networks). hybrid=False reproduces the
        all-or-nothing rule in which a joining carrier leaves its own lockers."""
        self.p = p; self.vol = dict(vol or VOL); self.names = list(self.vol)
        self.q = {k: qtot*v for k, v in self.vol.items()}
        self.own = OWNPTS if own is None else own
        self.mS = len(shared); self.hybrid = hybrid
        self.g_sh = Geo(shared=shared, skey=skey, merge=merge)                       # shared lockers only
        self.g_own, self.g_hyb = {}, {}
        self.steers = tuple(steers) if steers is not None else (steer,)
        for k in self.names:
            pts = self.own.get(k)
            if pts is not None and len(pts):
                okey = ("own", k, len(pts)) if own is None else None
                self.g_own[k] = Geo(own=pts, okey=okey, merge=merge and {"O": merge.get(k)})
                if hybrid:
                    self.g_hyb[k] = []
                    for x in self.steers:
                        gk = (skey, okey, x) if (skey is not None and okey is not None and merge is None) else None
                        if gk is None or gk not in _GEO:
                            g = Geo(shared=shared, own=pts, steer=x, skey=skey, okey=okey,
                                    merge=merge and {"S": merge.get("S"), "O": merge.get(k)})
                            if gk is not None: _GEO[gk] = g
                        else:
                            g = _GEO[gk]
                        self.g_hyb[k].append((x, g))
        self._out = {}; self._tab = {}; self._vol = {}

    # -- outside option ------------------------------------------------------
    def out(self, k):
        """Cheapest way to operate without the shared network: home delivery or own lockers."""
        if k not in self._out:
            best = dict(door(self.p, self.q[k]), mode="door")
            if k in self.g_own:
                o = operate(self.p, self.g_own[k], self.q[k], rho_o=self.p.rho_own_of(k))
                i = int(np.argmin(o["B"]))
                if o["B"][i] < best["B"]:
                    best = dict(_pick(o, i), mode="own")
            self._out[k] = best
        return self._out[k]

    # -- inside option ---------------------------------------------------------
    def modes(self, k, Qm, exact=False):
        """Operation with access to the shared network, for every offer: shared lockers
        only, and (if the carrier has own lockers) shared and own lockers together.
        exact=False interpolates in the others' volume Qm from a table (fast);
        exact=True solves at Qm itself."""
        p = self.p; rho, rho_o = p.rho_of(k), p.rho_own_of(k)
        geos = [("shared", self.g_sh)] + [("hybrid@%g" % x, g) for x, g in self.g_hyb.get(k, [])]
        if exact:
            return [(m, operate(p, g, self.q[k], Qm, rho, rho_o)) for m, g in geos]
        if k not in self._tab:
            self._tab[k] = [(m, operate(p, g, self.q[k], QG[:, None], rho, rho_o)) for m, g in geos]
        Qm = min(max(Qm, 0.0), QG[-1])
        i = min(int(np.searchsorted(QG, Qm, side="right")) - 1, len(QG) - 2)
        w = (Qm - QG[i])/(QG[i + 1] - QG[i])
        return [(m, {key: (1 - w)*v[i] + w*v[i + 1] for key, v in o.items()}) for m, o in self._tab[k]]

    def best_in(self, k, a, Qm, exact=False):
        """Cost-minimizing operation with access at fee a."""
        best = None
        for mode, o in self.modes(k, Qm, exact):
            tot = np.where(o["V"] >= VMIN*self.q[k], o["B"] + a*o["V"], np.inf)
            i = int(np.argmin(tot))
            if best is None or tot[i] < best["cost"]:
                best = dict(_pick(o, i), mode=mode, cost=float(tot[i]))
        return best

    def gain(self, k, a, Qm):
        return self.out(k)["B"] - self.best_in(k, a, Qm)["cost"]

    def threshold(self, k, Qm, detail=False, exact=True):
        """Largest fee at which the carrier joins: the maximum over modes and offers of
        (outside cost - inside cost net of the fee) / (parcels through shared lockers)."""
        out = self.out(k)["B"]; best = (-np.inf, None)
        for mode, o in self.modes(k, Qm, exact):
            ok = o["V"] >= VMIN*self.q[k]
            ratio = np.where(ok, (out - o["B"])/np.where(ok, o["V"], 1.0), -np.inf)
            i = int(np.argmax(ratio))
            if ratio[i] > best[0]:
                best = (float(ratio[i]), dict(_pick(o, i), mode=mode))
        a = max(best[0], 0.0)
        return (a, best[1], best[0]) if detail else a

    def threshold_noown(self, k, Qm):
        """Threshold of carrier k if it had no lockers of its own: it uses shared lockers
        only and would otherwise deliver every parcel to the home."""
        out = door(self.p, self.q[k])["B"]
        o = operate(self.p, self.g_sh, self.q[k], Qm, self.p.rho_of(k), self.p.rho_own_of(k))
        return max(float(np.max((out - o["B"])/np.maximum(o["V"], 1e-9))), 0.0)

    def decompose(self, k, Qm):
        """Threshold at zero offers split into its four terms (EUR per shared-locker parcel):
        handling, own-locker operating cost, distance, and locker stops."""
        p = self.p; a, i, raw = self.threshold(k, Qm, detail=True); o = self.out(k); q = self.q[k]
        V = i["V"]; delta = (i["s"] - o["s"])/i["sS"]
        t = dict(a=raw, mode=i["mode"], out=o["mode"], sS=i["sS"], s_in=i["s"], s_out=o["s"], delta=delta,
                 handling=delta*(p.h - p.ell), operating=(1 - delta)*p.omega,
                 distance=p.c*(o["D"] - i["D"])/V,
                 stops=-p.hL*((i["meS"] + i["meO"]) - (o["meS"] + o["meO"]))/V,
                 offers=-(i["r"]*i["s"] - o["r"]*o["s"])*q/V,
                 r_in=i["r"], r_out=o["r"], me_in=i["meS"] + i["meO"], me_out=o["meS"] + o["meO"],
                 meS=i["meS"], dkm=i["D"] - o["D"], V=V)
        t["check"] = t["handling"] + t["operating"] + t["distance"] + t["stops"] + t["offers"] - raw
        return t

    # -- second stage ----------------------------------------------------------
    def volumes(self, S, a, tol=1e-3, itmax=200, exact=False):
        """Shared-network volumes of the participating set S at fee a (fixed point of best responses)."""
        key = (tuple(sorted(S)), round(a, 7), exact)
        if key in self._vol:
            return self._vol[key]
        V = {k: 0.0 for k in S}; st = {}
        if exact and S:                      # start from the tabulated solution
            V = dict(self.volumes(S, a)[0])
        for it in range(itmax):
            new = {}
            for k in S:
                st[k] = self.best_in(k, a, sum(V.values()) - V[k], exact)
                new[k] = st[k]["V"]
            gap = max(abs(new[k] - V[k]) for k in S) if S else 0.0
            w = 1.0 if it < 5 else 0.5
            V = {k: (1 - w)*V[k] + w*new[k] for k in S}
            if gap < tol:
                break
        else:
            UNCONVERGED.append((key, gap))
        if len(self._vol) < 200_000:
            self._vol[key] = (V, st)
        return V, st

    def follower(self, a=0.0, exact=True, detail=False):
        """Thresholds when the other carriers that gain at a zero fee use the network."""
        S = self.viable()
        V, _ = self.volumes(S, a, exact=exact)
        Q = sum(V.values())
        return {k: self.threshold(k, Q - V.get(k, 0.0), detail=detail, exact=exact) for k in self.names}

    def pioneer(self, exact=True):
        return {k: self.threshold(k, 0.0, exact=exact) for k in self.names}

    def viable(self):
        S = list(self.names)
        for _ in range(len(S) + 1):
            V, _ = self.volumes(S, 0.0); Q = sum(V.values())
            bad = [k for k in S if self.gain(k, 0.0, Q - V[k]) < 0]
            if not bad:
                return S
            S = [k for k in S if k not in bad]
        return S

    def largest(self, a, seed=None):
        """Largest participating set sustainable at fee a (drop the worst-off carrier, one at a time)."""
        S = list(seed if seed is not None else self.names)
        while S:
            V, _ = self.volumes(S, a); Q = sum(V.values())
            g = {k: self.gain(k, a, Q - V[k]) for k in S}
            w = min(g, key=g.get)
            if g[w] >= 0:
                return S
            S = [k for k in S if k != w]
        return S

    def smallest(self, a):
        S = [k for k in self.names if self.gain(k, a, 0.0) >= 0]
        for _ in range(len(self.names) + 1):
            V, _ = self.volumes(S, a); Q = sum(V.values())
            add = [k for k in self.names if k not in S and self.gain(k, a, Q) >= 0]
            if not add:
                return S
            S = S + add
        return S

    def largest_T(self, a, T):
        """Largest participating set at a two-part tariff: fee a per parcel and a fixed charge T per day."""
        S = list(self.names)
        while S:
            V, _ = self.volumes(S, a); Q = sum(V.values())
            g = {k: self.gain(k, a, Q - V[k]) for k in S}
            w = min(g, key=g.get)
            if g[w] >= T:
                return S, g
            S = [k for k in S if k != w]
        return S, {}

    def sustainable(self, a, tol=0.0):
        """All participation profiles that are equilibria at fee a, by enumeration."""
        keep = []; n = len(self.names)
        for mask in range(1 << n):
            S = [self.names[i] for i in range(n) if mask >> i & 1]
            V, _ = self.volumes(S, a); Q = sum(V.values())
            if all(self.gain(k, a, Q - V[k]) >= -tol for k in S) and \
               all(self.gain(k, a, Q) < tol for k in self.names if k not in S):
                keep.append(S)
        return keep

    # -- outcomes ----------------------------------------------------------------
    def evaluate(self, S, a, exact=False):
        """Volume, owner's operating surplus, and welfare relative to no shared network.

        Welfare counts real costs and recipients' benefits; the fee and the offers are
        transfers. `W` excludes and `Wext` includes the external cost of vehicle-km.
        The capital cost of the shared lockers is not deducted here."""
        p = self.p; V, st = self.volumes(S, a, exact=exact); Q = sum(V.values())
        W = km = 0.0; rows = {}
        for k in self.names:
            o = self.out(k)
            base = -o["real"] + o["benefit"]
            if k in S:
                i = st[k]
                W += (-i["real"] - p.omega*i["V"] + i["benefit"]) - base
                km += i["D"] - o["D"]
                rows[k] = dict(mode=i["mode"], V=i["V"], s=i["s"], sS=i["sS"], sO=i["sO"], r=i["r"],
                               dkm=i["D"] - o["D"], gain=o["B"] - i["cost"],
                               ds=i["s"] - o["s"], dwalk=i["walk"] - o["walk"],
                               dreal=i["real"] + p.omega*i["V"] - o["real"])
            else:
                rows[k] = dict(mode="out", V=0.0, s=o["s"], sS=0.0, sO=o["sO"], r=o["r"], dkm=0.0, gain=0.0,
                               ds=0.0, dwalk=0.0, dreal=0.0)
        return dict(a=a, S=list(S), Q=Q, R=(a - p.omega)*Q, W=W, km=km, Wext=W - p.e*km, rows=rows)

    def owner(self, coarse=0.01, fine=0.001, amax=1.2, objective="R", select="largest"):
        """Fee that maximizes the owner's operating surplus (R) or welfare (W)."""
        pick = self.largest if select == "largest" else self.smallest
        def val(a):
            ev = self.evaluate(pick(a), a); return ev[objective], ev
        th = self.follower(exact=False)
        cand = set(np.round(np.arange(0.0, amax + 1e-9, coarse), 6))
        for t in th.values():                      # both sides of every participation boundary
            if t > 0:
                cand |= {round(t - 1e-5, 6), round(t + 1e-5, 6)}
        best = max(((val(a), a) for a in sorted(cand) if a >= 0), key=lambda z: z[0][0])
        a0 = best[1]
        loc = [round(x, 6) for x in np.arange(max(a0 - coarse, 0.0), a0 + coarse + 1e-9, fine)]
        best2 = max(((val(a), a) for a in loc), key=lambda z: z[0][0])
        a1 = best2[1] if best2[0][0] > best[0][0] else best[1]
        return self.evaluate(pick(a1), a1, exact=True)


def fit_tau(theta=None, target=606.0/763.1, lo=0.2, hi=4.0):
    """Inconvenience of home delivery such that InPost's locker share on its own
    network, served on separate rounds, equals its observed share."""
    g = Geo(own=OWNPTS["InPost"], okey=("own", "InPost", len(OWNPTS["InPost"])))
    q = Q_TOT*VOL["InPost"]
    for _ in range(50):
        mid = 0.5*(lo + hi)
        p = Par(tau=mid, **({} if theta is None else {"theta": theta}))
        o = operate(p, g, q, rho_o=1.0)
        s = o["sO"][int(np.argmin(o["B"]))]
        lo, hi = (mid, hi) if s < target else (lo, mid)
    return 0.5*(lo + hi)


_TAUFILE = os.path.join(ROOT, "tau_fit_hyb.json")
if os.path.exists(_TAUFILE):
    TAU_FIT.update({float(k): v for k, v in json.load(open(_TAUFILE)).items()})
else:
    TAU_FIT[round(THETA_CAL, 4)] = fit_tau()
    json.dump(TAU_FIT, open(_TAUFILE, "w"))
