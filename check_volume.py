"""Finite-difference checks of the volume derivatives (Proposition on volume and its extensions).
(1) Calibrated geometry, externality switched off: derivative of the threshold of a carrier without
    own lockers when the number of lockers visited varies with volume (elasticity eps).
(2) Uniform model with the externality: total derivative including the feedback through the free share."""
import json, os
import numpy as np
import hyb as H
from run_rev import market

res = {"visited": [], "total": []}
for rho in (1.0, 0.0):
    for name in ("FedEx", "GLS", "DPD"):
        q0 = H.Q_TOT*H.VOL[name]
        def at(q):
            M = market(rho, gam=0.0, pop=0.0, vol={**H.VOL, name: q/H.Q_TOT})
            p = M.p; o = H.operate(p, M.g_sh, q, 0.0, rho, 1.0)
            out = H.door(p, q)["B"]; ratio = (out - o["B"])/np.maximum(o["V"], 1e-9); i = int(np.argmax(ratio))
            return float(ratio[i]), float(o["r"][i]), float(o["sS"][i]), float(o["meS"][i]), p
        d = 0.01
        a0, r0, s, Mv, p = at(q0); ap, rp, _, Mp, _ = at(q0*(1 + d)); am, rm, _, Mm, _ = at(q0*(1 - d))
        fd = (ap - am)/(2*d*q0); eps = (np.log(Mp) - np.log(Mm))/(np.log(1 + d) - np.log(1 - d))
        u = (1 - rho)*Mv + (1 - s)*q0; ck = p.c*H.KAP*np.sqrt(p.A); eta = p.hL*Mv/(ck*np.sqrt(q0))
        lam = 2*np.sqrt(rho*Mv)*(1 - eps/2) + np.sqrt(u) + (1 - rho)*Mv*(1 - eps)/np.sqrt(u) - np.sqrt(q0)
        f = ck/(2*q0**2*s)*(lam + 2*eta*np.sqrt(q0)*(1 - eps))
        f0 = ck/(2*q0**2*s)*(2*np.sqrt(rho*Mv) + np.sqrt(u) + (1 - rho)*Mv/np.sqrt(u) - np.sqrt(q0) + 2*eta*np.sqrt(q0))
        res["visited"].append(dict(rho=rho, carrier=name, q=q0, offer=(r0, rp, rm), s=s, M=Mv, eps=eps, fd=fd, formula=f, formula_eps0=f0))
        print(f"rho={rho:g} {name:6s} offers={r0, rp, rm} s={s:.3f} M={Mv:.0f} eps={eps:.3f} FD={fd:.4e} formula={f:.4e} (eps=0: {f0:.4e})")

# (2) uniform model
c, h, ell, hL, tau, theta, kap, A = 1.17, 0.72, 0.15, 0.74, 0.92, 3.01, 0.7124, 820.0
gam, pi_ = 0.35, 0.90
for rho in (1.0, 0.5, 0.0):
    for (m, X, q, Qo, Qbar) in ((400, 0.9, 12000.0, 30000.0, 24000.0), (400, 0.9, 30000.0, 5000.0, 24000.0), (150, 1.2, 8000.0, 40000.0, 9000.0)):
        phi = lambda Q: gam*Q/Qbar - pi_*(Q/Qbar)/(1 + Q/Qbar)
        dphi = lambda Q: (gam - pi_/(1 + Q/Qbar)**2)/Qbar
        def share(q):
            lo, hi = 0.0, 1.0
            for _ in range(200):
                s = 0.5*(lo + hi)
                lo, hi = (s, hi) if (tau - phi(Qo + q*s))/(theta*X) > s else (lo, s)
            return 0.5*(lo + hi)
        def thr(q):
            s = share(q); u = (1 - rho)*m + (1 - s)*q
            return (h - ell) + c*kap*np.sqrt(A)*(np.sqrt(q) - np.sqrt(rho*m) - np.sqrt(u))/(q*s) - hL*m/(q*s)
        d = 1e-5; fd = (thr(q*(1 + d)) - thr(q*(1 - d)))/(2*d*q)
        s = share(q); u = (1 - rho)*m + (1 - s)*q; ck = c*kap*np.sqrt(A); eta = hL*m/(ck*np.sqrt(q)); Q = Qo + q*s
        lam = 2*np.sqrt(rho*m) + np.sqrt(u) + (1 - rho)*m/np.sqrt(u) - np.sqrt(q)
        part = ck/(2*q**2*s)*(lam + 2*eta*np.sqrt(q)); tt = theta*X + q*dphi(Q)
        feed = -(dphi(Q)*s/tt)*(ck/(2*np.sqrt(u)) + h - ell - thr(q))/s
        res["total"].append(dict(rho=rho, m=m, X=X, q=q, Qo=Qo, s=s, a=thr(q), dphi=dphi(Q), fd=fd, partial=part, feedback=feed))
        print(f"uniform rho={rho:g} m={m} q={q:.0f} s0={s:.3f} a*={thr(q):.3f} Phi'={dphi(Q):+.2e} FD={fd:.5e} partial+feedback={part+feed:.5e} (partial {part:.3e}, feedback {feed:.3e})")
json.dump(res, open(os.path.join(H.ROOT, "check_volume.json"), "w"), indent=0)
