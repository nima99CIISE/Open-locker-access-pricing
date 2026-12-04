"""Figure: demand for access by fee, and the effect of the own network (Warsaw, rho = 1)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("LOCKER_ROOT", os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "results_rev.json"))); C = D
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
INK, MID, LIGHT, ACC = "#1a1a1a", "#6b6b6b", "#a8a8a8", "#b03a2e"
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.55), gridspec_kw={"wspace": 0.42})

rows = D["scan"]["1.0"]; q = D["base"]["q"]; fee = [r["a"] for r in rows]
aP = D["owner"]["1.0"]["aP"]["a"]; aW = D["owner"]["1.0"]["aW"]["a"]
for k, lab, col, ls, lw in (("GLS", "GLS (no own PLs)", LIGHT, "-", 1.4), ("UPS", "UPS (251)", MID, "--", 1.1),
                            ("DPD", "DPD (293)", MID, "-", 1.1), ("InPost", "InPost (1,713)", ACC, "-", 1.6)):
    ax[0].step(fee, [r["V"][k]/q[k] for r in rows], where="post", color=col, ls=ls, lw=lw, label=lab)
for x, t in ((aW, "$a^{W}$"), (aP, "$a^{P}$")):
    ax[0].axvline(x, color=INK, lw=0.5, ls=":"); ax[0].text(x + 0.008, 0.93, t, fontsize=7.5)
ax[0].set_xlim(0, 0.62); ax[0].set_ylim(0, 1); ax[0].set_xlabel("Access fee $a$ (EUR per parcel)")
ax[0].set_ylabel("Share of parcels through shared PLs"); ax[0].legend(fontsize=6.4, loc=(0.12, 0.215), handlelength=1.6, labelspacing=0.25)
ax[0].set_title("A", loc="left", fontsize=9, fontweight="bold")

o = C["ownsize"]["InPost"]; n = [r["n"] for r in o]
ax[1].plot(n, [r["exit_sel"] for r in o], color=ACC, lw=1.6, marker="o", ms=2.6, label="Selective listing")
ax[1].plot(n, [r["exit_full"] for r in o], color=INK, lw=1.1, ls="--", marker="s", ms=2.4, label="Full listing")
ax[1].axhline(aP, color=INK, lw=0.5, ls=":"); ax[1].text(40, aP + 0.012, "$a^{P}$", fontsize=7.5)
ax[1].set_xlim(0, 1713); ax[1].set_ylim(0, 0.65); ax[1].set_xlabel("InPost's own PLs, $k$")
ax[1].set_ylabel("Threshold fee (EUR per parcel)"); ax[1].legend(fontsize=6.6, loc="lower left")
ax[1].set_title("B", loc="left", fontsize=9, fontweight="bold")

ax[2].plot(n, [r["share_at_aP"] for r in o], color=ACC, lw=1.6, marker="o", ms=2.6, label="Shared PLs, at $a^{P}$")
ax[2].plot(n, [r["s_out"] for r in o], color=LIGHT, lw=1.1, ls="-", marker="^", ms=2.4, label="Own PLs, without access")
ax[2].set_xlim(0, 1713); ax[2].set_ylim(0, 1); ax[2].set_xlabel("InPost's own PLs, $k$")
ax[2].set_ylabel("Share of InPost's parcels"); ax[2].legend(fontsize=6.4, loc="upper center", bbox_to_anchor=(0.52, 1.02), labelspacing=0.25)
ax[2].set_title("C", loc="left", fontsize=9, fontweight="bold")
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "fig_access.pdf")
fig.savefig(out, bbox_inches="tight"); fig.savefig(out.replace(".pdf", ".png"), dpi=110, bbox_inches="tight")
